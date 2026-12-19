"""Live reviewer service. Build the short list again from the fresh 512-site inputs."""

import argparse
import json
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np
import orjson
import pandas as pd
import torch
from catboost import CatBoostClassifier
from safetensors.torch import load_file

from src.data import CACHE, RESULTS
from src.native import extension
from src.net import Net
from src.race import nominees
from src.race_learning import Correction, append
from src.race_review import features, update
from src.reading_budget import log_wait
from src.review_policy import Models, Panel
from src.review_spend import BLOCK, DEPTH, order
from src.review_tokens import Tape

from .common import write
from .fragment_fit import model as tree
from .hop_data import titles
from .hop_eval import Evidence, records
from .race_calibrate import SCALE, ckpt, normalize
from .race_data import HOME
from .race_device import model, physical
from .race_merge import PLAN, TRIALS, restore
from .race_panel import CAPS, display
from .race_purchase import POLICY
from .reread_live import load, stamp
from .word_limits import full_labels
from .words_live import STORE, direct

LOCK = HOME / "service"


def methods(settings):
    options = {
        k: k for k in ("free", "small", "large", "zero", "fixed8", "fixed24", "fixed48", "fixed96")
    }
    for d in (8, 4, 2):
        options[f"cap{d}"] = f"buy{d}/" + settings["selected"]
    for k in ("simple", "one", "two"):
        options[k] = "buy4/" + settings[k]
    return options


class Calibration:
    def __init__(self):
        with np.load(SCALE) as z:
            self.center, self.scale = z["mean"], z["sd"]
        self.net = Correction(len(self.center), True)
        self.net.load_state_dict(load_file(str(ckpt("integral", 7))))
        self.net.eval()

    @torch.inference_mode()
    def apply(self, z, prior, words):
        x = np.concatenate([z, append(prior, words)], axis=2)
        v = normalize(x, self.center, self.scale)
        a = torch.from_numpy(prior.astype("f"))
        return self.net(v, a).numpy().astype("d")


class Worker:
    def __init__(self, spec, settings, fixture=False):
        self.spec = spec
        self.options = methods(settings)
        self.setup = []
        self.fixture = fixture

        def start(label, init):
            t = stamp()
            result = init()
            self.setup.append(dict(component=label, seconds=stamp() - t))
            return result

        def load_tree(name):
            return CatBoostClassifier().load_model(str(tree(name)))

        self.prior = start("prior", lambda: load_tree("full"))
        self.earlier = start("earlier", lambda: load_tree("full_small"))
        if not fixture:
            self.major = start("large_prior", lambda: load_tree("full_large"))
            if mx.default_device() == mx.gpu:
                self.large = start("large", lambda: Net("ettin400"))
        self.net = start("selected", lambda: model(spec["name"]))
        self.small = (
            self.net
            if spec["name"] == "released-0"
            else start("small", lambda: model("released-0"))
        )
        self.extra = start("integral", Calibration) if spec["corrected"] else None
        self.adjust = (
            None
            if fixture
            else start("calibrator", lambda: restore(spec["name"], rule=spec["rule"]))
        )
        roles = sorted(set(x.rsplit("-", 1)[0] for x in settings.values() if x != "oracle"))
        self.gate = Models() if fixture else start("gate", lambda: Models.load(HOME, roles))
        for tool in ("admission", "review_spend"):
            extension(tool)

    def revise(self, raw, base, words, ids, score):
        if not np.isfinite(score).all():
            raise ValueError("Unpaid address")
        x = features(raw, words, ids, score)
        delta = (
            self.adjust.change(x, self.spec["rule"])
            if self.adjust is not None
            else x[:, :, 2] * 0.03
        )
        return update(base, ids, delta, self.spec["strength"])

    def serve(self, request, corpus, source, method):
        start = stamp()
        questions, ids, data = request
        z = data.astype("f")
        words = corpus["length"][ids]
        n = len(ids)
        if not 1 <= n <= BLOCK:
            raise ValueError("Invalid request group")
        no = method in ("zero", "free")
        base = method in ("small", "large")
        quota = -1
        rounds = 0
        padded = 0
        time = 0.0
        plan = 0.0
        first = np.zeros(n, "i")
        width = first.copy()
        fee = np.zeros((n, 96), "i")
        cap = self.spec["price"]
        net = self.net
        if base:
            net = self.small if method == "small" else self.large
            forecast = np.zeros((n, 512), "d")
            chosen = np.broadcast_to(np.arange(32), (n, 32))
            raw = forecast
        else:
            raw = (
                self.prior.predict(
                    z.reshape(-1, z.shape[-1]), prediction_type="RawFormulaVal", thread_count=1
                )
                .reshape(n, 512)
                .astype("f")
                .astype("d")
            )
            if method == "free":
                cap = 1.0
                forecast = raw
            else:
                forecast = raw + (self.extra.apply(z, raw, words) if self.extra else 0.0)
            chosen = nominees(raw) if not no else None
        if not no:
            pairs = source.ask(net.t, questions, np.take_along_axis(ids, chosen, axis=1))
            fee = pairs.prices
            paid = np.full(fee.shape, np.nan, "f")

            def ask(lo, hi):
                nonlocal time, rounds, padded
                positions = np.arange(fee.shape[1])
                mask = (positions >= lo[:, None]) & (positions < hi[:, None])
                if not mask.any():
                    return
                if np.any(np.isfinite(paid[mask])):
                    raise ValueError("Duplicate purchase")
                t = stamp()
                replies, charge = physical(net, pairs, mask, 12 if method == "large" else 32)
                time += stamp() - t
                padded += charge
                rounds += 1
                paid[mask] = replies[mask]

            if base or method.startswith("fixed"):
                width[:] = 32 if base else int(method[5:])
                first = width.copy()
                ask(np.zeros_like(first), width)
            else:
                name, option = method.split("/")
                rule, stage = option.rsplit("-", 1)
                quota = int(fee.sum() // int(name[3:]))
                t = stamp()
                reader = Panel(
                    forecast, words, chosen, fee, np.array([len(q.split()) for q in questions])
                )
                vx = self.gate.response(rule, 0, *reader.inputs(0))
                row = order(vx, reader.fee, quota).choice
                action = row if stage == "one" else np.minimum(row, 2)
                first = DEPTH[action]
                plan += stamp() - t
                ask(np.zeros_like(first), first)
                width = first
                if stage == "two" and np.any(action == 2):
                    t = stamp()
                    idx = np.flatnonzero(action == 2)
                    a = chosen[idx, :8]
                    current = self.revise(raw[idx], forecast[idx], words[idx], a, paid[idx, :8])
                    data = reader.inputs(2, np.take_along_axis(current, a, axis=1), idx)
                    second = np.zeros_like(vx)
                    second[idx] = self.gate.response(rule, 2, *data)
                    final = order(second, reader.fee, quota, action).choice
                    width = DEPTH[final]
                    plan += stamp() - t
                    ask(first, width)
            if not np.array_equal(np.arange(fee.shape[1]) < width[:, None], np.isfinite(paid)):
                raise ArithmeticError("Unbilled neural score")
            if base:
                forecast = direct(self.earlier if method == "small" else self.major, z, paid)
                cap = 0.75 if method == "small" else 1.0
            else:
                revised = forecast.copy()
                for w in np.unique(width):
                    if w > 0:
                        idx = np.flatnonzero(width == w)
                        revised[idx] = self.revise(
                            raw[idx], forecast[idx], words[idx], chosen[idx, :w], paid[idx, :w]
                        )
                forecast = revised
        units = int(fee[np.arange(fee.shape[1]) < width[:, None]].sum())
        if quota >= 0 and units > quota:
            raise ArithmeticError("Unfunded purchases")
        priority = forecast - cap * log_wait(words, 1024.0)
        outputs = {m: display(priority, words, m) for m in TRIALS}
        payload = []
        for _m, shown in outputs.items():
            for case, row in zip(shown, ids, strict=True):
                # Exact source offsets and entire paragraphs. Each reading is returned on its own.
                levels = [np.sort(row[take]) for take in case]
                payload.append(
                    orjson.dumps(
                        [
                            [(int(i), corpus["offsets"][i], corpus["docs"][i]) for i in level]
                            for level in levels
                        ]
                    )
                )
        elapsed = stamp() - start
        meters = dict(
            n=n,
            seconds=elapsed,
            verify=time,
            planning=plan,
            other=elapsed - time - plan,
            reads=int(width.sum()),
            initial=int(first.sum()),
            skips=int((width == 0).sum()),
            rounds=rounds,
            tokens=units,
            padded=padded,
            available=int(fee.sum()),
            quota=quota,
            response=sum(map(len, payload)),
        )
        return outputs, first, width, meters


def measure(j, worker, task):
    smoke = task in ("fixture", "smoke")
    t = stamp()
    corpus = orjson.loads((STORE / f"passages-{j}.json").read_bytes())
    corpus["length"] = np.array(corpus["length"], "i")
    opened = stamp() - t
    with tempfile.TemporaryDirectory(dir=CACHE) as folder:
        path = Path(folder) / "address.npz"
        t = stamp()
        Tape.write(worker.net.t, corpus["docs"], path)
        index = Tape.open(path)
        written = stamp() - t
        extra = path.stat().st_size
    front = (
        pd.read_csv(RESULTS / f"words_front_{'pilot' if j == 16 else 'test'}.csv")
        .set_index("book")
        .loc[j]
    )
    names = list(dict.fromkeys(worker.options.values()))
    if task == "fixture":
        names = ["zero", "small", "fixed8", "buy4/uncertain-two"]
    if task == "smoke":
        names = [
            "zero",
            "fixed24",
            worker.options["cap4"],
            worker.options["one"],
            worker.options["two"],
        ]
    all_ = {m: {k: [] for k in TRIALS} for m in names}
    rng = np.random.default_rng(94261 + j)
    charges = []
    current = []
    prompts = []
    ids = []
    for start in range(0, int(front.n), BLOCK):
        t = stamp()
        q, a, z = load(STORE, j, start)
        move = stamp() - t
        if smoke:
            q, a, z = q[:2], a[:2], z[:2]
        current.append(a)
        prompts.extend(q)
        for slot, method in enumerate(rng.permutation(list(dict.fromkeys(names))).tolist()):
            outputs, first, width, bill = worker.serve((q, a, z), corpus, index, method)
            charges.append(dict(book=j, start=start, slot=slot, method=method, load=move, **bill))
            for k in TRIALS:
                all_[method][k].append(outputs[k])
            ids.extend(
                dict(book=j, method=method, index=start + i, first=p, width=w)
                for i, (p, w) in enumerate(zip(first, width, strict=True))
            )
            print(j, start, method, round(bill["seconds"], 3), bill["reads"], flush=True)
        if smoke:
            return [], charges, ids
    # Open only the independent labels for these exact questions and addresses.
    results = []
    x, y = records(j, "volume")
    assert prompts == x["questions"] and corpus["docs"] == x["docs"]
    reference = Evidence(x, y)
    address = np.vstack(current)
    labels = full_labels(x, y)
    hit = labels["hits"][np.arange(len(address))[:, None], address]
    group = pd.DataFrame(charges)
    primary = reference.aligned & (j != 37)
    store = dict(ids=address)
    for name in names:
        h = group[group.method == name]
        paid = name not in ("free", "zero")
        stats = {
            k: h[k].sum()
            for k in (
                "n",
                "seconds",
                "verify",
                "reads",
                "initial",
                "skips",
                "tokens",
                "padded",
                "planning",
                "other",
                "response",
            )
        }
        warm = front.request + h["load"].sum() + opened + stats["seconds"]
        billing = dict(
            build=front.build + (written if paid else 0.0),
            request=front.request,
            load=h["load"].sum() + opened,
            cache=written if paid else 0.0,
            bytes=extra if paid else 0,
            warm=warm,
        )
        billing.update(total=billing["build"] + warm)
        for mode in TRIALS:
            show = np.concatenate(all_[name][mode])
            store[name + "|" + mode] = np.packbits(show, axis=2)
            words = (show * corpus["length"][address][:, None, :]).sum(2)
            if np.any(words > np.array(CAPS[mode][0])) or np.any(show[:, :-1] & ~show[:, 1:]):
                raise ArithmeticError("Invalid path")
            got = np.bitwise_count(np.bitwise_or.reduce(hit[:, None, :] * show, axis=2))
            done = got == reference.needed[:, None]
            fraction = got / reference.needed[:, None]
            for subset, subset_idx in [
                ("primary", primary),
                ("four", primary & (reference.hops == 4)),
                ("one", primary & (reference.hops == 1)),
                ("corrected", reference.aligned),
                ("denominator", np.ones(len(address), bool)),
            ]:
                valid = reference.aligned if subset == "corrected" else primary
                score = done * valid[:, None]
                cov = fraction * valid[:, None]

                def avg(v, subset_idx=subset_idx):
                    return v[subset_idx].mean() if subset_idx.any() else np.nan

                results.append(
                    dict(
                        book=j,
                        method=name,
                        mode=mode,
                        subset=subset,
                        count=subset_idx.sum(),
                        complete=avg(score),
                        fraction=avg(cov),
                        words=avg(words),
                        **stats,
                        **billing,
                    )
                )
    np.savez_compressed(LOCK / f"served-{j}.npz", **store)
    return results, charges, ids


def run(task):
    if task in ("smoke", "fixture"):
        mx.set_default_device(mx.cpu)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if task == "fixture":
        spec = dict(name="survival-1", corrected=True, rule="tree", strength=0.5, price=1.0)
        cfg = {k: "uncertain-two" for k in ("selected", "simple", "one", "two")}
    else:
        spec = json.loads(PLAN.read_bytes())["selected"]
        cfg = json.loads(POLICY.read_bytes())
    LOCK.mkdir(exist_ok=True, parents=True)
    engine = Worker(spec, cfg, task == "fixture")
    if task in ("smoke", "fixture"):
        measure(16, engine, task)
        return
    for net in [engine.net, engine.small, engine.large]:
        y = net.batch(
            [("Where did she go?", "To the theatre."), ("When?", "After dinner.")], limit=384
        )
        assert np.isfinite(y).all()
    name = "race_live_" + task
    write(name + "_plan", [dict(role=k, method=v) for k, v in engine.options.items()])
    write(name + "_setup", engine.setup)
    scores = []
    bills = []
    cases = []
    for j in [16] if task == "pilot" else titles("test"):
        a, b, c = measure(j, engine, task)
        scores += a
        bills += b
        cases += c
        write(name + "_books", scores)
        write(name + "_blocks", bills)
        write(name + "_cases", cases)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["fixture", "smoke", "pilot", "test"])
    run(p.parse_args().task)
