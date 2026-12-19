"""Execute the full 1,024-word service using only fresh inputs and paid reviews.

The worker knows neither original shortlist features nor any held-out reply. It
receives only the new CPU front-end payload and the reopened text.
"""

import json
import sys
import time

import mlx.core as mx
import numpy as np
import orjson
import pandas as pd
from catboost import CatBoostClassifier
from scipy.special import expit

from src.conditional import fuse
from src.data import OUT, RESULTS
from src.native import extension
from src.net import Net
from src.withhold import Signal
from src.word_review import Screen, display

from .bid_fit import Sensor, features
from .common import write
from .conditional_fit import Inference, ensemble
from .fragment_fit import model
from .hop_combined import NETS
from .hop_data import titles
from .hop_eval import Evidence, records
from .reread_live import load, physical, prepare
from .reread_plan import BLOCK
from .topic_rank import feature_block
from .volume_data import BASE
from .word_limits import full_labels

STORE = BASE / "fragments" / "fresh"
WIDTH = 32
BASIC = "full/fill_1"
STRONG = "full_large/fill_1"
SMALL = "full_small/fill_0.75"


def plans():
    original = json.loads((OUT / "bid-selection.json").read_text())
    control = json.loads((OUT / "conditional-selection.json").read_text())["any"]
    old = original["full"]["4"]["best"].split("/")[1]
    return dict(
        none=BASIC,
        small=SMALL,
        full=STRONG,
        all=control["all"],
        prior="local/" + old,
        quarter=control["4"]["best"],
        simple=control["4"]["simple"],
        fixed=control["4"]["fixed"],
        eighth=control["2"]["best"],
        sixteenth=control["1"]["best"],
    )


def stamp():
    mx.synchronize()
    return time.perf_counter()


class Forecast:
    """Only cheap attributes are accepted. No original score matrix is present."""

    def __init__(self, net, z, fee, words):
        self.net = net
        self.fee = fee
        self.words = words
        raw = net.prior(z)
        self.x = features(raw, z)
        self.prior = net.adjust(raw)
        self.cache = {}

    def signal(self, name):
        if name not in self.cache:
            self.cache[name] = Signal(*self.net.channels(self.x, name))
        return self.cache[name]

    def planner(self, rule):
        need = rule not in ("price", "boundary", "rank", "early", "density", "uncertain", "base")
        return Screen(self.prior, self.words, self.fee, self.signal("feedback") if need else None)

    def revise(self, answers, paid):
        if not np.array_equal(np.isfinite(answers), paid):
            raise ValueError("A score outside the purchased mask")
        posterior = self.prior.copy()
        posterior[np.nonzero(paid)] = self.net.update(self.x, answers, paid)
        return posterior


def direct(cb, z, values):
    n, m, d = z.shape
    x = np.zeros((n, m, d + 7), "f")
    x[:, :, :d] = z
    ix = np.broadcast_to(np.arange(WIDTH), values.shape)
    x[:, :WIDTH, d] = 1.0
    x[:, :WIDTH, d + 1 :] = feature_block(values, ix)
    y = cb.predict(x.reshape(-1, d + 7), prediction_type="RawFormulaVal", thread_count=1)
    return y.astype("f").astype("d").reshape(n, m)


class Worker:
    def __init__(self):
        self.setup = []
        for key, build in [
            ("prior", lambda: Sensor("full")),
            ("teacher", ensemble),
            ("compact", lambda: CatBoostClassifier().load_model(str(model("full_small")))),
            ("reviewer", lambda: Net(NETS[1])),
            ("small", lambda: Net(NETS[0])),
        ]:
            t = stamp()
            setattr(self, key, build())
            self.setup.append(dict(part=key, seconds=stamp() - t))
        extension("reading_pack")
        extension("withhold")

    def warm(self):
        queries = ["What happened after the rain?"]
        docs = ["A cloud appeared overhead.", "The river subsided."]
        ids = np.arange(2)[None, :]
        mask = np.ones(ids.shape, bool)
        for net, batch in ((self.reviewer, 12), (self.small, 32)):
            prices, seq = prepare(net, docs, queries, ids, mask)
            y, _ = physical(net, seq, prices, mask, batch)
            z = net.batch([(queries[0], x) for x in docs], n=batch, limit=384)
            np.testing.assert_array_equal(y[0], z)

    def serve(self, request, corpus, method):
        start = stamp()
        prompts, ids, raw = request
        z = raw.astype("f")
        docs, offsets = corpus["docs"], corpus["offsets"]
        lengths = corpus["length"][ids]
        head = ids[:, :WIDTH]
        all_items = np.ones(head.shape, bool)
        use = np.zeros_like(all_items)
        fee = np.zeros_like(use, dtype="i")
        padded = 0
        rounds = 0
        quota = -1
        verify = 0.0
        plan = 0.0

        def ask(take):
            nonlocal padded, rounds, verify
            t = stamp()
            score, number = physical(net, seq, fee, take, 32 if method == SMALL else 12)
            verify += stamp() - t
            if not np.array_equal(np.isfinite(score), take):
                raise ValueError("Unbilled review")
            padded += number
            rounds += int(take.any())
            return score

        if method == BASIC:
            probability = self.prior.prior(z)
            style = "1"
        else:
            net = self.small if method == SMALL else self.reviewer
            fee, seq = prepare(net, docs, prompts, head, all_items)
            if method in [STRONG, SMALL]:
                use = all_items
                plan = stamp() - start
                answers = ask(use)
                probability = direct(
                    self.compact if method == SMALL else self.teacher.model, z, answers
                )
                style = "0.75" if method == SMALL else "1"
            else:
                reader, decision = method.split("/")
                rule, mode, six = decision.split("_")
                limit = int(six)
                data = Forecast(self.prior, z, fee, lengths)
                if mode == "every":
                    use = all_items
                elif mode == "fixed" and rule == "rate":
                    planner = data.planner("change")
                    benefit = planner.gain("change") / fee
                    ix = np.argsort(-benefit, axis=1, kind="stable")
                    use[planner.rows, ix[:, :limit]] = True
                elif mode in ("one", "two"):
                    planner = data.planner(rule)
                    quota = planner.limits(limit)
                    gain = planner.gain(rule)
                    use = planner.purchase(gain, limit if mode == "one" else limit // 2)
                else:
                    raise ValueError("Unknown frozen deployment method")
                plan = stamp() - start
                answers = ask(use)
                if mode == "two":
                    before = stamp()
                    current = data.revise(answers, use)
                    extra = planner.purchase(planner.gain(rule, current), limit, use)
                    plan += stamp() - before
                    if np.any(extra & use):
                        raise ArithmeticError("Duplicate charge")
                    second = ask(extra)
                    answers[extra] = second[extra]
                    use |= extra
                probability = data.revise(answers, use)
                if reader == "blend":
                    if use.all():
                        other = direct(self.teacher.model, z, answers)

                        y = expit(other)
                    else:
                        teacher = Inference(self.teacher, data, z)
                        y = teacher.predict(use, "observed", "16", replies=answers)
                    probability = fuse(y, probability, use, "all", 0.5)
                    style = "1"
                elif reader == "local":
                    style = "1.25"
                else:
                    raise ValueError("Unexpected reader")
        chosen = display(probability, lengths, style)
        # Deliver selected paragraphs in edition order, with edition offsets.
        selected = [np.sort(row[take]) for row, take in zip(ids, chosen, strict=True)]
        payloads = [orjson.dumps([(int(k), offsets[k], docs[k]) for k in row]) for row in selected]
        elapsed = stamp() - start
        tokens = int(fee[use].sum())
        if quota >= 0 and tokens > quota:
            raise ArithmeticError("Overrun")
        words = (chosen * lengths).sum(1)
        if max(words) > 1024 or not np.isfinite(probability).all():
            raise ValueError("Bad display")
        for raw, row, w in zip(payloads, selected, words, strict=True):
            items = orjson.loads(raw)
            assert [v[0] for v in items] == list(row) and sum(len(v[2].split()) for v in items) == w
        costs = dict(
            n=len(ids),
            plan=plan,
            verify=verify,
            finish=elapsed - plan - verify,
            seconds=elapsed,
            rounds=rounds,
            reads=int(use.sum()),
            skips=int((~use.any(1)).sum()),
            tokens=tokens,
            padded=padded,
            prepared=int(fee.sum()),
            quota=quota,
            response=sum(map(len, payloads)),
            longest=int(words.max()),
        )
        return chosen, costs


def grade(j, corpus, questions, ids, panels):
    # This is the first point in this process at which the book's test targets are opened.
    book, truth = records(j, "volume")
    assert book["docs"] == corpus["docs"] and book["questions"] == questions
    meta = Evidence(book, truth)
    hit = full_labels(book, truth)["hits"][np.arange(len(ids))[:, None], ids]
    need = meta.needed
    use = meta.aligned & (j != 37)
    four = use & (meta.hops == 4)
    far = use & (meta.distance >= 10000)
    length = corpus["length"][ids]

    def average(a, mask):
        return a[mask].mean() if mask.any() else np.nan

    summary = []
    for method, parts in panels.items():
        keep = np.vstack(parts)
        n = np.bitwise_count(np.bitwise_or.reduce(hit * keep, axis=1))
        done = n == need
        frac = n / need
        summary.append(
            dict(
                book=j,
                method=method,
                n=len(keep),
                eligible=int(use.sum()),
                four_n=int(four.sum()),
                distant_n=int(far.sum()),
                complete=average(done, use),
                coverage=average(frac, use),
                four=average(done, four),
                four_coverage=average(frac, four),
                far=average(done, far),
                corrected=average(done, meta.aligned),
                denominator=(done * use).mean(),
                words=average((length * keep).sum(1), use),
                shown=average(keep.sum(1), use),
            )
        )
    return summary


def timed(worker, j, methods, smoke):
    start = stamp()
    corpus = orjson.loads((STORE / f"passages-{j}.json").read_bytes())
    corpus["length"] = np.array(corpus["length"], "i")
    opened = stamp() - start
    part = "pilot" if j == 16 else "test"
    front = pd.read_csv(RESULTS / f"words_front_{part}.csv").set_index("book").loc[j]
    physical_calls = []
    panels = {m: [] for m in methods}
    prompts, ids = [], []
    rng = np.random.default_rng(21608 + j)
    for k in range(0, int(front.n), BLOCK):
        now = stamp()
        q, a, z = load(STORE, j, k)
        transfer = stamp() - now
        if smoke:
            q, a, z = q[:1], a[:1], z[:1]
        prompts += q
        ids.append(a)
        for order, method in enumerate(rng.permutation(methods).tolist()):
            selection, bill = worker.serve((q, a, z), corpus, method)
            physical_calls.append(
                dict(book=j, start=k, slot=order, method=method, load=transfer, **bill)
            )
            panels[method].append(selection)
            print(j, k, method, round(bill["seconds"], 3), bill["reads"], flush=True)
        if smoke:
            return [], physical_calls
    result = grade(j, corpus, prompts, np.vstack(ids), panels)
    log = pd.DataFrame(physical_calls)
    for row in result:
        charge = log[log.method == row["method"]]
        for field in (
            "load",
            "plan",
            "verify",
            "finish",
            "seconds",
            "reads",
            "skips",
            "tokens",
            "padded",
            "prepared",
            "response",
        ):
            row[field] = charge[field].sum()
        row["load"] += opened
        row["review"] = row["load"] + row["seconds"]
        row["warm"] = front.request + row["review"]
        row["total"] = front.build + row["warm"]
    return result, physical_calls


def run(part):
    if part not in ["smoke", "pilot", "test"]:
        raise ValueError("Unknown panel")
    if part == "smoke":
        mx.set_default_device(mx.cpu)
    service = Worker()
    service.warm()
    mapping = plans()
    names = list(dict.fromkeys(mapping.values()))
    tag = f"words_live_{part}"
    if part != "smoke":
        write(tag + "_setup", service.setup)
        write(tag + "_plan", [dict(role=name, method=v) for name, v in mapping.items()])
    stats = []
    charges = []
    for j in [16] if part in ("smoke", "pilot") else titles(part):
        result, blocks = timed(service, j, names, part == "smoke")
        if part == "smoke":
            break
        stats += result
        charges += blocks
        write(tag + "_books", stats)
        write(tag + "_blocks", charges)


if __name__ == "__main__":
    run(sys.argv[1])
