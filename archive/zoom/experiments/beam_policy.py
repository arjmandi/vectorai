"""Reproduce the two-hop controls and test direct verification with an outside option."""

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from itertools import product

import numpy as np

from src.data import CACHE, OUT, RESULTS
from src.inspection_pairs import Policy, full, inspect

from .beam_inputs import Pool
from .common import write


@dataclass
class Work:
    ids: np.ndarray
    inputs: np.ndarray
    tokens: np.ndarray
    delegated: np.ndarray
    small: np.ndarray
    probes: np.ndarray
    mismatches: int = -1


class Data:
    def __init__(self, split, probe=True):
        self.split = split
        self.pool = p = Pool(split)
        self.n = p.n
        self.i = i = np.arange(len(p.n))
        self.eligible = valid = p.n > 2
        with np.load(RESULTS / f"hot_{split}_predictions.npz") as f:
            self.y = f["y"].astype(int)
            assert np.array_equal(self.n, f["n"])
        with np.load(CACHE / f"joint-pair-{split}.npz") as f:
            self.ids = f["pairs"].astype(int)
            self.prior = f["prior"].astype("d")
            self.width = f["lengths"]
            self.limit = f["hits"].max(1) == 2
        assert np.all(self.prior[:, :-1] >= self.prior[:, 1:])
        self.small = np.load(CACHE / f"pair-model-{split}-fit.npy").astype("d")
        self.pair = self.prior + self.small
        self.pair[np.arange(4)[None, :] >= self.width[:, None]] = -1.0e6
        with np.load(RESULTS / f"beam_{split}.npz") as f:
            inv = np.argsort(f["which"])
            assert np.array_equal(f["which"][inv], i) and np.array_equal(f["n"][inv], p.n)
            self.one = a = f["first"][inv].astype("d")
            self.two = b = f["second"][inv].astype("d")
        self.rank = rank = np.argsort(-a, axis=1, kind="stable")
        self.head = head = rank[:, 0]
        self.first = rank[:, :2]
        self.beam1 = np.column_stack([head, b[i, head].argmax(1)])
        self.beam2 = np.column_stack(np.unravel_index(b.reshape(len(i), -1).argmax(1), (10, 10)))
        self.beam1[~valid] = self.beam2[~valid] = [0, 1]
        q = np.diff(p.ptr)[p.first[:-1]]
        body = np.zeros_like(a, dtype="i4")
        body[np.arange(10)[None, :] < p.n[:, None]] = np.delete(np.diff(p.ptr), p.first[:-1])
        lengths = np.minimum(1 + q[:, None] + body, 511 - ((510 - q) // 2)[:, None])
        self.tokens1 = np.where(np.isfinite(a), lengths, 0)
        self.tokens2 = np.where(
            np.isfinite(b), np.minimum(511, lengths[:, :, None] + body[:, None, :]), 0
        )
        self.full_inputs = valid * (p.n * 3 - 3)
        self.full_tokens = self.tokens1.sum(1) + self.tokens2.sum((1, 2))
        self.single_inputs = valid * (p.n * 2 - 1)
        self.single_tokens = self.tokens1.sum(1) + self.tokens2[i, head].sum(1)
        assert np.array_equal(np.isfinite(b).sum((1, 2)), valid * (2 * p.n - 3))
        with (RESULTS / f"beam_{split}_timing.csv").open() as fp:
            t = list(csv.DictReader(fp))
        assert self.full_tokens.sum() == sum(int(float(r["tokens"])) for r in t)
        assert self.full_inputs.sum() == sum(int(float(r["inputs"])) for r in t)
        if probe:
            with np.load(RESULTS / f"beam_direct_{split}.npz") as f:
                self.obs = np.where(f["valid"], f["logits"], 0.0).astype("d")
                self.common = f["known"]
                seq = f["pairs"]
                assert np.array_equal(seq[:, :, 0], self.ids)
                self.bytes = np.where(
                    f["valid"],
                    np.minimum(
                        511,
                        lengths[i[:, None, None], seq[..., 0]]
                        + body[i[:, None, None], seq[..., 1]],
                    ),
                    0,
                )
            assert np.isfinite(self.obs).all()

    def compare(self, ids):
        return self.y[self.i[:, None], ids].sum(1)

    def cost(self, name):
        if name == "beam2":
            return self.beam2, self.full_inputs, self.full_tokens
        if name == "beam1":
            return self.beam1, self.single_inputs, self.single_tokens
        if name == "top2":
            return self.first, self.eligible * self.n, self.tokens1.sum(1)
        raise ValueError(name)

    def model(self, name):
        p, c, t = self.cost(name)
        return Work(p, c, t, self.eligible, self.i * 0, self.i * 0)

    def combine(self, choose, ask, opened=None, small=0, base="beam2", mismatch=-1):
        ids, inp, tok = self.cost(base)
        ask = ask & self.eligible
        take = np.where(ask[:, None], ids, self.ids[self.i, np.minimum(3, choose)])
        # A two-title pool is solved before any verifier is consulted. In particular
        # an outside choice on a padded replay row must never index a dummy pair.
        take[~self.eligible] = [0, 1]
        if (take[:, 0] == take[:, 1]).any() or (take >= self.n[:, None]).any():
            raise ArithmeticError("Each answer requires two distinct available titles")
        n = inp * ask
        length = tok * ask
        cnt = self.i * 0
        if opened is not None:
            # Conservative accounting, charge all repeated probe calls on full fallback.
            opened = opened & self.eligible[:, None, None]
            cnt = opened.sum((1, 2))
            n += cnt
            length += (self.bytes * opened).sum((1, 2))
        return Work(take, n, length, ask, np.broadcast_to(small, len(n)), cnt, mismatch)

    def verify(self, config, check=False):
        result = inspect(self.prior, self.width, lambda i, j, t: self.obs[i, j, t], config)
        err = -1
        if check:
            err = int((full(self.prior, self.width, self.obs, config) != result.choice).sum())
            if err:
                raise ArithmeticError("Certification mismatch")
        return self.combine(result.choice, result.choice == 4, result.opened, mismatch=err)

    def fixed(self, k, both, weight=0.0):
        observations = self.obs[:, :k, : 1 + int(both)].max(2)
        p = np.where(
            np.arange(k)[None, :] < self.width[:, None],
            observations + weight * self.prior[:, :k],
            -np.inf,
        )
        called = np.zeros_like(self.obs, bool)
        called[:, :k, : 1 + int(both)] = (
            (np.arange(k)[None, :] < self.width[:, None]) & self.eligible[:, None]
        )[:, :, None]
        return self.combine(p.argmax(1), self.eligible & False, called)

    def simple(self, kind, cut=0, limit=0.0, base="beam2"):
        gap = self.prior[:, 0] - self.prior[:, 1]
        ask = gap < cut
        if kind == "gap":
            return self.combine(self.i * 0, ask, base=base)
        if kind == "small":
            ranks = np.argsort(-self.pair, axis=1, kind="stable")
            lead = self.pair[self.i, ranks[:, 0]] - self.pair[self.i, ranks[:, 1]]
            ask = (lead < cut) & (gap < limit)
            return self.combine(
                np.where(gap < limit, ranks[:, 0], 0),
                ask,
                small=self.width * (gap < limit),
                base=base,
            )
        if kind not in ("first", "reverse"):
            raise ValueError(kind)
        observe = np.zeros_like(self.obs, bool)
        observe[:, 0, 0] = ask & self.eligible
        defer = observe[:, 0, 0] & (self.obs[:, 0, 0] < limit)
        if kind == "reverse":
            observe[:, 0, 1] = defer
            defer = defer & (self.obs[:, 0, 1] < limit)
        return self.combine(self.i * 0, defer, observe, base=base)

    def summary(self, r):
        hits = self.compare(r.ids)
        same = (np.sort(r.ids, axis=1) == np.sort(self.beam2, axis=1)).all(1)
        return dict(
            n=len(hits),
            correct=int((hits == 2).sum()),
            em=(hits == 2).mean(),
            recall=hits.mean() / 2,
            inputs=r.inputs.mean(),
            tokens=r.tokens.mean(),
            small=r.small.mean(),
            calls=r.probes.mean(),
            defer=r.delegated.mean(),
            zero=(r.inputs == 0).mean(),
            beam_changes=int((~same).sum()),
            failures=r.mismatches,
        )


def trials(panel, probe=True):
    cuts = [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        2.5,
        3.0,
        4.0,
        5.0,
        6.0,
        7.0,
        8.0,
        9.0,
        10.0,
        12.0,
        16.0,
        1000.0,
    ]
    for model in ["beam1", "beam2"]:
        for cut in cuts:
            yield "gap", dict(kind="gap", cut=cut, base=model)
            for lim in [3.0, 5.0, 7.0, 10.0, 1000.0]:
                yield "small", dict(kind="small", cut=cut, limit=lim, base=model)
            if probe:
                for kind, threshold in product(
                    ["first", "reverse"], [-4.0, -2.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
                ):
                    yield "lead", dict(kind=kind, cut=cut, limit=threshold, base=model)
    if probe:
        for cap, a, d, o, t in product(
            [2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0, 24.0],
            [0.5, 1.0, 1.5, 2.0, 3.0, 4.0],
            [-1.0, 1.0, 3.0, 4.0, 5.0, 6.0],
            [-1000.0, -9.0, -7.0, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0],
            [1, 2],
        ):
            yield "verify", asdict(Policy(cap, a, d, o, t))


def run(panel, name, cfg, check=True):
    if name == "verify":
        return panel.verify(Policy(**cfg), check)
    return panel.simple(**cfg)


def choose(probe=True):
    panel = Data("tune", probe)
    bm = panel.summary(panel.model("beam2"))
    print("target", bm, flush=True)
    family = {}
    rows = []
    for i, (name, config) in enumerate(trials(panel, probe)):
        z = run(panel, name, config, False)
        s = panel.summary(z)
        row = dict(family=name, settings=json.dumps(config, sort_keys=True), **s)
        rows.append(row)
        family.setdefault(name, []).append(row)
        if name == "verify" and config["outside"] < -100:
            family.setdefault("closed", []).append(row)
        if name == "verify" and config["directions"] == 1:
            family.setdefault("one", []).append(row)
        if i % 1000 == 0:
            print("evaluated", i, flush=True)
    picked = {}
    for name, lst in family.items():
        best = max(x["correct"] for x in lst)

        def error(limit, peak=best):
            return min(peak, bm["correct"] - int(limit * len(panel.n)))

        for tag, lvl in [("high", best), ("near", error(0.0025)), ("economy", error(0.01))]:
            r = min(
                (x for x in lst if x["correct"] >= lvl),
                key=lambda x: (x["tokens"], -x["correct"], x["small"]),
            )
            picked[f"{name}_{tag}"] = dict(
                family=r["family"],
                config=json.loads(r["settings"]),
                training_correct=r["correct"],
                training_target=lvl,
                training_tokens=float(r["tokens"]),
            )
            print(name, tag, r["correct"], round(r["tokens"], 2), r["settings"], flush=True)
    file = "beam_rule" if probe else "beam_gap"
    write(file + "_selection", rows)
    (OUT / f"{file}.json").write_text(json.dumps(picked, indent=2) + "\n")


def paired(x, seed=63786, reps=4000):
    x = np.asarray(x)
    counts = np.bincount(x.astype(int) + 1, minlength=3)
    weights = np.random.default_rng(seed).multinomial(len(x), counts / len(x), size=reps)
    lo, hi = np.quantile((weights[:, 2] - weights[:, 0]) / len(x), [0.025, 0.975])
    return dict(delta=x.mean(), lo=lo, hi=hi, wins=counts[2], losses=counts[0])


def assess(split, probe=True):
    data = Data(split, probe)
    root = "beam_rule" if probe else "beam_gap"
    name = root + "_" + split
    policies = json.loads((OUT / (root + ".json")).read_text())
    traces = {k: data.model(k) for k in ("top2", "beam1", "beam2")}
    traces["prior"] = data.simple("gap")
    traces["small_top4"] = data.simple("small", cut=0.0, limit=1000.0)
    traces["small_gate"] = data.simple("small", cut=0.0, limit=5.0)
    for key, v in policies.items():
        traces[key] = run(data, v["family"], v["config"])
    if probe:
        for k in [1, 2, 3, 4]:
            for both in [False, True]:
                for weight in [0.0, 0.5, 1.0]:
                    traces[f"fixed{k}_d{int(both) + 1}_w{weight}"] = data.fixed(k, both, weight)
        for tag in ["high", "near", "economy"]:
            cfg = Policy(**policies["verify_" + tag]["config"])
            choice = full(data.prior, data.width, data.obs, cfg)
            opened = np.zeros_like(data.obs, bool)
            opened[:, :, : cfg.directions] = (
                (np.arange(4)[None, :] < data.width[:, None]) & data.eligible[:, None]
            )[:, :, None]
            traces["exhaustive_" + tag] = data.combine(choice, choice == 4, opened)
            assert np.array_equal(traces["exhaustive_" + tag].ids, traces["verify_" + tag].ids)
    with (RESULTS / f"hot_{split}_ids.csv").open() as fp:
        kind = np.array([v["category"] for v in csv.DictReader(fp)])
    gap = data.prior[:, 0] - data.prior[:, 1]
    subgroups = {
        "tail": ~data.limit,
        "inside": data.limit,
        "easy": gap >= 5,
        "hard": gap < 5,
        "complete_pool": data.n == 10,
        "short_pool": data.n < 10,
        "comparison": kind == "comparison",
        "bridge": kind == "bridge",
    }
    results = []
    sub = []
    controls = []
    base = data.full_tokens.mean()
    mark = {k: data.compare(v.ids) == 2 for k, v in traces.items()}
    for key, r in traces.items():
        s = data.summary(r)
        ratio = base / s["tokens"] if s["tokens"] else np.nan
        results.append(
            dict(
                method=key,
                **s,
                p95=np.quantile(r.inputs, 0.95),
                token_ratio=ratio,
                **paired(mark[key].astype(int) - mark["beam2"]),
            )
        )
        for tag, group in subgroups.items():
            if group.any():
                sub.append(
                    dict(
                        method=key,
                        slice=tag,
                        n=group.sum(),
                        em=mark[key][group].mean(),
                        inputs=r.inputs[group].mean(),
                        tokens=r.tokens[group].mean(),
                        defer=r.delegated[group].mean(),
                        **paired(mark[key][group].astype(int) - mark["beam2"][group]),
                    )
                )
        if (
            key.startswith(("verify_", "closed_", "one_", "lead_", "gap_", "small_"))
            or key == "beam2"
        ):
            print(
                split,
                key,
                round(s["em"], 5),
                round(s["inputs"], 2),
                round(ratio, 2),
                s["beam_changes"],
                flush=True,
            )
        for ref in [
            "beam1",
            "beam2",
            "gap_near",
            "gap_economy",
            "small_gate",
            "small_near",
            "lead_near",
            "verify_near",
            "verify_economy",
        ]:
            if ref in traces and key != ref:
                controls.append(
                    dict(
                        method=key,
                        baseline=ref,
                        tokens_delta=s["tokens"] - traces[ref].tokens.mean(),
                        small_delta=s["small"] - traces[ref].small.mean(),
                        **paired(mark[key].astype(int) - mark[ref]),
                    )
                )
    write(name, results)
    write(name + "_diff", controls)
    write(name + "_slices", sub)
    order = np.array(list(traces))
    np.savez_compressed(
        RESULTS / (name + ".npz"),
        method=order,
        **{
            v: np.stack([getattr(traces[k], v) for k in order])
            for v in ["ids", "inputs", "tokens", "small", "probes", "delegated"]
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("jobs", nargs="+", choices=["select", "tune", "test"])
    p.add_argument("--gap-only", action="store_true")
    args = p.parse_args()
    for split in args.jobs:
        if split == "select":
            choose(not args.gap_only)
        else:
            assess(split, not args.gap_only)
