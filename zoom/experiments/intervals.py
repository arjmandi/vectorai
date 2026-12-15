"""Plan eight passages for a single correctly quoted source among possible offsets."""

import json
import sys
import time
from itertools import product

import numpy as np
from scipy.special import softmax

from src.coverage import OFFSETS, choose
from src.data import CACHE, OUT, RESULTS

from .common import bootstrap, write
from .literary_eval import BUDGETS
from .relic_eval import loaded, ranked


class Evidence:
    def __init__(self, name):
        self.p, raw = loaded(name)
        params = json.loads((OUT / "letters.json").read_text())
        self.prior = {
            "cover": raw["cover"],
            "center": raw["center"],
            "middle": raw["middle"],
            "weighted": ranked(raw, params),
            "average": (raw["cover"] + raw["middle"] + raw["center"]) / 3.0,
        }
        with np.load(CACHE / f"intervals_{name}.npz") as f:
            assert np.array_equal(f["rows"], self.p.rows)
            self.prob = f["values"].astype("d")
        frequency = np.load(OUT / "interval_prior.npy")
        length = OFFSETS[:, 1]
        self.uniform = frequency[length - 1] / (6.0 - length)
        assert np.isclose(self.uniform.sum(), 1.0)

    def evidence(self, source, temperature, model):
        if model == "point":
            prob = np.eye(1, 15, 2, dtype=float)[0]
        elif model == "population":
            prob = self.uniform
        elif model == "fit":
            prob = self.prob
        elif model == "blend":
            prob = 0.5 * self.prob + 0.5 * self.uniform
        else:
            raise ValueError(model)
        v = softmax(self.prior[source] / temperature, axis=1)
        return v[:, :, None] * prob

    def choose(self, mass, mode="bounded", budgets=BUDGETS):
        return choose(self.p.ids, self.p.n[:, None], mass, budgets, mode)


def measure(p, a, k):
    pos = a[:, :k]
    hit, rec, _ = p.outcome(pos, 5)
    unique = 5 + np.minimum(5, np.diff(np.sort(pos, axis=1), axis=1)).sum(1)
    return hit.any(1).astype("d"), rec.max(1), unique


def select():
    d = Evidence("val")
    p = d.p
    trials = []
    start = time.perf_counter()
    for source, temp in product(d.prior, [0.35, 0.65, 1.0, 1.5, 2.5]):
        for model in ["point", "population", "fit", "blend"]:
            cfg = dict(source=source, temperature=temp, model=model)
            v = d.evidence(**cfg)
            klist = [1, 3, 5, 8, 16, 32]
            a, _, _ = d.choose(v, budgets=klist)
            scores = [measure(p, a[:, j], k)[0].mean() for j, k in enumerate(klist)]
            trials.append(
                dict(
                    **cfg,
                    avg=np.mean(scores),
                    **{f"k{k}": q for k, q in zip(klist, scores, strict=True)},
                )
            )
        print(source, temp, "elapsed", round(time.perf_counter() - start, 2), flush=True)
    write("interval_select", trials)
    params = {}
    for tag in ["point", "population", "fit", "blend", "any"]:
        best = max(
            (r for r in trials if tag == "any" or tag == r["model"]),
            key=lambda x: (x["avg"], x["k8"]),
        )
        params[tag] = {k: best[k] for k in ("source", "temperature", "model")}
        print(tag, best, flush=True)
    (OUT / "interval_policy.json").write_text(json.dumps(params, indent=2) + "\n")


def evaluate(name):
    d = Evidence(name)
    p = d.p
    choices = json.loads((OUT / "interval_policy.json").read_text())
    out = {}
    work = {}
    candidates = {}
    details = []
    for tag, cfg in choices.items():
        mass = d.evidence(**cfg)
        groups = (
            ["individual", "spaced", "greedy", "all", "bounded", "keep"]
            if tag == "any"
            else ["bounded"]
        )
        best = None
        for mode in groups:
            key = mode if tag == "any" else tag
            t0 = time.perf_counter()
            ids, z, n = d.choose(mass, mode)
            elapsed = time.perf_counter() - t0
            if mode == "all":
                best = (ids, z)
            if tag == "any" and mode == "bounded":
                np.testing.assert_allclose(z, best[1], rtol=1.0e-10, atol=1.0e-10)
            candidates[key] = ids
            out[key] = z
            work[key] = n
            details.append(
                dict(
                    method=key,
                    seconds=elapsed,
                    us=elapsed * 1.0e6 / len(ids),
                    unordered_changes=int((ids != best[0]).any(2).sum())
                    if best is not None
                    else -1,
                )
            )
    with np.load(RESULTS / f"literary_{name}.npz") as f:
        assert np.array_equal(f["rows"], p.rows)
        options = json.loads((OUT / "literary_choices.json").read_text())
        candidates["lexical"] = np.repeat(f["lexical"][:, None, :], len(BUDGETS), axis=1)
        candidates["wide"] = np.stack([f[options[str(k)]][:, :80] for k in BUDGETS], 1)
    tables = []
    results = {}
    for tag, ids in candidates.items():
        last = None
        for j, k in enumerate(BUDGETS):
            x = ids[:, j, :k]
            full, rec, distinct = measure(p, x, k)
            if last is None:
                dropped = np.zeros(len(p.i))
            else:
                dropped = (~(last[:, :, None] == x[:, None, :]).any(2)).sum(1)
            if tag in ("keep", "individual", "greedy", "spaced"):
                assert not dropped.sum()
            last = x
            tables.append(
                dict(
                    method=tag,
                    k=k,
                    full=full.mean(),
                    recall=rec.mean(),
                    unique=distinct.mean(),
                    deleted=dropped.mean(),
                    hypotheses=out[tag][:, j].mean() if tag in out else np.nan,
                    sites=work[tag][:, j].mean() if tag in work else np.nan,
                )
            )
            results[tag, k] = full
        print(name, tag, [round(results[tag, k].mean(), 4) for k in [1, 3, 8, 16, 80]], flush=True)
    diffs = []
    for tag in ("bounded", "keep", "fit"):
        for base in candidates:
            if tag == base:
                continue
            for k in BUDGETS:
                change = results[tag, k] - results[base, k]
                diff, lo, hi = bootstrap(change, p.group)
                diffs.append(
                    dict(
                        method=tag,
                        k=k,
                        baseline=base,
                        delta=diff,
                        lo=lo,
                        hi=hi,
                        wins=(change > 0).sum(),
                        losses=(change < 0).sum(),
                    )
                )
    root = "interval_" + name
    write(root, tables)
    write(root + "_difference", diffs)
    write(root + "_time", details)
    np.savez_compressed(RESULTS / (root + ".npz"), rows=p.rows, **candidates)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "select":
            select()
        elif job in {"test", "val"}:
            evaluate(job)
        else:
            raise ValueError(job)
