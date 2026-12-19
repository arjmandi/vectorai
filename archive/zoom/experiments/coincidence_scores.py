"""Select models from eight development books and retain all matched ablations."""

import json
import sys
from itertools import product
from time import perf_counter as clock

import numpy as np
import pandas as pd

from src.coincident_reader import CONTEXT, FAMILY, LEVELS, METHODS, mode
from src.library_direct import Scalar, mass_prefix
from src.library_search import order, take

from .adapter_fit import TEMP, vectors
from .coincidence_fit import HOME, SAVE, assets, read
from .common import write
from .dictionary_parity import load
from .lexicon_fit import HOME as LEX
from .library_report import Evaluation
from .library_route import original
from .library_scores import gate
from .volume_data import titles

PLAN = SAVE / "policy.json"
CHOICES = tuple(f"{k}_{m}" for k, m in product(FAMILY, METHODS))
SIMPLE = ("direct", "bag", "distance")


def tag(key, d):
    return key + "_" + str(d)


def parts(j):
    k, d = j.rsplit("_", 1)
    return (*mode(k), int(d))


def choose(rows):
    frame = pd.DataFrame(rows)
    use = frame[(frame.group == "primary") & frame["view"].isin(["at8", "at32"])]
    scores = []
    for k, d in product(CHOICES, LEVELS):
        a, b = mode(k)
        label = tag(k, d)
        r = use[use.model == label]
        assert len(r) == 2
        scores.append(
            dict(
                model=label,
                family=a,
                method=b,
                level=d,
                context=a in CONTEXT,
                simple=b in SIMPLE,
                value=r.complete.mean() + 0.5 * r.coverage.mean(),
            )
        )

    def winner(group):
        x = [v for v in group if v["level"] == 512]
        choice = min(
            x, key=lambda r: (-r["value"], METHODS.index(r["method"]), FAMILY.index(r["family"]))
        )
        y = [
            v
            for v in group
            if v["family"] == choice["family"]
            and v["method"] == choice["method"]
            and v["value"] >= choice["value"] - 0.0025 - 1e-12
        ]
        swift = min(y, key=lambda r: r["level"])
        return dict(full=choice["model"], short=swift["model"])

    result = {}
    for dense in (False, True):
        opts = [v for v in scores if v["context"] == dense]
        flag = "context" if dense else "static"
        result[flag] = winner(opts)
        result[flag + "_control"] = winner([v for v in opts if v["simple"]])
        result[flag + "_interval"] = winner([v for v in opts if not v["simple"]])
    for f in FAMILY:
        result[f + "_winner"] = winner([v for v in scores if v["family"] == f])
    PLAN.write_text(json.dumps(result, indent=2) + "\n")
    write("coincidence_choice", scores)
    print(json.dumps(result), flush=True)
    return result


def selection(plan):
    keys = set()
    for k, entry in plan.items():
        keys.update(entry.values())
        if k.endswith("_winner"):
            continue
        for label in entry.values():
            a, _, d = parts(label)
            keys.update(tag(a + "_" + m, d) for m in METHODS)
    return sorted(keys)


def evaluation_inputs(part):
    phase = part.split("_")[0]
    masked = part.endswith("_masked")
    sizes, p, _ = gate(phase, masked)
    _, ask, _ = original(phase, masked)
    v = vectors(part)
    v["gloss"] = load("shimmer").encode(ask, True)
    return sizes, p, ask, v


def slices(p, size):
    seq = order(p)
    prefix = mass_prefix(take(p, seq), 0.9)
    active = np.argsort(seq, axis=1) < prefix[:, None]
    return np.r_[0, np.cumsum(size)], active, Scalar(1.0, 0.0).prior(p)


def rankings(part, pool):
    size, p, ask, v = evaluation_inputs(part)
    bks = titles(part.split("_")[0])
    offset, active, logp = slices(p, size)
    keys = sorted({k.rsplit("_", 1)[0] for k in pool})
    models = {k: read(k) for k in keys}
    suite = {
        f: {m: [d for d in LEVELS if tag(f + "_" + m, d) in pool] for m in METHODS} for f in FAMILY
    }
    values = {k: np.full((*p.shape, 32), -np.inf) for k in pool}
    addresses = {k: np.zeros((*p.shape, 32), "i") for k in pool}
    bills = []
    for j, b in enumerate(bks):
        owners = np.flatnonzero(active[:, j])
        t0 = clock()
        host = assets(b)
        t1 = clock()
        for lo in range(0, len(owners), 32):
            rows = owners[lo : lo + 32]
            qs = [ask[i] for i in rows]
            q = {k: v[k][rows] for k in ("sse", "gloss", "raw")}
            inputs = host.request(qs, q)
            for family, methods in suite.items():
                if not any(methods.values()):
                    continue
                panel = inputs.panel(family)
                for method, levels in methods.items():
                    if not levels:
                        continue
                    key = family + "_" + method
                    score = panel.rank(method, models[key])
                    for d in levels:
                        label = tag(key, d)
                        rank = order(score[:, :d], 32)
                        values[label][rows, j] = (
                            Scalar(1.0, 0.0).mapping(take(score, rank)) + logp[rows, j, None]
                        )
                        addresses[label][rows, j] = take(panel.ids, rank) + offset[j]
        bills.append(dict(book=b, n=len(owners), load=t1 - t0, calc=clock() - t1))
        print(b, len(owners), round(clock() - t1, 3), flush=True)
    write("coincidence_score_" + part, bills)
    out = {}
    for label in pool:
        a = values[label].reshape(len(p), -1)
        ix = order(a, 32)
        assert np.isfinite(take(a, ix)).all()
        out[label] = take(addresses[label].reshape(len(p), -1), ix)
    return out


def evaluate(part):
    original_run = part == "val"
    plan = {} if original_run else json.loads(PLAN.read_bytes())
    # All trained families at 512, with purchased prefixes for the chosen ones.
    suite = [tag(key, 512) for key in CHOICES]
    if original_run:
        suite = [tag(k, d) for k, d in product(CHOICES, LEVELS)]
    else:
        suite = sorted(set(suite + selection(plan)))
    answers = rankings(part, suite)
    np.savez_compressed(HOME / f"answers-{part}.npz", **answers)
    a = Evaluation(part.split("_")[0])
    with np.load(TEMP / f"retrieved-{part}.npz") as r:
        for k in ("dual", "static", "raw_copy", "raw_best"):
            answers[k] = r[k]
    with np.load(LEX / f"answers-{part}.npz") as r:
        for k in ("bge_heat", "diffuse"):
            if k in r:
                answers[k] = r[k]
    np.testing.assert_array_equal(answers["plain_direct_512"], answers["static"])
    for k, x in answers.items():
        a.evaluate(k, {i: x[:, :i] for i in (1, 8, 32)})
    if original_run:
        plan = choose(a.rows)
    main = plan["static"]["full"]
    extra = tuple(
        k for k in dict.fromkeys(u for p in plan.values() for u in p.values()) if k != main
    )
    a.finish("coincidence_" + part, main, extra=extra)
    print(
        "static_replay_changes",
        np.sum((answers["plain_direct_512"] != answers["static"]).any(1)),
        flush=True,
    )


if __name__ == "__main__":
    for job in sys.argv[1:]:
        assert job in ("val", "test", "test_masked")
        evaluate(job)
