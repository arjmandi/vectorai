"""Preserve title selection. Vary only the document-specific source responses and ranker."""

import json
import sys
import time

import numpy as np
import pandas as pd

from src.library_direct import Scalar, mass_prefix
from src.library_search import order, take
from src.source_query import KINDS, selected

from .adapter_fit import TEMP, vectors
from .common import write
from .lexicon_fit import HOME, SAVE, assets, pretrained
from .library_report import Evaluation
from .library_route import original
from .library_scores import gate
from .volume_data import titles

PLAN = SAVE / "policy.json"
REFERENCES = ("dual", "raw_copy", "raw_best", "sse_best")


def choose(frame):
    rows = []
    for k in KINDS:
        a = frame[
            (frame.group == "primary") & (frame.model == k) & frame["view"].isin(["at8", "at32"])
        ]
        assert len(a) == 2
        value = a.complete.mean() + 0.5 * a.coverage.mean()
        key, steps = selected(k)
        rows.append(
            dict(
                model=k,
                bank=key,
                tables=len(steps),
                solves=max(steps, default=0),
                value=value,
                heat=(k.endswith("_heat") or k == "diffuse"),
            )
        )

    def best(group):
        return min(
            group,
            key=lambda r: (
                -r["value"],
                r["tables"],
                r["solves"],
                r["bank"] == "bge",
                r["heat"],
                r["model"],
            ),
        )["model"]

    rule = {
        "winner": best(rows),
        "low": best([a for a in rows if a["bank"] == "sse"]),
        "single": best([a for a in rows if a["bank"] == "bge" and a["tables"] == 1]),
        "simple": best([a for a in rows if not a["heat"] and a["tables"] <= 1]),
        "static_table": best([a for a in rows if a["bank"] == "sse" and a["tables"] == 1]),
    }
    PLAN.write_text(json.dumps(rule, indent=2) + "\n")
    write("lexicon_choice", rows)
    print(rule, flush=True)
    return rule


def heads(keys, p, size, part):
    books = titles(part.split("_")[0])
    seq = order(p)
    n, b = p.shape
    counts = mass_prefix(take(p, seq), 0.9)
    active = np.argsort(seq, axis=1) < counts[:, None]
    locations = np.r_[0, np.cumsum(size)]
    q = vectors(part)["sse"]
    _, ask, _ = original(part.split("_")[0], part.endswith("_masked"))
    reg = Scalar(1.0, 0.0)
    offset = reg.prior(p)
    models = {k: pretrained(k) for k in keys}
    quota = 32
    values = {k: np.full((n, b, quota), -np.inf) for k in keys}
    addresses = {k: np.zeros((n, b, quota), "i") for k in keys}
    stats = []
    for t, j in enumerate(books):
        r = np.flatnonzero(active[:, t])
        a = time.perf_counter()
        host = assets(j, keys)
        start = time.perf_counter()
        for ib in range(0, len(r), 32):
            rows = r[ib : ib + 32]
            request = host.request([ask[i] for i in rows], q[rows])
            for k in keys:
                z, s = request.scores(k, models[k], locations[t])
                addresses[k][rows, t] = z
                values[k][rows, t] = reg.mapping(s) + offset[rows, t, None]
        elapsed = time.perf_counter() - start
        stats.append(
            dict(
                book=j,
                n=len(r),
                model_count=len(keys),
                paragraphs=int(size[t]),
                load=start - a,
                shared=elapsed,
            )
        )
        print(j, len(r), round(elapsed, 3), flush=True)
    write(f"lexicon_score_{part}", stats)
    out = {}
    for k in keys:
        v = values[k].reshape(n, -1)
        ix = order(v, quota)
        if not np.isfinite(take(v, ix)).all():
            raise ArithmeticError("Uninitialized local ranking")
        out[k] = take(addresses[k].reshape(n, -1), ix)
    return out


def evaluate(part):
    phase = part.split("_")[0]
    stress = part.endswith("_masked")
    keys = KINDS
    if stress:
        keys = list(
            dict.fromkeys(
                [
                    *json.loads(PLAN.read_bytes()).values(),
                    "static_flat",
                    "bge_one",
                    "sse_one",
                    "transfer",
                ]
            )
        )
    size, p, _ = gate(phase, stress)
    estimates = heads(keys, p, size, part)
    np.savez_compressed(HOME / f"answers-{part}.npz", **estimates)
    a = Evaluation(phase)
    with np.load(TEMP / f"retrieved-{part}.npz") as baseline:
        np.testing.assert_array_equal(estimates["static_flat"], baseline["static"])
        estimates.update({k: baseline[k] for k in REFERENCES})
    for k, idx in estimates.items():
        a.evaluate(k, {i: idx[:, :i] for i in (1, 8, 32)})
    chosen = choose(pd.DataFrame(a.rows)) if phase == "val" else json.loads(PLAN.read_bytes())
    main = chosen["winner"]
    a.finish(
        "lexicon_" + part, main, extra=tuple(k for k in dict.fromkeys(chosen.values()) if k != main)
    )


if __name__ == "__main__":
    for job in sys.argv[1:]:
        assert job in ("val", "test", "test_masked")
        evaluate(job)
