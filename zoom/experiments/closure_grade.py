"""Check the constrained optimizer on exact credits. Use the same held display, once."""

import sys
import time

import numpy as np
import orjson

from src.data import RESULTS
from src.overview import tokens
from src.route import solve
from src.route_close import Boundary
from src.route_watch import bounds

from .closure_read import MODES, POLICIES, check, file
from .edit_build import get
from .ladder_data import ROOT
from .ladder_views import sheets
from .route_grade import examples, verified
from .route_read import cache

ALL = (*POLICIES, "oracle", "unprotected", "unprotected_oracle")


def measurement(exact, rule, proposed, served, mode):
    rule.verify(proposed)
    a = rule.enlarge(exact.match)
    b = rule.general(exact.match)
    if a.value != b.value:
        raise ArithmeticError("Hindsight optimizers disagree")
    reference = np.stack((a.screens, bounds(served[0]), bounds(solve(exact.match).starts)))
    scores = exact.evaluate(np.concatenate([proposed, reference]))
    if (
        np.any(scores["lost"])
        or np.any(scores["unsafe"][:-2])
        or np.any(scores["area"][:-3] > scores["area"][-3] + 1e-10)
    ):
        raise ArithmeticError("Incorrect schedule")
    if mode == "uncut" and np.any(scores["cut"][:-2]):
        raise ArithmeticError("A quote was split")
    scores["legal_gap"] = scores["area"][-3] - scores["area"]
    scores["faster_than_prefix"] = scores["area"] - scores["area"][ALL.index("prefix")]
    return scores


def output(group):
    return RESULTS / f"closure_cases_{group}.npz"


def run(group):
    check(["", "_PLAN", "_GRADE", "_" + group])
    rows, ids, plans, widths = verified(group)
    with np.load(file(group)) as f:
        if (
            f["method"].tolist() != list(POLICIES)
            or f["modes"].tolist() != list(MODES)
            or not np.array_equal(f["ids"], ids)
            or not np.array_equal(f["counts"], widths)
        ):
            raise ValueError("Decision order")
        submitted = f["plan"].astype(int)
    start = time.perf_counter()
    meta = []
    result = []
    n = 0
    for p, schedule in rows.items():
        labels = orjson.loads((ROOT / f"held-{p}.json").read_bytes())
        with np.load(cache(p)) as predictions:
            for doc, ref, (_, i, ident, earlier) in zip(sheets(p), labels, schedule, strict=True):
                if not (ident == doc.identifier == ids[n] == ref["id"] and i == doc.i):
                    raise ArithmeticError("Mismatched identities")
                doc.target = [tokens(t) for t in ref["targets"]]
                views = get(p, i, True).unpack(earlier["direct"])
                for j, (key, exact, _, served) in enumerate(
                    examples(doc, views, ref, widths[n], plans[n], predictions)
                ):
                    k = key["count"]
                    if k < 2:
                        continue
                    scores = []
                    for h, mode in enumerate(MODES):
                        rule = Boundary(*exact.borders[2 * h : 2 * h + 2])
                        proposed = submitted[n, j, h, :, :k]
                        output_scores = measurement(exact, rule, proposed, served, mode)
                        scores.append(np.stack(list(output_scores.values()), axis=-1))
                    meta.append(key)
                    result.append(np.stack(scores))
                n += 1
                if i % 120 == 0:
                    print(
                        group,
                        p,
                        i,
                        n,
                        len(result),
                        round(time.perf_counter() - start, 2),
                        flush=True,
                    )
    if n != len(ids):
        raise ArithmeticError("Missing or repeated article records")
    data = {k: [x[k] for x in meta] for k in meta[0]}
    np.savez_compressed(
        output(group),
        **data,
        method=ALL,
        modes=MODES,
        metrics=list(output_scores),
        score=np.stack(result),
    )
    print("verified", group, n, len(result), round(time.perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
