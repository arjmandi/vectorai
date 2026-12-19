"""Grade only sealed decisions and verify scores against a separate LCS implementation."""

import sys
import time

import numpy as np
import orjson
from rapidfuzz.distance import LCSseq

from src.overview import tokens
from src.route import defects, independent, solve
from src.route_watch import Score, bounds

from .common import write
from .edit_build import get
from .ladder_data import ROOT
from .ladder_views import LEVELS, sheets
from .route_controls import reference, units
from .route_read import FIELDS, METHODS, RULES, cache, path, paths, verify
from .subview_policy import digest

HINDSIGHT = ("oracle", "oracle_risk", "oracle_free")


def verified(group):
    rows = verify(group, True)
    with np.load(path(group)) as data:
        if data["method"].tolist() != list(METHODS) or data["columns"].tolist() != list(RULES):
            raise ArithmeticError("Methods have changed")
        if data["panels"].tolist() != list(rows):
            raise ArithmeticError("Panels have changed")
        for p, sha in zip(rows, data["sha256"], strict=True):
            if sha != digest(cache(p)):
                raise ArithmeticError("Predictions changed for " + p)
        return rows, data["ids"], data["plan"], data["counts"]


def records(meta, names, values):
    return [
        dict(**meta, method=m, **{k: v[i] for k, v in values.items()}) for i, m in enumerate(names)
    ]


def score(doc, view, ref):
    sizes = units(view)
    exact = reference(doc, view, ref)
    if exact.total != LCSseq.similarity(doc.ids(view), ref):
        raise ArithmeticError("Full offer changed")
    result = Score.from_offer(view, sizes, doc.group.scope, exact, ref)
    if defects(result.match)[0] or doc.group.scope.omitted(view):
        raise ArithmeticError("Changed quotation or match grid")
    return result


def examples(doc, views, ref, counts, plan, predictions):
    for j, (view, k) in enumerate(zip(views, counts, strict=True)):
        if len(units(view)) != k:
            raise ArithmeticError("Unexpected group size")
        key = dict(
            part=doc.part,
            index=doc.i,
            id=doc.identifier,
            level=LEVELS[j],
            count=k,
            words_full=len(view),
        )
        target = tokens(ref["targets"][j])
        grid = predictions[f"{doc.i}_{j}"]
        if k < 2:
            yield key, None, None, None
            continue
        served = plan[j, :, :k].astype(int)
        if not np.array_equal(paths(grid), served) or np.any(plan[j, :, k:] != -1):
            raise ArithmeticError("Changes to decision")
        exact = score(doc, view, target)
        assert np.isclose(exact.value[0, -1], doc.quick(j, view))
        yield key, exact, grid, served


def run(group):
    rows, ids, plans, widths = verified(group)
    start = time.perf_counter()
    totals, cases, diagnostics = [], [], []
    n = 0
    for p, schedules in rows.items():
        labels = orjson.loads((ROOT / f"held-{p}.json").read_bytes())
        with np.load(cache(p)) as predictions:
            for doc, ref, (_, i, ident, earlier) in zip(sheets(p), labels, schedules, strict=True):
                if not (ident == doc.identifier == ids[n] == ref["id"] and i == doc.i):
                    raise ArithmeticError("Mismatched identities")
                doc.target = [tokens(t) for t in ref["targets"]]
                views = get(p, i, True).unpack(earlier["direct"])
                for key, exact, grid, served in examples(
                    doc, views, ref, widths[n], plans[n], predictions
                ):
                    if exact is None:
                        totals.append(dict(**key, eligible=0, intervals=0, incompatible=0))
                        continue
                    k = key["count"]
                    optimal = solve(exact.match)
                    minimax = solve(exact.match, True)
                    free = independent(exact.match)
                    oracle = np.stack([optimal.starts, minimax.starts, free])
                    totals.append(
                        dict(
                            **key,
                            eligible=1,
                            intervals=k * (k + 1) // 2 - 1,
                            incompatible=int(minimax.value > 0),
                        )
                    )
                    all_plans = np.vstack([served, oracle])
                    values = exact.evaluate(bounds(all_plans))
                    if (
                        values["lost"][: METHODS.index("independent")].any()
                        or values["lost"][-3:-1].any()
                    ):
                        raise ArithmeticError("Non-nested display")
                    cases.extend(records(key, METHODS + HINDSIGHT, values))
                    results = exact.accuracy(grid[: len(FIELDS)])
                    if (values["regret"][: len(FIELDS)] > results["oscillation"] + 1e-10).any():
                        raise ArithmeticError("Prediction bound failed")
                    diagnostics.extend(records(key, FIELDS, results))
                n += 1
                if i % 120 == 0:
                    print(
                        group,
                        p,
                        i,
                        n,
                        len(cases),
                        round(time.perf_counter() - start, 3),
                        flush=True,
                    )
    if n != len(ids) or len(totals) != 3 * n:
        raise ArithmeticError("Missing or repeated article records")
    write("route_offers_" + group, totals)
    write("route_cases_" + group, cases)
    write("route_error_" + group, diagnostics)
    print(group, n, len(cases), len(diagnostics), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
