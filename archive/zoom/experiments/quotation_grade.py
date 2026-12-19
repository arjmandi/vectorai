"""Grade quotation schedules after the complete decisions and forecast hashes are recorded."""

import sys
import time

import numpy as np
import orjson

from src.data import RESULTS
from src.overview import tokens
from src.quotation_check import Answers
from src.quotation_game import FIELDS, SHOW
from src.quotation_order import search

from .common import write
from .ladder_data import ROOT
from .ladder_views import LEVELS
from .quotation_read import cases, check, output, signature
from .route_grade import verified

GRADED = (*SHOW, "oracle", "oracle_interval", "true_field")


def read(group):
    check(["", "_PLAN", "_GRADE", "_" + group])
    rows, ids, _, counts = verified(group)
    with np.load(output(group)) as f:
        if (
            f["method"].tolist() != list(SHOW)
            or not np.array_equal(f["ids"], ids)
            or not np.array_equal(f["counts"], counts)
        ):
            raise ValueError("Check prior schedule")
        return rows, ids, counts, f["plan"], f["sha256"]


def saved(group):
    return RESULTS / f"quotation_cases_{group}.npz"


def result(answer, submitted, market):
    truth = answer.completion()
    ideal = search(answer.q.sizes, answer.cap, truth)
    trials = np.vstack((submitted, answer.hindsight(), ideal.masks))
    scores = answer.metrics(trials)
    grids = np.vstack((market.sets[: len(FIELDS)], truth))
    error = answer.errors(grids)
    if np.any(scores["lost"]) or np.any(scores["disjoint"][: len(FIELDS) + 2]):
        raise ArithmeticError("Path shape changed")
    return scores, error


def run(group):
    rows, ids, counts, plans, hashes = read(group)
    begin = time.perf_counter()
    meta = []
    performance = []
    calibration = []
    rng = np.random.default_rng(8149)
    last = None
    for doc, n, j, view, q, cap, market, _ in cases(group, rows, ids, counts):
        if signature(market) != hashes[n, j]:
            raise ArithmeticError("A predicted response changed")
        if last != doc.part:
            last = doc.part
            labels = orjson.loads((ROOT / f"held-{last}.json").read_bytes())
        ref = labels[doc.i]
        if ref["id"] != ids[n]:
            raise ArithmeticError("Check label identity")
        target = tokens(ref["targets"][j])
        k = len(cap)
        selected = plans[n, j, :, :k]
        if np.any(plans[n, j, :, k:] != -1) or not np.array_equal(
            selected, market.serve(q.sizes, cap)[0]
        ):
            raise ArithmeticError("Prior plan drift")
        pieces = [tokens(text) for _, a, b, text in doc.quotes(view) if ref["body"][a:b] == text]
        # All runs are complete, verified against the held source. Their union is a closed
        # display and the implication graph has no connection across an excluded gap.
        if (
            len(pieces) != len(q.sizes)
            or [w for p in pieces for w in p] != doc.ids(view)
            or any(
                doc.group.scope.omitted(np.asarray(view)[q.owners == i]) for i in range(len(pieces))
            )
        ):
            raise ArithmeticError("Incomplete source quotation")
        t = time.perf_counter()
        ans = Answers.make(pieces, target, q, cap, rng, selected)
        u = time.perf_counter()
        scores, error = result(ans, selected, market)
        r = len(pieces)
        m = 1 << r
        meta.append(
            dict(
                part=doc.part,
                index=doc.i,
                id=doc.identifier,
                level=LEVELS[j],
                runs=r,
                words=len(view),
                screens=k,
                choices=int(np.count_nonzero(q.sizes <= cap[-2]) >= 2),
                masks=m,
                disjoint=m - 1 - r * (r + 1) // 2,
                checked=ans.verified,
                exact=u - t,
                grade=time.perf_counter() - u,
                best=(2.0 * ans.best[:-1] / ans.denom).mean(),
            )
        )
        performance.append(np.stack(list(scores.values()), axis=-1))
        calibration.append(np.stack(list(error.values()), axis=-1))
        if n % 120 == 0 and j == 2:
            print(group, doc.part, n, len(meta), round(time.perf_counter() - begin, 3), flush=True)
    if len(meta) != (counts >= 2).sum():
        raise ValueError("Panel incomplete")
    record = {
        k: [x[k] for x in meta]
        for k in ("part", "index", "id", "level", "runs", "screens", "choices")
    }
    np.savez_compressed(
        saved(group),
        **record,
        method=GRADED,
        fields=(*FIELDS, "true_field"),
        metrics=list(scores),
        diagnostics=list(error),
        response=np.stack(performance),
        errors=np.stack(calibration),
    )
    write("quotation_offers_" + group, meta)
    print(
        "verified",
        group,
        len(meta),
        sum(z["checked"] for z in meta),
        sum(z["masks"] for z in meta),
        round(time.perf_counter() - begin, 2),
        flush=True,
    )


if __name__ == "__main__":
    run(sys.argv[1])
