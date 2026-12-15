"""Verify the frozen subset law, decode all chosen quotes and recompute actual matches."""

import hashlib
import sys
import time

import numpy as np
import orjson

from src.data import RESULTS
from src.overview import tokens
from src.quotation_check import Answers
from src.quotation_flow import Layout
from src.quotation_heads import FIELDS, SHOW, curve, serve
from src.subview_offer import WIDTH

from .common import write
from .edit_build import get
from .ladder_data import ROOT
from .ladder_views import LEVELS, sheets
from .quotation_grade import read
from .quotation_report import load
from .sets_read import check, load_cache, saved


def output(group):
    return RESULTS / f"sets_cases_{group}.npz"


def records(group):
    check(["", "_PLAN", "_FROZEN", "_GRADE", "_TRAIN", "_BUILD", "_" + group])
    rows, ids, counts, _, _ = read(group)
    with np.load(saved(group)) as f:
        if (
            f["method"].tolist() != list(SHOW)
            or not np.array_equal(f["ids"], ids)
            or not np.array_equal(f["counts"], counts)
        ):
            raise ValueError("Check prior schedule")
        return rows, ids, counts, f["plan"], f["sha256"]


def run(group):
    rows, ids, counts, masks, hashes = records(group)
    old, previous, _, names, _ = load(group)
    t0 = time.perf_counter()
    meta = []
    score = []
    err = []
    gen = np.random.default_rng(7268)
    n = 0
    for p, spec in rows.items():
        labels = orjson.loads((ROOT / f"held-{p}.json").read_bytes())
        for doc, ref, (_, i, ident, earlier) in zip(sheets(p), labels, spec, strict=True):
            if not (ident == doc.identifier == ids[n] == ref["id"] and i == doc.i):
                raise ArithmeticError("Incorrect paper identities")
            view = get(p, i, True).unpack(earlier["direct"])
            for j, (k, v) in enumerate(zip(counts[n], view, strict=True)):
                if k < 2:
                    continue
                z = len(meta)
                if old.id.iloc[z] != ident or old.level.iloc[z] != LEVELS[j]:
                    raise ArithmeticError("Older panel order differs")
                q = Layout.build(v, doc.z[list(v)], WIDTH)
                cap = np.arange(1, k + 1) * WIDTH
                predicted = curve(load_cache(p, i, j), q.term)
                hash_value = hashlib.sha256(np.ascontiguousarray(predicted).data).hexdigest()
                selected = masks[n, j, :, :k]
                if hash_value != hashes[n, j] or not np.array_equal(
                    serve(q.sizes, cap, predicted), selected
                ):
                    raise ArithmeticError("Frozen schedule changed")
                pieces = [
                    tokens(text) for _, a, b, text in doc.quotes(v) if ref["body"][a:b] == text
                ]
                if (
                    len(pieces) != len(q.sizes)
                    or [w for s in pieces for w in s] != doc.ids(v)
                    or any(
                        doc.group.scope.omitted(np.asarray(v)[q.owners == u])
                        for u in range(len(pieces))
                    )
                ):
                    raise ArithmeticError("Incomplete source quotation")
                target = tokens(ref["targets"][j])
                ans = Answers.make(pieces, target, q, cap, gen, selected)
                value = ans.metrics(selected)
                error = ans.errors(predicted)
                oracle = previous["oracle"][z, names.index("area")]
                if (
                    not np.allclose(value["regret"] + value["area"], oracle, atol=1.0e-10)
                    or value["lost"].any()
                    or value["disjoint"][SHOW.index("contiguous")] > 0
                ):
                    raise ArithmeticError("Lost coverage or a changed oracle")
                meta.append(
                    dict(
                        part=p,
                        index=i,
                        id=doc.identifier,
                        level=LEVELS[j],
                        runs=len(pieces),
                        masks=len(ans.match),
                        verified=ans.verified,
                    )
                )
                score.append(np.stack(list(value.values()), axis=-1))
                err.append(np.stack(list(error.values()), axis=-1))
            n += 1
            if i % 120 == 0:
                print(group, p, i, n, len(meta), round(time.perf_counter() - t0, 3), flush=True)
    if n != len(ids) or len(meta) != len(old):
        raise ValueError("Incomplete grading run")
    write("sets_offers_" + group, meta)
    values = {k: [a[k] for a in meta] for k in ("id", "level", "part", "runs")}
    np.savez_compressed(
        output(group),
        **values,
        method=SHOW,
        fields=FIELDS,
        metrics=list(value),
        diagnostics=list(error),
        response=np.stack(score),
        errors=np.stack(err),
    )
    print("verified", len(ids), len(meta), round(time.perf_counter() - t0, 3), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
