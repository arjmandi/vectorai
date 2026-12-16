"""Independent measurement. Test evaluation requires the actual service receipts."""

import json
import sys
import time

import numpy as np

from src.edge_data import digest
from src.last_grade import complete
from src.river_service import compile_tree
from src.spectrum import FLOOR, TIMES, scan
from src.spectrum_audit import EARLY, RULES, SCHEMES, depths, inspect, quantile
from src.spectrum_reader import (
    CHEAP,
    CUT,
    DEPTH,
    FAMILIES,
    PLAIN,
    TARGET,
    Book,
    dense,
    top,
)
from src.vertex_data import TOTAL, text, titles
from src.vertex_study import verify

from .common import write
from .hop_eval import Evidence
from .spectrum_fit import HOME, inputs, read, restore, tables
from .volume_data import gold

STATIC = (*FAMILIES, "scan")


def path(split, b):
    if split not in ("val", "test") or b not in titles(split):
        raise ValueError("Check book identity")
    return HOME / f"{split}-observed-{b}.npz"


def probe(book, q, ids, observed):
    """Scan all rows in the original coordinates and audit summary moments."""
    r = book.field
    rates = r.energy / r.energy[0]
    full = scan(book.vectors, q, r.basis, rates)
    _, m = r.moments(q, [*TIMES, *TIMES], [0, 0, 0, 1, 1, 1])
    y = full[:3]
    # Time derivatives in the original basis. Compare every cross term.
    h = (q @ r.basis) * np.exp(-np.asarray(TIMES)[:, None] * rates)
    dy = ((-rates * h) @ r.basis.T) @ book.vectors.T
    z = np.vstack((y, dy))
    ref = np.cov(z, ddof=0)
    err = np.max(abs(m.mean - z.mean(1)))
    ve = np.max(abs(m.centered / m.size - ref))
    np.testing.assert_allclose(err, 0, atol=2e-10)
    np.testing.assert_allclose(ve, 0, atol=2e-10)
    np.testing.assert_allclose(observed, full[:, ids], rtol=2e-5, atol=5e-6)

    # Linear example. Its moment test does not apply to a fitted tree.
    w = np.array([1.5, 1.0, 1.0])
    score = w @ full[3:6]
    hidden = np.ones(len(score), bool)
    hidden[ids] = False
    cutoff = np.partition(score[ids], -CUT)[-CUT]
    sd = np.sqrt(np.maximum(FLOOR**2, np.diag(m.centered)[:3] / m.size))
    c = w / sd
    total = c @ m.centered[:3, :3] @ c
    h = hidden.sum()
    mean = -np.sum(score[ids]) / h
    rem = total - score[ids] @ score[ids] - h * mean * mean
    bound = mean + np.sqrt(max(0.0, (1.0 - 1.0 / h) * rem))
    actual = score[hidden].max()
    if bound < actual - 1e-6:
        raise ArithmeticError("Moment bound was violated")
    errs = np.max(abs(observed - full[:, ids]), 1).reshape(3, 3).max(1)
    diag = np.diag(m.centered) / m.size
    cross = m.centered[:3, 3:].diagonal() / m.size
    sq = diag[3:] / sd**2 - np.where(diag[:3] > FLOOR**2, cross**2 / sd**4, 0.0)
    speed = np.mean(full[6:] ** 2, axis=1)
    np.testing.assert_allclose(speed, sq, atol=2e-8, rtol=1e-6)
    return dict(
        mean=err,
        cov=ve,
        raw=errs[0],
        z=errs[1],
        slope=errs[2],
        speed0=speed[0],
        speed16=speed[1],
        speed256=speed[2],
        bound=bound,
        peak=actual,
        cutoff=cutoff,
        certified=int(cutoff > bound),
        sufficient=int(cutoff > actual),
    )


def readers(book, s, native, models, check):
    p = book.inputs(s)
    out = {}
    scores = {}
    for k in FAMILIES:
        ids, x = p[k]
        v = native[k].read(x)
        if check:
            ref = models[k].predict(x.T, prediction_type="RawFormulaVal", thread_count=1)
            np.testing.assert_allclose(v, ref, rtol=0.0, atol=1.0e-13)
            sample = book.request(s, k in PLAIN)
            keys = np.arange(1, DEPTH, 3)
            np.testing.assert_array_equal(x[:, keys], book.design(k, s, sample, keys))
        out[k] = top(ids, v)
        scores[k] = v
    sse = dense(book.tables["sse"], s)
    candidate = book.request(s)
    ids = candidate.ids
    x = book.design("scan", s, candidate, None)
    v = native[TARGET].read(x)
    out["scan"] = top(ids, v)
    info = probe(book, sse, ids, p["slope"][1][-9:])
    info.update(
        tree=float(np.max(abs(v - scores[TARGET]))), changed=int(np.any(out[TARGET] != out["scan"]))
    )
    order = np.lexsort((ids, -scores[CHEAP]))
    seq = ids[order]
    cheap, rich = scores[CHEAP][order], scores[TARGET][order]
    last, stop, z = inspect(seq, cheap, rich)
    if not np.array_equal(top(seq, rich), out[TARGET]):
        raise ArithmeticError("Different restricted order")
    return dict(
        ids=seq,
        plain=p["word"][0],
        cheap=cheap,
        rich=rich,
        last=last,
        stop=stop,
        z=z,
        static=np.stack([out[k] for k in STATIC]),
    ), info


def record(b, split, t, native, models):
    source = json.loads(text(b).read_bytes())
    book, _ = Book.write(source["docs"], t)
    receipts = []
    rows = []
    for j, s in enumerate(source["questions"]):
        result, details = readers(book, s, native, models, j < 3)
        receipts.append(result)
        rows.append(details)
    tab = {k: np.stack([r[k] for r in receipts]) for k in receipts[0]}
    fn = path(split, b)
    tmp = fn.with_suffix(".stage.npz")
    np.savez_compressed(tmp, **tab)
    tmp.replace(fn)
    identities = dict(
        book=b,
        n=len(rows),
        paragraphs=len(source["docs"]),
        source=digest(text(b)),
        sha256=digest(fn),
    )
    numeric = dict(book=b, n=len(rows))
    for k in rows[0]:
        op = (
            sum
            if k in ("certified", "sufficient", "changed")
            else (np.mean if k.startswith("speed") or k in ("bound", "peak", "cutoff") else max)
        )
        numeric[k] = op([r[k] for r in rows])
    # Labels enter only after the numerical service record has been written.
    meta = Evidence(source, gold(b))
    quality = []
    for title, mask in (("all", np.ones(meta.n, bool)), ("four", meta.hops == 4)):
        if not mask.any():
            continue
        for k, ids in [(k, tab["static"][:, j]) for j, k in enumerate(STATIC)] + [
            ("plain_ceiling", tab["plain"]),
            ("expanded_ceiling", tab["ids"]),
        ]:
            opener = ids if ids.shape[1] == DEPTH else ids[:, :3]
            a = complete(opener, meta)[mask, 1]
            y = complete(ids, meta)[mask, 0]
            quality.append(
                dict(
                    book=b,
                    subset=title,
                    name=k,
                    n=mask.sum(),
                    mapped=meta.aligned[mask].sum(),
                    hits=int(a.sum()),
                    answers=int(y.sum()),
                    hit=a.mean(),
                    complete=y.mean(),
                )
            )
    return identities, numeric, quality


def replay(split):
    records = read("spectrum_" + split + "_files")
    tables = []
    for b, item in zip(titles(split), records, strict=True):
        fn = path(split, b)
        if (
            int(item["book"]) != b
            or item["sha256"] != digest(fn)
            or digest(text(b)) != item["source"]
        ):
            raise ValueError("Wrong transcript")
        with np.load(fn, allow_pickle=False) as t:
            tab = dict(t)
        if len(tab["ids"]) != int(item["n"]):
            raise ArithmeticError("Incorrect number of questions")
        tab["book"] = np.full(len(tab["ids"]), b)
        tables.append(tab)
    groups = {k: np.concatenate([t[k] for t in tables]) for k in tables[0]}
    if len(groups["ids"]) != TOTAL[split][0]:
        raise ArithmeticError("Wrong calibration population")
    return groups


def calibrate(tab):
    rows = []
    for j, name in enumerate(RULES):
        for scheme in SCHEMES:
            threshold = quantile(tab["z"][:, j], tab["book"], scheme)
            paid = depths(tab["stop"][:, j], threshold)
            right = paid >= tab["last"]
            if np.any(~right & (tab["z"][:, j] <= threshold)):
                raise ArithmeticError("Failure below threshold")
            rows.append(
                dict(
                    rule=name,
                    scheme=scheme,
                    threshold=threshold,
                    n=len(paid),
                    exact=right.sum(),
                    opened=paid.mean(),
                    max_opened=paid.max(),
                    min_opened=paid.min(),
                    distinct=len(np.unique(paid)),
                    checkpoints=len(EARLY),
                )
            )
    return rows


def panel(split):
    if split not in ("val", "test"):
        raise ValueError("Unknown group")
    inputs(split)
    verify("SPECTRUM-CALIBRATION.sha256")
    if split == "test":
        verify("SPECTRUM-SERVICE-RESULTS.sha256")
    t, models = tables(), restore()
    native = {k: compile_tree(v) for k, v in models.items()}
    files = []
    numerics = []
    quality = []
    for b in titles(split):
        before = time.perf_counter()
        record_row, info, grades = record(b, split, t, native, models)
        files.append(record_row)
        numerics.append(info)
        quality.extend(grades)
        print(b, info["n"], info["changed"], round(time.perf_counter() - before, 3), flush=True)
    prefix = "spectrum_" + split + "_"
    write(prefix + "files", files)
    write(prefix + "checks", numerics)
    write(prefix + "ranking", quality)
    tab = replay(split)
    if split == "val":
        write("spectrum_thresholds", calibrate(tab))


if __name__ == "__main__":
    panel(sys.argv[1])
