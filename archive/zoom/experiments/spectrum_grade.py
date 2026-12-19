"""Independent receipts, replay, and work-level qualification on the novel queue."""

import json
import sys

import numpy as np

from src.coincident_text import expanded
from src.data import CACHE
from src.edge_data import digest
from src.last_grade import complete
from src.library_search import MiniBook
from src.rapid_service import DIRECT, FULL
from src.river_service import TEACHER
from src.shelves_grade import titles as work_means
from src.spectrum_audit import DEPTHS, PRIMARY, RULES, audit_threshold, depths
from src.spectrum_live import (
    BASIC,
    CLOCKS,
    COLS,
    FIXED,
    MAIN,
    MENU,
    OLD,
    QUEUE,
    STATIC,
    WORKS,
    schedule,
    trial,
)
from src.spectrum_reader import CUT, DENSE, DEPTH, TARGET, coded, compile_postings, gloss
from src.static_tables import Table
from src.vertex_data import text, titles
from src.vertex_score import indices
from src.vertex_study import verify

from .common import write
from .dictionary_fetch import HOME as DICT
from .hop_eval import Evidence
from .spectrum_clock import path, transfer
from .spectrum_fit import read
from .spectrum_panel import replay
from .volume_data import gold

PRIOR = (FULL.name, DIRECT.name, TEACHER)
ALL = (*MENU, *PRIOR)
FIELDS = ("hit", "complete", "words", "exact", "sets", "depth", "rounds", "seconds")


def work(book, x, mask=None):
    idx, sizes = indices(book, np.ones(len(book), bool) if mask is None else mask)
    return work_means(x[idx], sizes)


def expected(k, tab, a, columns):
    """Use only the published rule and the paid rich scores of this depth."""
    n = len(tab["ids"])
    if k in STATIC:
        return tab["static"][:, STATIC.index(k)], None
    if k in BASIC:
        if k == "lexical":
            return tab["plain"][:, :CUT], None
        # The cheap logit order of the expanded list differs from nomination order.
        return None, None
    if k in FIXED:
        paid = np.full(n, DEPTHS[FIXED.index(k)])
    elif k in QUEUE:
        j = QUEUE.index(k)
        np.testing.assert_array_equal(a["values"][a["paid"], j], tab["z"][a["paid"], j])
        threshold = audit_threshold(tab["z"][a["draws"], j])
        if not np.all(a["limits"][:, j] == threshold):
            raise ArithmeticError("Wrong threshold")
        paid = depths(tab["stop"][:, j], threshold)
        paid[a["paid"]] = DEPTH
    elif k in WORKS:
        paid = depths(tab["stop"][:, RULES.index(PRIMARY)], columns[k])
    else:
        return None, None
    # Deliberately erase every unpurchased score before the final choice.
    visible = np.arange(DEPTH) < paid[:, None]
    masked = np.where(visible, tab["rich"], -np.inf)
    choose = np.lexsort((tab["ids"], -masked))[:, :CUT]
    if not np.all(choose < paid[:, None]):
        raise ArithmeticError("Unpaid address selected")
    result = np.take_along_axis(tab["ids"], choose, axis=1)
    target = tab["static"][:, STATIC.index(TARGET)]
    np.testing.assert_array_equal(np.all(result == target, axis=1), paid >= tab["last"])
    return result, paid


def receipts(split):
    if split == "pilot":
        group = (16, 17)
        verify("SPECTRUM-PILOT.sha256")
        val = replay("val")
        panel = {k: x[np.isin(val["book"], group)] for k, x in val.items()}
    else:
        verify("SPECTRUM-SERVICE-RESULTS.sha256")
        verify("SPECTRUM-REPLAY.sha256")
        group = titles("test")
        panel = replay("test")
    nominal = read("spectrum_" + split + "_calls")
    fn = path(split)
    n, m = len(panel["book"]), len(MENU)
    if (
        len(nominal) != 1
        or nominal[0]["sha256"] != digest(fn)
        or int(nominal[0]["calls"]) != n * m * 2
    ):
        raise ArithmeticError("Unexpected call manifest")
    with np.load(fn, allow_pickle=False) as t:
        a = dict(t)
    keys, times = a["keys"], a["clocks"]
    if (
        keys.shape != (n, m, CUT)
        or keys.dtype != np.uint16
        or tuple(a["names"]) != MENU
        or times.shape != (2, n, m, len(COLS))
        or times.dtype != np.int64
        or tuple(a["columns"]) != COLS
        or times.min() < 0
        or times[..., 0].min() <= 0
        or np.any(np.diff(np.sort(keys.astype(int), axis=-1), axis=-1) <= 0)
        or a["charge"].shape != (2, len(QUEUE))
        or a["charge"].min() <= 0
        or abs(float(nominal[0]["actual"]) - (times[..., 0].sum() + a["charge"].sum()) * 1e-9)
        > 1e-8
    ):
        raise ArithmeticError("Invalid service receipt")
    np.testing.assert_array_equal(times[..., 0], times[..., 1 : len(CLOCKS)].sum(-1))
    np.testing.assert_array_equal(times[0, ..., 5:9], times[1, ..., 5:9])
    np.testing.assert_array_equal(a["books"], panel["book"])
    draws, paid = trial(panel["book"])
    np.testing.assert_array_equal(a["draws"], draws)
    np.testing.assert_array_equal(a["paid"], paid)
    if not np.isnan(a["values"][~paid]).all():
        raise ValueError("Unpaid audit values")
    for r, phase, i, j, pos in schedule(paid, m):
        if times[r, i, j, -1] != pos or phase == int(paid[i]):
            raise ValueError("Unexpected issue ordering")
    c = transfer()
    checks = []
    for j, k in enumerate(MENU):
        ref, d = expected(k, panel, a, c)
        if ref is None:
            continue
        np.testing.assert_array_equal(keys[:, j], ref)
        if d is not None:
            np.testing.assert_array_equal(times[0, :, j, 5], d)
        checks.append(
            dict(
                name=k,
                n=n,
                compared=n * CUT,
                changed=0,
                blocked=int((DEPTH - d).sum()) if d is not None else 0,
            )
        )
    return group, a, panel, checks


def archival(b, ref, live):
    folder = CACHE / "river" / f"test-{b}.npz"
    if int(ref["book"]) != b or ref["sha256"] != digest(folder) or digest(text(b)) != ref["source"]:
        raise ArithmeticError("Unexpected previous output")
    with np.load(folder, allow_pickle=False) as t:
        names = tuple(t["names"])
        old = t["keys"]
    for k in OLD:
        np.testing.assert_array_equal(live[:, MENU.index(k)], old[:, names.index(k)])
    return old[:, [names.index(k) for k in PRIOR]]


def check_expansion(x, model, observed, order):
    base = MiniBook.build(x["docs"], {})
    p = compile_postings(base, expanded(model, x["docs"]))
    rows = []
    for line in x["questions"]:
        a, b, c, q = coded(line, base.vocab)
        ids, _ = p.rank(a, b, c, *gloss(model, line), q)
        rows.append(ids)
    rows = np.stack(rows)
    np.testing.assert_array_equal(rows[:, :CUT], observed)
    np.testing.assert_array_equal(np.sort(rows), np.sort(order))


def grades(split, books, a, panel):
    with_archive = split == "test"
    if with_archive:
        verify("RIVER-TEST.sha256")
        prior = read("river_test_calls")
    names = ALL if with_archive else MENU
    n, m = len(a["books"]), len(names)
    score = np.full((n, m, len(FIELDS)), np.nan, "d")
    hops = np.zeros(n, "i")
    aligned = np.zeros(n, bool)
    measured = a["clocks"]
    model = Table(DICT / "shimmer", "shimmer")
    for w, b in enumerate(books):
        loc = a["books"] == b
        x = json.loads(text(b).read_bytes())
        meta = Evidence(x, gold(b))
        if meta.n != loc.sum():
            raise ArithmeticError("Invalid book size")
        hops[loc] = meta.hops
        aligned[loc] = meta.aligned
        keys = a["keys"][loc]
        check_expansion(x, model, keys[:, MENU.index("expanded")], panel["ids"][loc])
        if keys.max() >= len(x["docs"]):
            raise ArithmeticError("Address outside novel")
        charge = measured[0, loc]
        length = np.array([len(s.encode()) for s in x["docs"]])
        np.testing.assert_array_equal(length[keys].sum(-1), charge[..., 8])
        for j, k in enumerate(MENU):
            d, count, rounds = charge[:, j, 5:8].T
            total = len(length) if k in OLD or k == "scan" else DEPTH
            if (
                np.any(count != total)
                or np.any(d > count)
                or np.any((d == 0) != (rounds == 0))
                or np.any(rounds > len(DEPTHS))
                or np.any((rounds > 0) & (d < CUT))
            ):
                raise ArithmeticError("Observation charge mismatch")
            if k in QUEUE or k in WORKS:
                # The second block brings the total from eight to twelve. A paid
                # full audit or an infinite threshold uses a single batch.
                many = rounds > 1
                np.testing.assert_array_equal(d[many], np.array(DEPTHS)[rounds[many] - 1])
                if not np.all(np.isin(d[~many], [CUT, DEPTH])):
                    raise ArithmeticError("Invalid one-shot depth")
            elif np.any(rounds > 1):
                raise ArithmeticError("Unexpected adaptive stop")
            if k in OLD or k in BASIC or k in STATIC:
                expected_full = k in OLD or k in DENSE or k == "scan"
                if np.any(d != (total if expected_full else 0)):
                    raise ArithmeticError("Invalid initial count")
        target = keys[:, MENU.index(TARGET)]
        if with_archive:
            keys = np.concatenate((keys, archival(b, prior[w], keys)), axis=1)
        for j, _ in enumerate(names):
            out = keys[:, j]
            rich = complete(out, meta)
            score[loc, j, 0] = complete(out[:, :3], meta)[:, 1]
            score[loc, j, 1:3] = rich[:, ::2]
            score[loc, j, 3] = np.all(out == target, axis=1)
            score[loc, j, 4] = np.all(np.sort(out) == np.sort(target), axis=1)
    for j, k in enumerate(MENU):
        score[:, j, 5] = measured[0, :, j, 5]
        score[:, j, 6] = measured[0, :, j, 7]
        score[:, j, 7] = measured[:, :, j, 0].mean(0) * 1.0e-9
        if k in QUEUE:
            score[:, j, 7] += a["charge"][:, QUEUE.index(k)].mean() * 1e-9 / n
    if not np.isfinite(score[:, : len(MENU)]).all() or not np.isfinite(score[:, :, :5]).all():
        raise ArithmeticError("Incomplete grading")
    possible = panel["last"] <= a["clocks"][0, :, MENU.index(MAIN), 5]
    np.testing.assert_array_equal(possible, score[:, MENU.index(MAIN), 3])
    return score, hops, aligned


def summaries(a, score, hops, aligned):
    names = ALL if score.shape[1] == len(ALL) else MENU
    times = a["clocks"][..., 0] * 1.0e-9
    labels = a["books"]
    rows = []
    for title, mask in (
        ("all", labels >= 0),
        ("four", hops == 4),
        ("drop37", labels != 37),
        ("mapped", aligned),
    ):
        values = work(labels, score, mask)
        reference = score[mask, MENU.index(TARGET), 1].astype(bool)
        for j, k in enumerate(names):
            x = score[mask, j]
            v = x[:, 1].astype(bool)
            p50, p95 = np.quantile(times[:, mask, j], [0.5, 0.95]) if k in MENU else ("", "")
            rows.append(
                dict(
                    name=k,
                    subset=title,
                    n=len(x),
                    works=len(values),
                    hits=int(x[:, 0].sum()),
                    answers=int(v.sum()),
                    gained=int((v & ~reference).sum()),
                    lost=int((~v & reference).sum()),
                    matched=int(x[:, 3].sum()),
                    same_set=int(x[:, 4].sum()),
                    **{
                        q: t if np.isfinite(t) else ""
                        for q, t in zip(FIELDS, values[:, j].mean(0), strict=True)
                    },
                    p50=p50,
                    p95=p95,
                    minimum=int(x[:, 5].min()) if k in MENU else "",
                    maximum=int(x[:, 5].max()) if k in MENU else "",
                )
            )
    return rows


def run(split):
    verify("SPECTRUM-GRADE.sha256")
    verify("SPECTRUM-THRESHOLDS.sha256")
    b, a, t, checks = receipts(split)
    score, hops, eligible = grades(split, b, a, t)
    checks.append(
        dict(name="expanded", n=len(hops), compared=len(hops) * CUT, changed=0, blocked=0)
    )
    prefix = "spectrum_" + split + "_"
    if split == "test":
        for k in OLD:
            checks.append(dict(name=k, n=len(hops), compared=len(hops) * CUT, changed=0, blocked=0))
    write(prefix + "parity", checks)
    rows = summaries(a, score, hops, eligible)
    write(prefix + "quality", rows)
    for row in rows:
        if row["name"] in (MAIN, TARGET) and row["subset"] == "all":
            print(
                split,
                row["name"],
                row["matched"],
                row["answers"],
                row["depth"],
                round(row["seconds"] * 1e3, 4),
                flush=True,
            )
    return a, t, score


if __name__ == "__main__":
    run(sys.argv[1])
