"""Replay each actual fitted record and test matched widths on the same questions."""

import csv
import time
from collections import defaultdict

import numpy as np

from src.bearings import rank
from src.bearings_bank import Bank, read_doc
from src.compass import CAP, Packet, Reader, average
from src.compass_fit import Target, full
from src.data import RESULTS
from src.edge_data import digest
from src.rays_data import VOLUMES

from .carriers_fit import open_table
from .common import write
from .compass_grade import SCORES, estimates, numerical, previous, summary
from .hop_eval import Evidence
from .volume_data import full as book_text
from .volume_data import gold
from .widths_fit import FOLDER, choices

SEED = 41961
DRAWS = 20000
PAIRS = (
    *(
        (left, right, metric)
        for left, right in (("precision", "repeat"), ("field", "unmatched"), ("field", "maximum"))
        for metric in ("error", "overlap")
    ),
    ("field", "reference", "any3"),
    ("field", "reference", "complete8"),
)


def contrasts(panel, sizes, draws=DRAWS):
    names = sorted({k for a, b, _ in PAIRS for k in (a, b)})
    x = np.stack([panel[k] for k in names], axis=1)
    n = len(x)
    if (
        n != sum(sizes)
        or min(sizes) < 1
        or x.ndim != 3
        or x.shape[2] != len(SCORES) + 1
        or not np.isfinite(x).all()
        or x[:, :, 1].min() <= 0
        or draws < 1
    ):
        raise ValueError("Check within-title scores")
    actual = estimates(x.mean(axis=0))
    i, j, m = (
        [names.index(a) for a, b, k in PAIRS],
        [names.index(b) for a, b, k in PAIRS],
        [SCORES.index(k) for a, b, k in PAIRS],
    )
    rng = np.random.default_rng(SEED)
    distribution = np.empty((draws, len(PAIRS)))
    for start in range(0, draws, 125):
        part = slice(start, min(draws, start + 125))
        batch = part.stop - start
        keep = []
        for count in sizes:
            sample = rng.integers(count, size=(batch, count)) + np.arange(batch)[:, None] * count
            keep.append(np.bincount(sample.ravel(), minlength=batch * count).reshape(batch, count))
        means = ((np.hstack(keep) / n) @ x.reshape(n, -1)).reshape(batch, *x.shape[1:])
        calc = estimates(means)
        distribution[part] = calc[:, i, m] - calc[:, j, m]
    p = 0.025 / len(PAIRS)
    intervals = np.quantile(distribution, [0.025, 0.975, p, 1 - p], axis=0).T
    output = []
    for t, (left, right, k) in enumerate(PAIRS):
        value = actual[i[t], m[t]]
        other = actual[j[t], m[t]]
        lo, hi, lower, upper = intervals[t]
        output.append(
            dict(
                method=left,
                control=right,
                metric=k,
                n=n,
                value=value,
                alternative=other,
                delta=value - other,
                lo=lo,
                hi=hi,
                lower=lower,
                upper=upper,
                draws=draws,
                correction=len(PAIRS),
                seed=SEED,
            )
        )
    return output


def evaluate(b, shared, selected):
    bank = Bank.load(b)
    u, ids, ptr = (bank.ask[k] for k in ("v", "ids", "ptr"))
    meta = Evidence(book_text(b), gold(b))
    t = time.perf_counter()
    x = read_doc(b, "v")
    yy = average(full(x, bank.where.doc, u), ptr, bank.where.idf)
    teacher = time.perf_counter() - t
    if any(previous(b, rank(yy)).values()):
        raise ArithmeticError("Unexpected ranks")
    target = Target(yy)
    scores = {"reference": numerical(yy, target, meta)}
    trace = []
    with (RESULTS / "widths_ready.csv").open() as f:
        rows = {r["reader"]: r for r in csv.DictReader(f) if int(r["book"]) == b}
    if {k: r["candidate"] for k, r in rows.items()} != {k: s.key for k, s in selected.items()}:
        raise ArithmeticError("Wrong selection")
    seen = {}
    print(b, "teacher", round(teacher, 3), flush=True)
    for k, item in sorted(rows.items()):
        spec = item["candidate"]
        path = FOLDER / f"{b}-{spec}.vzc"
        h = digest(path)
        if h != item["sha256"] or path.stat().st_size > CAP:
            raise ValueError("Incorrect deployment")
        if h not in seen:
            t = time.perf_counter()
            packet = Packet.read(path.read_bytes(), shared)
            system = Reader(shared, packet)
            init = time.perf_counter() - t
            np.testing.assert_array_equal(packet.idf(ids), bank.where.idf)
            t = time.perf_counter()
            scores_here = system.score(u, ids, ptr)
            took = time.perf_counter() - t
            seen[h] = numerical(scores_here, target, meta)
            trace.append(
                dict(
                    book=b,
                    candidate=spec,
                    record=path.stat().st_size,
                    seconds=took,
                    init=init,
                    teacher=teacher,
                    source=x.nbytes,
                    sha256=h,
                )
            )
            print(b, spec, round(took, 3), flush=True)
        scores[k] = seen[h]
    return scores, meta.hops, trace


def main():
    shared = open_table("average")
    selected = choices(shared)
    groups = defaultdict(list)
    hops, rows, trace = [], [], []
    for b in VOLUMES:
        obs, hop, stats = evaluate(b, shared, selected[b])
        rows.extend(summary(b, obs, hop))
        trace.extend(stats)
        hops.append(hop)
        for k, x in obs.items():
            groups[k].append(x)
    panel = {k: np.concatenate(v) for k, v in groups.items()}
    joined = np.concatenate(hops)
    sizes = [len(v) for v in hops]
    if len(joined) != 406 or (joined == 4).sum() != 105:
        raise ArithmeticError("Incomplete panel")
    with np.load(RESULTS / "carriers_panels.npz") as f:
        np.testing.assert_array_equal(joined, f["hops"])
        np.testing.assert_array_equal(sizes, f["sizes"])
        np.testing.assert_allclose(panel["repeat"], f["field"], rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(panel["reference"], f["reference"], rtol=1e-12, atol=1e-14)
    rows.extend(summary("pooled", panel, joined))
    pairs = contrasts(panel, sizes)
    write("widths_scores", rows)
    write("widths_pairs", pairs)
    write("widths_reads", trace)
    np.savez_compressed(RESULTS / "widths_panels.npz", sizes=sizes, hops=joined, **panel)
    for r in pairs:
        print(r)
    print("completed", len(rows), len(trace), len(pairs))


if __name__ == "__main__":
    main()
