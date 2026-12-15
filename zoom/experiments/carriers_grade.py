"""Read the selected packages without a source encoder and compare to the uncompressed teacher."""

import csv
import time
from collections import defaultdict

import numpy as np

from src.bearings import rank
from src.bearings_bank import Bank, read_doc
from src.compass import CAP, Packet, Reader, average
from src.compass_fit import Target, full
from src.compass_study import FOLDER as PRIOR
from src.data import RESULTS
from src.edge_data import digest
from src.rays_data import VOLUMES

from .carriers_fit import FOLDER, choices, open_table
from .common import write
from .compass_grade import SCORES, estimates, numerical, previous, summary
from .hop_eval import Evidence
from .volume_data import full as book_text
from .volume_data import gold

DRAWS = 20000
SEED = 41718
PAIRS = (
    *(
        ("field", alt, metric)
        for alt in ("previous", "initial", "maximum")
        for metric in ("error", "overlap")
    ),
    ("new", "common", "overlap"),
    ("field", "reference", "any3"),
    ("field", "reference", "complete8"),
)
REPEAT = {"previous": "field", "initial": "tilt_slope", "curvature": "tilt_angular"}


def paired(panel, sizes, draws=DRAWS):
    """Stratify by title, recompute each ratio per replicate and retain the sign of errors."""
    keys = sorted({k for a, b, _ in PAIRS for k in (a, b)})
    z = np.stack([panel[k] for k in keys], axis=1)
    n = len(z)
    if (
        not sizes
        or n != sum(sizes)
        or min(sizes) < 1
        or draws < 1
        or z.ndim != 3
        or z.shape[2] != 1 + len(SCORES)
        or not np.isfinite(z).all()
        or z[:, :, 1].min() <= 0
    ):
        raise ValueError("Check within-title scores")
    actual = estimates(z.mean(axis=0))
    left = [keys.index(a) for a, _, _ in PAIRS]
    right = [keys.index(b) for _, b, _ in PAIRS]
    idx = [SCORES.index(k) for _, _, k in PAIRS]
    rng = np.random.default_rng(SEED)
    values = np.empty((draws, len(PAIRS)), float)
    for start in range(0, draws, 200):
        sl = slice(start, min(draws, start + 200))
        batch = sl.stop - sl.start
        c = []
        for m in sizes:
            sample = rng.integers(m, size=(batch, m)) + np.arange(batch)[:, None] * m
            c.append(np.bincount(sample.ravel(), minlength=batch * m).reshape(batch, m))
        weights = np.hstack(c) / n
        y = estimates((weights @ z.reshape(n, -1)).reshape(batch, *z.shape[1:]))
        values[sl] = y[:, left, idx] - y[:, right, idx]
    p = 0.025 / len(PAIRS)
    intervals = np.quantile(values, [0.025, 0.975, p, 1 - p], axis=0).T
    comparisons = []
    for i, (a, b, k) in enumerate(PAIRS):
        value, alt = actual[left[i], idx[i]], actual[right[i], idx[i]]
        lo, hi, lower, upper = intervals[i]
        comparisons.append(
            dict(
                method=a,
                control=b,
                metric=k,
                n=n,
                value=value,
                alternative=alt,
                delta=value - alt,
                lo=lo,
                hi=hi,
                lower=lower,
                upper=upper,
                draws=draws,
                correction=len(PAIRS),
                seed=SEED,
            )
        )
    return comparisons


def records(name, selected):
    def subset(stem):
        with (RESULTS / (stem + ".csv")).open() as f:
            return [r for r in csv.DictReader(f) if int(r["book"]) == name]

    ready = {r["candidate"]: r for r in subset("carriers_ready")}
    older = {r["reader"]: r for r in subset("compass_choices_test")}
    if set(ready) != {s.name for s in selected.values()}:
        raise ValueError("Incomplete fits")
    labels = defaultdict(list)
    for tag, spec in selected.items():
        labels[(spec.table, FOLDER, spec.name, ready[spec.name]["sha256"])].append(tag)
    for tag, old in REPEAT.items():
        row = older[old]
        labels[("prior", PRIOR, row["candidate"], row["sha256"])].append(tag)
    for (table, folder, recipe, h), names in sorted(labels.items()):
        p = folder / f"{name}-{recipe}.vzc"
        if digest(p) != h or p.stat().st_size > CAP:
            raise ValueError("Missing or damaged record")
        yield table, p, h, recipe, sorted(names)


def evaluate(name, selected):
    bank = Bank.load(name)
    query = bank.ask
    u, ids, ptr = (query[k] for k in ("v", "ids", "ptr"))
    meta = Evidence(book_text(name), gold(name))
    started = time.perf_counter()
    x = read_doc(name, "v")
    yy = average(full(x, bank.where.doc, u), ptr, bank.where.idf)
    teacher = time.perf_counter() - started
    if any(previous(name, rank(yy)).values()):
        raise ArithmeticError("Address changes in repeated reference")
    target = Target(yy)
    scores = {"reference": numerical(yy, target, meta)}
    trace, seen = [], {}
    print("teacher", name, round(teacher, 3), flush=True)
    current = None
    for table, p, h, k, tags in records(name, selected):
        if table != current:
            shared = open_table(table)
            current = table
        if h not in seen:
            start = time.perf_counter()
            packet = Packet.read(p.read_bytes(), shared)
            service = Reader(shared, packet)
            init = time.perf_counter() - start
            np.testing.assert_array_equal(packet.idf(ids), bank.where.idf)
            start = time.perf_counter()
            y = service.score(u, ids, ptr)
            took = time.perf_counter() - start
            seen[h] = numerical(y, target, meta)
            trace.append(
                dict(
                    book=name,
                    table=table,
                    candidate=k,
                    record=p.stat().st_size,
                    init=init,
                    seconds=took,
                    teacher=teacher,
                    source=x.nbytes,
                    sha256=h,
                )
            )
            print(name, k, round(took, 3), flush=True)
        for tag in tags:
            scores[tag] = seen[h]
    if scores.keys() != {"reference", *REPEAT, *selected}:
        raise ArithmeticError("Incomplete comparison")
    return scores, meta.hops, trace


def reconcile(rows):
    with (RESULTS / "compass_scores.csv").open() as f:
        prior = {(r["book"], r["reader"], r["subset"]): r for r in csv.DictReader(f)}
    seen = 0
    for r in rows:
        k = r["reader"]
        if k not in REPEAT and k != "reference":
            continue
        old = prior[str(r["book"]), REPEAT.get(k, k), r["subset"]]
        np.testing.assert_allclose(
            [r[x] for x in SCORES], [float(old[x]) for x in SCORES], rtol=1e-12, atol=1e-14
        )
        seen += 1
    if seen != 4 * 2 * (len(VOLUMES) + 1):
        raise ArithmeticError("Incomplete prior panel")


def main():
    selection = choices()
    groups = defaultdict(list)
    hops, rows, clocks = [], [], []
    for name in VOLUMES:
        observed, strata, trace = evaluate(name, selection)
        rows.extend(summary(name, observed, strata))
        hops.append(strata)
        clocks.extend(trace)
        for k, v in observed.items():
            groups[k].append(v)
    joined = {k: np.concatenate(v) for k, v in groups.items()}
    sizes = [len(v) for v in hops]
    if sum(sizes) != 406 or np.count_nonzero(np.concatenate(hops) == 4) != 105:
        raise ArithmeticError("Unexpected panel size")
    rows.extend(summary("pooled", joined, np.concatenate(hops)))
    reconcile(rows)
    effects = paired(joined, sizes)
    write("carriers_scores", rows)
    write("carriers_reads", clocks)
    write("carriers_pairs", effects)
    np.savez_compressed(
        RESULTS / "carriers_panels.npz", sizes=sizes, hops=np.concatenate(hops), **joined
    )
    for row in effects:
        print(row)
    print("completed", len(rows), len(clocks), len(effects))


if __name__ == "__main__":
    main()
