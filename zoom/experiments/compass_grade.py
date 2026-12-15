"""Read the deployed records on a new question panel after every choice is locked."""

import csv
import time
from collections import defaultdict

import numpy as np

from src.bearings import rank
from src.bearings_bank import FOLDER as PRIOR
from src.bearings_bank import Bank, read_doc
from src.compass import CAP, Packet, Reader, Shared, average
from src.compass_fit import Target, full
from src.compass_study import FOLDER
from src.data import RESULTS
from src.edge_data import digest
from src.rays_data import VOLUMES

from .bearings_grade import FIELDS, quality
from .common import write
from .hop_eval import Evidence
from .volume_data import full as book_text
from .volume_data import gold

DRAWS = 20000
SEED = 41371
SCORES = ("error", "overlap", *FIELDS)
PAIRS = (
    ("vector", "error"),
    ("vector", "overlap"),
    ("other", "error"),
    ("other", "overlap"),
    ("reference", "any3"),
    ("reference", "complete8"),
)


def estimates(values):
    if values.shape[-1] != len(SCORES) + 1:
        raise ValueError("Check score array")
    return np.concatenate(
        (
            np.sqrt(values[..., :1] / values[..., 1:2]),
            values[..., 2:],
        ),
        axis=-1,
    )


def paired(panel, sizes, draws=DRAWS):
    baseline = "field"
    keys = ("field", "vector", "other", "reference")
    size = sum(sizes)
    if min(sizes) <= 0 or draws < 1:
        raise ValueError("Empty book")
    values = np.stack([panel[k] for k in keys], axis=1)
    if size != len(values) or not np.isfinite(values).all() or values[:, 0, 1].sum() <= 0:
        raise ValueError("Invalid panel")
    ave = estimates(values.mean(axis=0))

    def diff(s):
        return np.stack(
            [s[..., 0, SCORES.index(k)] - s[..., keys.index(r), SCORES.index(k)] for r, k in PAIRS],
            axis=-1,
        )

    central = diff(ave)
    rng = np.random.default_rng(SEED)
    distribution = np.empty((draws, len(PAIRS)))
    for start in range(0, draws, 200):
        sl = slice(start, min(start + 200, draws))
        count = sl.stop - sl.start
        c = np.zeros((count, size))
        a = 0
        for n in sizes:
            z = rng.integers(n, size=(count, n)) + np.arange(count)[:, None] * n
            c[:, a : a + n] = np.bincount(z.ravel(), minlength=count * n).reshape(count, n)
            a += n
        mean = ((c / size) @ values.reshape(size, -1)).reshape(count, *values.shape[1:])
        if np.any(mean[:, :, 1] <= 0):
            raise ArithmeticError("Zero reference in resample")
        distribution[sl] = diff(estimates(mean))
    cut = 0.025 / len(PAIRS)
    intervals = np.quantile(distribution, [0.025, 0.975, cut, 1 - cut], axis=0).T
    output = []
    for i, ((r, measure), (lo, hi, lower, upper)) in enumerate(zip(PAIRS, intervals, strict=True)):
        j = SCORES.index(measure)
        output.append(
            dict(
                method=baseline,
                control=r,
                metric=measure,
                n=size,
                value=ave[0, j],
                alternative=ave[keys.index(r), j],
                delta=central[i],
                lo=lo,
                hi=hi,
                lower=lower,
                upper=upper,
                draws=draws,
                seed=SEED,
                correction=len(PAIRS),
            )
        )
    return output


def summary(book, data, hops):
    if len(hops) != len(data["field"]):
        raise ValueError("Wrong question count")
    rows = []
    for name in sorted(data):
        for subset, m in (("all", np.ones(len(hops), bool)), ("four", hops == 4)):
            if np.any(m):
                x = estimates(data[name][m].mean(axis=0))
                rows.append(
                    dict(
                        book=book,
                        reader=name,
                        subset=subset,
                        n=int(m.sum()),
                        **dict(zip(SCORES, x, strict=True)),
                    )
                )
    return rows


def numerical(y, ref, meta):
    idx = rank(y)
    compared = ref.compare(y)
    return np.column_stack((compared.loss, compared.energy, compared.overlap, quality(meta, idx)))


def previous(book, base):
    with np.load(PRIOR / f"{book}-orders.npz") as f:
        idx = f["v_log_t05_idf"]
    return {
        f"set{k}": int(
            np.any(np.sort(idx[:, :k], axis=1) != np.sort(base[:, :k], axis=1), axis=1).sum()
        )
        for k in [1, 3, 8, 32]
    }


def volume(book, shared, choices):
    original = Bank.load(book)
    query = original.ask
    u, ptr, ids = query["v"], query["ptr"], query["ids"]
    meta = Evidence(book_text(book), gold(book))
    start = time.perf_counter()
    x = read_doc(book, "v")
    y = average(full(x, original.where.doc, u), ptr, original.where.idf)
    teacher = time.perf_counter() - start
    reference = Target(y)
    data = {"reference": numerical(y, reference, meta)}
    changed = previous(book, rank(y))
    print("teacher", book, len(query["ptr"]) - 1, changed, round(teacher, 3), flush=True)
    stats = []
    seen = {}
    for choice in sorted(choices, key=lambda record: record["reader"]):
        k = choice["reader"]
        name = choice["candidate"]
        if name not in seen:
            file = FOLDER / f"{book}-{name}.vzc"
            if digest(file) != choice["sha256"] or file.stat().st_size > CAP:
                raise ValueError("Wrong private deployment file")
            started = time.perf_counter()
            packet = Packet.read(file.read_bytes(), shared)
            deployed = Reader(shared, packet)
            init = time.perf_counter() - started
            np.testing.assert_array_equal(packet.idf(ids), original.where.idf)
            started = time.perf_counter()
            scores = deployed.score(u, ids, ptr)
            took = time.perf_counter() - started
            measures = numerical(scores, reference, meta)
            stats.append(
                dict(
                    book=book,
                    candidate=name,
                    reader=k,
                    source_values=x.nbytes,
                    record=file.stat().st_size,
                    factor=x.nbytes / file.stat().st_size,
                    teacher=teacher,
                    initialize=init,
                    seconds=took,
                    **changed,
                )
            )
            seen[name] = measures
            print("record", book, name, round(took, 3), flush=True)
        data[k] = seen[name]
    return data, meta.hops, stats


def main():
    with (RESULTS / "compass_choices_test.csv").open() as f:
        items = list(csv.DictReader(f))
    if len(items) != 13 * len(VOLUMES):
        raise ValueError("Check bound comparison")
    share = Shared.load(FOLDER / "shared.npz")
    groups = defaultdict(list)
    pieces = []
    rows = []
    usage = []
    for b in VOLUMES:
        matrix, hops, stats = volume(b, share, [r for r in items if int(r["book"]) == b])
        rows.extend(summary(b, matrix, hops))
        for key, z in matrix.items():
            groups[key].append(z)
        pieces.append(hops)
        usage.extend(stats)
    panel = {k: np.concatenate(v) for k, v in groups.items()}
    joined = np.concatenate(pieces)
    sizes = [len(x) for x in pieces]
    if len(joined) != 406 or len(panel) != 14:
        raise ArithmeticError("Missing address outcome")
    rows.extend(summary("pooled", panel, joined))
    effects = paired(panel, sizes)
    write("compass_scores", rows)
    write("compass_pairs", effects)
    write("compass_reads", usage)
    for x in effects:
        print(x, flush=True)
    print("completed", len(rows), len(effects), len(usage))


if __name__ == "__main__":
    main()
