"""Fresh questions through partial and whole readers. Verify separately."""

from dataclasses import dataclass
from time import perf_counter_ns

import numpy as np

from .last_live import best, query
from .neighbor import COUNTS, RULES
from .neighbor_live import FIELDS, buy, initial
from .shelves_grade import resamples, titles
from .vertex_score import indices

FULL = {"prefix34": 34, "prefix55": 55, "prefix58": 58}
READERS = ("all", "coarse", *FULL, *RULES)
DIMS = (
    "seconds",
    "encode",
    "first",
    "fine",
    "return_text",
    "bytes",
    "pairs",
    "distinct",
    "candidates",
    "scans",
)
RATIOS = tuple(
    (method, key) for key in ("seconds", "fine") for method in ("prefix55", "band", "rank")
)


def schedule(b, n):
    if b < 0 or n < 1:
        raise ValueError("Check batch")
    rng = np.random.default_rng(8149 + b)
    order = rng.permutation(n)
    arms = [rng.permutation(len(READERS)) for _ in range(n)]
    for trial, inc in enumerate((1, -1)):
        for i in order[::inc]:
            for a in arms[i][::inc]:
                yield trial, int(i), READERS[a]


@dataclass
class Reply:
    ids: tuple
    passages: tuple
    measurements: tuple
    bill: np.ndarray
    query: np.ndarray


class Service:
    def __init__(self, encoder, docs, coarse, fine, small, widths, plans, form):
        if (
            len(docs) < 58
            or len(widths) != len(docs)
            or widths.dtype.kind not in "iu"
            or widths.min() < 0
            or widths.max() > 300
            or set(plans) != set(RULES)
            or any(plans[p].rule != p for p in RULES)
        ):
            raise ValueError("Check collection")
        self.encoder = encoder
        self.docs = docs
        self.word = coarse
        self.full = fine
        self.partial = small
        self.widths = widths
        self.total = int(widths.sum())
        self.plans = plans
        self.form = form

    def serve(self, question, arm):
        start = perf_counter_ns()
        q = query(self.encoder(question))
        before = perf_counter_ns()
        bill = None
        if arm == "all":
            mid = before
            ids = best(self.full.full(q), 8)
            pairs, distinct, n, scans = self.total * 32, self.total, len(self.docs), 1
        elif arm == "coarse":
            ids = best(self.word.full(q), 8)
            mid = perf_counter_ns()
            pairs, distinct, n, scans = 0, 0, 0, 0
        elif arm in FULL:
            n = FULL[arm]
            selected = best(self.word.full(q), n)
            mid = perf_counter_ns()
            vals = self.full.prepare(q).read(selected)
            ids = selected[np.lexsort((selected, -vals))[:8]]
            distinct = int(self.widths[selected].sum())
            pairs, scans = 32 * distinct, 1
        elif arm in RULES:
            selected = initial(self.word.full(q), 8)
            mid = perf_counter_ns()
            reply = buy(selected, self.partial.prepare(q), self.plans[arm], 1, self.form)
            ids = reply.ids
            bill = reply.cost
            pairs, distinct, n, scans = bill[1], bill[2], len(selected), bill[-1]
        else:
            raise ValueError("Unknown request")
        found = perf_counter_ns()
        key = tuple(map(int, ids))
        result = tuple(self.docs[j].encode("utf-8") for j in key)
        end = perf_counter_ns()
        stats = (
            (end - start) * 1e-9,
            (before - start) * 1e-9,
            (mid - before) * 1e-9,
            (found - mid) * 1e-9,
            (end - found) * 1e-9,
            sum(map(len, result)),
            pairs,
            distinct,
            n,
            scans,
        )
        return Reply(
            key, result, stats, bill if bill is not None else np.zeros(len(FIELDS), "i"), q
        )


def verify_cost(measures, keys, bills, docs):
    n = len(keys)
    if (
        keys.shape != (n, len(READERS), 8)
        or keys.dtype.kind not in "iu"
        or keys.min() < 0
        or keys.max() >= len(docs)
        or n < 1
        or np.any(np.diff(np.sort(keys.astype(int), axis=-1), axis=-1) == 0)
        or measures.shape != (2, n, len(READERS), len(DIMS))
        or not np.isfinite(measures).all()
        or np.any(measures < 0)
        or np.any(measures[..., 0] <= 0)
        or bills.shape != (n, len(READERS), len(FIELDS))
        or not np.all(bills >= 0)
    ):
        raise ValueError("Unexpected call structure")
    np.testing.assert_array_equal(measures[0, ..., 5:], measures[1, ..., 5:])
    np.testing.assert_allclose(measures[..., 1:5].sum(-1), measures[..., 0], rtol=1e-12, atol=1e-13)
    length = np.array([len(t.encode("utf-8")) for t in docs])
    np.testing.assert_array_equal(length[keys].sum(-1), measures[0, ..., 5])
    for arm in RULES:
        j = READERS.index(arm)
        np.testing.assert_array_equal(bills[:, j, 1:3], measures[0, :, j, 6:8])
    if not set(FIELDS).issubset(COUNTS):
        raise ValueError("Check bill layout")


def paired(books, measures, draws=20000):
    if measures.shape != (2, len(books), len(READERS), len(DIMS)) or draws < 1:
        raise ValueError("Check paired timers")
    idx, sizes = indices(books, np.ones(len(books), bool))
    focus = measures.mean(0)[idx]
    observed = []
    names = []
    for arm, stage in RATIOS:
        for reader in (arm, "live"):
            if (reader, stage) not in names:
                observed.append(focus[:, READERS.index(reader), DIMS.index(stage)])
                names.append((reader, stage))
    x = titles(np.stack(observed, axis=-1), sizes)
    if np.any(x <= 0) or not np.isfinite(x).all():
        raise ValueError("Invalid clock")

    def ratio(z):
        return np.stack(
            [z[..., names.index((a, k))] / z[..., names.index(("live", k))] for a, k in RATIOS],
            axis=-1,
        )

    base = ratio(x.mean(0))
    iterations = ratio(resamples(np.random.default_rng(8155), "title", sizes, draws) @ x)
    tail = 0.025 / len(RATIOS)
    conf = np.quantile(iterations, (0.025, 0.975, tail, 1 - tail), axis=0).T
    return [
        dict(
            reader="live",
            comparison=ref,
            stage=key,
            estimate=v,
            lo=low,
            hi=high,
            lower=lower,
            upper=upper,
            titles=len(sizes),
            requests=len(books),
            draws=draws,
            seed=8155,
        )
        for (ref, key), v, (low, high, lower, upper) in zip(RATIOS, base, conf, strict=True)
    ]
