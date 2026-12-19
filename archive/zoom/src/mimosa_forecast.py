"""Exact interval forecasts, hash receipts and independent raw-address evaluation."""

from dataclasses import dataclass

import numpy as np

from .guten import check
from .mimosa import KEEP
from .mimosa_features import WIDTH, count_intervals
from .mimosa_fit import BASE, EPOCHS, HEADS, forward
from .mimosa_spans import joint
from .mimosa_teach import PARTS
from .tamarind import fingerprint

TOP = (1, 16, 128, 1024)


@dataclass(frozen=True)
class Setting:
    kind: str
    mode: str
    epoch: int
    adjustment: bool

    @property
    def name(self):
        return f"{self.kind}_{self.mode}_e{self.epoch}_l{int(self.adjustment)}"

    @property
    def meeting(self):
        return self.kind + "_" + self.mode

    @property
    def formula(self):
        return "endpoints" if self.mode == "independent" else self.mode


ALL = tuple(
    Setting(kind, mode, epoch, adj)
    for kind in PARTS
    for mode in HEADS
    for epoch in EPOCHS
    for adj in ((False, True) if mode == "independent" else (True,))
)
BY_NAME = {s.name: s for s in ALL}
MAIN = "aligned_transport"


def predict(record, weights, option):
    x, b, d, _ = forward(record, weights)
    if option.mode == "independent":
        check(np.array_equal(d, BASE))
        if not option.adjustment:
            d = np.zeros_like(d)
    return x, b, d


def check_posterior(y, s, mass, top):
    n = len(y.z) // KEEP
    count = count_intervals(y.ptr).reshape(n, KEEP).sum(1)
    check(top.shape == (n, TOP[-1], 5) and np.array_equal(count, s[:, 0]))
    check(np.isfinite(s).all() and np.isfinite(mass).all() and np.isfinite(top).all())
    miss = s[:, 2]
    error = abs(mass.reshape(n, KEEP).sum(1) + miss - 1)
    check((mass >= 0).all() and (miss >= 0).all() and error.max() < 2e-9)
    j, a, b = top[:, :, :3].astype(int).transpose(2, 0, 1)
    ok = j >= 0
    check(np.array_equal(ok, np.arange(TOP[-1]) < count[:, None]))
    check((top[~ok] == -1).all() and (j[ok] // KEEP == np.where(ok)[0]).all())
    check((np.diff(top[:, :, 3], axis=1)[ok[:, 1:]] <= 0).all())
    check((a[ok] >= y.ptr[j[ok]]).all() and (b[ok] <= y.ptr[j[ok] + 1]).all())
    check((a[ok] < b[ok]).all() and ((b - a)[ok] <= WIDTH).all())
    prob = np.maximum(0, top[:, :, 4])
    check(np.allclose(prob[ok], np.exp((top[:, :, 3] - s[:, 1, None])[ok]), atol=1e-10, rtol=1e-9))
    kept = prob.cumsum(1)[:, np.array(TOP) - 1]
    check(np.allclose(kept[:, -1], s[:, 5], atol=1e-10) and (kept[:, -1] + miss <= 1 + 2e-9).all())
    return float(error.max()), kept


def receipt(y, option, logits, feature_hash, truth=None):
    """The numerical receipt excludes training loss and target counts."""
    x, b, d = logits
    summary, mass, top = joint(x, y.ptr, b, d, KEEP, option.formula, truth, TOP[-1])[:3]
    error, kept = check_posterior(y, summary, mass, top)
    row = dict(
        book=y.id,
        option=option.name,
        questions=len(summary),
        words=len(y.x),
        intervals=int(summary[:, 0].sum()),
        largest=int(summary[:, 0].max()),
        empty_probability=float(summary[:, 2].sum()),
        mass_error=error,
        **{"retained" + str(k): float(col.sum()) for k, col in zip(TOP, kept.T, strict=True)},
        features=feature_hash,
        logits=fingerprint(x, b, d),
        probabilities=fingerprint(summary[:, [0, 1, 2, 5]], mass, top),
    )
    return row, (summary, mass, top)


def feature_digest(y):
    return fingerprint(y.ptr, y.anchor, y.x, y.z)


def marks(y, spans):
    """Original interval addresses only. The empty event covers every absent case."""
    n = len(spans)
    check(n * KEEP == len(y.z))
    lengths = np.diff(y.ptr)
    table = []
    absent = outside = wide = multi = 0
    for i, group in enumerate(spans):
        local = []
        available = False
        for a, b, _ in group:
            check(a < b)
            for j in range(KEEP * i, KEEP * (i + 1)):
                start = y.anchor[j]
                if start <= a < b <= start + lengths[j]:
                    available = True
                    if b - a <= WIDTH:
                        local.append((j, y.ptr[j] + a - start, y.ptr[j] + b - start))
        if not group:
            absent += 1
        elif not available:
            outside += 1
        elif not local:
            wide += 1
        multi += int(len(local) > 1)
        table.extend(local)
    a = np.asarray(table, dtype="i").reshape(-1, 3)
    present = len(np.unique(a[:, 0] // KEEP))
    check(absent + outside + wide + present == n)
    return a, dict(missing=absent, outside=outside, long=wide, multiple=multi, present=present)


def measure(truth, stats, result):
    summary, mass, top = result
    n = len(summary)
    check((summary[:, 3] >= -1e-9).all() and int(summary[:, 4].sum()) == len(truth))
    addr = top[:, :, :3].astype("i")
    hit = np.zeros(addr.shape[:2], bool)
    by_document = np.zeros(len(mass), bool)
    for row in truth:
        j = row[0]
        hit[j // KEEP] |= (addr[j // KEEP] == row).all(1)
        by_document[j] = True
    ordered = mass.reshape(n, KEEP)
    docs = ordered.argmax(1)
    correct = by_document.reshape(n, KEEP)[np.arange(n), docs]
    empty = top[:, 0, 3] <= 0
    classified = ordered.max(1) <= summary[:, 2]
    where = hit.any(1)
    rank = hit.argmax(1) + 1
    return dict(
        questions=n,
        **stats,
        logloss=float(summary[:, 3].sum()),
        empty=int(empty.sum()),
        right_empty=int((empty & (summary[:, 4] == 0)).sum()),
        interval=int((~empty & hit[:, 0]).sum()),
        doc=int((correct & ~classified).sum()),
        forced_doc=int(correct.sum()),
        first_doc=int(by_document[addr[:, 0, 0]].sum()),
        **{"hit" + str(k): int((where & (rank <= k)).sum()) for k in TOP},
    )
