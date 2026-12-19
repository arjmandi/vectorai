"""Run a batch of already purchased verifications and map results into unchanged source text."""

from collections import Counter

import numpy as np

from .address_kernel import kernel
from .focus_path import accounting, pack
from .paid_spans import WIDTHS


def layouts(work, logs, rule, batch):
    lengths = np.array([len(row[0]) for row in work])
    order = np.argsort(lengths, kind="stable")
    for start in range(0, len(order), batch):
        take = order[start : start + batch]
        yield take, pack([work[r] for r in take], [logs[r] for r in take], rule)


def verify(work, logs, rule, forward, batch, meter, stamp=None, records=False):
    if len(work) != len(logs):
        raise ValueError("An ordered call has missing input")
    raw = np.empty((len(work), 6), "f")
    seen = np.empty((len(work), 2), "i") if records else None
    if stamp:
        stamp("packing")
    for take, layout in layouts(work, logs, rule, batch):
        meter.update(accounting(layout))
        if stamp:
            stamp("focus")
        out = forward(layout, rule.bridge)
        raw[take] = kernel().decode(out, layout.regions, 30)
        if stamp:
            stamp("reader")
        if seen is not None:
            reg = layout.regions
            seen[take, 0] = reg[:, 4]
            seen[take, 1] = reg[:, 4] + reg[:, 2] - reg[:, 1]
    return raw, seen


def quotations(docs, ids, raw, j):
    if not np.array_equal(j, raw[:, 0]):
        raise ValueError("Returned answer points to a different source")
    first, last = raw[:, 1].astype(int), raw[:, 2].astype(int)
    offset = docs.ptr[ids]
    if np.any((first < 0) | (last <= first) | (offset + last > docs.ptr[ids + 1])):
        raise ValueError("Invalid answer interval")
    left = docs.spans[offset + first, 0]
    right = docs.spans[offset + last - 1, 1]
    return np.column_stack([left, right, raw[:, 3:6]])


def inputs(q, d, docs, logs, i, j, w, width_input):
    given = []
    pointers = []
    for r, s, y in zip(i, j, w, strict=True):
        a, b = q.ids(r), d.ids(docs[r, s])
        z = logs[r * docs.shape[1] + s]
        given.append(width_input(a, b, int(s), WIDTHS[y - 1], z))
        pointers.append(z)
    return given, pointers


class Dispatcher:
    def __init__(self, q, docs, ids, logs, width_input, forward, rule, batch=32, stamp=None):
        self.q, self.docs, self.ids, self.logs = q, docs, ids, logs
        self.width_input, self.forward = width_input, forward
        self.rule, self.batch, self.stamp = rule, batch, stamp
        self.meter = Counter()

    def __call__(self, i, j, w):
        if self.stamp:
            self.stamp("decision")
        work, logs = inputs(self.q, self.docs, self.ids, self.logs, i, j, w, self.width_input)
        raw, _ = verify(work, logs, self.rule, self.forward, self.batch, self.meter, self.stamp)
        result = quotations(self.docs, self.ids[i, j], raw, j)
        cost = np.array([len(x[0]) for x in work])
        if self.stamp:
            self.stamp("packing")
        return result, cost
