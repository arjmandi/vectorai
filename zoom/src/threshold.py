"""Minimum residual budget for reading nonnegative, impact-sorted posting lists."""

from dataclasses import dataclass
from heapq import heappop, heappush

import numpy as np


def blocks(column):
    """Least concave majorant of the drop in maximal unread weight. Costs are counts."""
    if len(column) == 0:
        return []
    stack = []
    x = int(column[0])
    for i in range(len(column)):
        y = int(column[i + 1]) if i + 1 < len(column) else 0
        if not (x >= y >= 0):
            raise ValueError("Expected positive decreasing scores")
        gain, work = x - y, 1
        while stack and stack[-1][0] * work <= gain * stack[-1][1]:
            a, b = stack.pop()
            gain += a
            work += b
        stack.append((gain, work))
        x = y
    return stack


def solution(columns, factors, price):
    """Exact at every price of one more posting. Simultaneous events stay together."""
    if len(columns) != len(factors) or min([0, *factors]) < 0 or price < 0:
        raise ValueError("Nonnegative weights and price required")
    taken = []
    remaining = 0
    for a, h in zip(columns, factors, strict=True):
        k = 0
        for gain, cost in blocks(a):
            if h * gain <= cost * price:
                break
            k += cost
        taken.append(k)
        remaining += h * (int(a[k]) if k < len(a) else 0)
    return taken, remaining


def certify(n, columns):
    """Reference integer path. A strict win requires no tie-break convention."""
    heap = []
    score = [0] * n
    remaining = 0
    if n < 2:
        raise ValueError("Need at least two competitors")
    for j, (row, value, h) in enumerate(columns):
        if len(row) != len(value) or len(set(row)) != len(row) or h < 0:
            raise ValueError("Check postings")
        if not len(value):
            continue
        chunk = blocks(value)
        gain, width = chunk[0]
        remaining += int(value[0]) * int(h)
        heappush(heap, (-h * gain / width, j, 0, 0, chunk))
    steps = []
    while heap:
        _, j, k, pos, chunk = heappop(heap)
        row, v, h = columns[j]
        gain, width = chunk[k]
        for a in range(pos, pos + width):
            score[row[a]] += int(h) * int(v[a])
        pos += width
        remaining -= int(h) * gain
        if k + 1 < len(chunk):
            drop, cost = chunk[k + 1]
            heappush(heap, (-h * drop / cost, j, k + 1, pos, chunk))
        pair = sorted(score, reverse=True)[:2]
        steps.append((j, pos, width, remaining, pair[0], pair[1]))
        if pair[0] - pair[1] > remaining:
            break
    return [i for i, x in enumerate(score) if x == max(score)], steps


@dataclass
class ImpactIndex:
    n: int
    ptr: np.ndarray
    doc: np.ndarray
    value: np.ndarray
    unit: float

    @classmethod
    def from_csr(cls, records, bits=16):
        if bits < 1 or bits > 24 or records.shape[0] < 2 or records.shape[1] < 1:
            raise ValueError("Invalid index shape or precision")
        x = records.tocsc(copy=True)
        x.sum_duplicates()
        if not (np.isfinite(x.data).all() and (x.data >= 0).all()):
            raise ValueError("Invalid coefficients")
        factor = max(float(x.data.max(initial=0)), 1e-14) / (2**bits - 1)
        x.data = np.rint(x.data / factor).astype("i")
        x.eliminate_zeros()
        keys = np.repeat(np.arange(records.shape[1]), np.diff(x.indptr))
        order = np.lexsort((x.indices, -x.data, keys))
        return cls(
            records.shape[0],
            x.indptr.astype("i"),
            x.indices[order].astype("i"),
            x.data[order],
            factor,
        )

    def inputs(self, q, precision=4096):
        if q.shape[1] + 1 != len(self.ptr) or precision < 1 or precision > 65536:
            raise ValueError("Invalid query or scale")
        x = q.tocsr(copy=True)
        x.sum_duplicates()
        x.eliminate_zeros()
        if not (np.isfinite(x.data).all() and (x.data > 0).all()):
            raise ValueError("Expected nonnegative token counts")
        raw = np.maximum(1, np.rint((1 + np.log(x.data)) * precision))
        if raw.max(initial=0) > 2**20 or np.diff(x.indptr).max(initial=0) > 2**18:
            raise ValueError("Query exceeds the integer accuracy envelope")
        return x.indptr.astype("i"), x.indices.astype("i"), raw.astype("i")

    def accumulate(self, batch):
        ptr, keys, factors = batch
        out = np.zeros((len(ptr) - 1, self.n), np.int64)
        for i in range(len(out)):
            for j in range(ptr[i], ptr[i + 1]):
                t = keys[j]
                a, b = self.ptr[t : t + 2]
                out[i, self.doc[a:b]] += int(factors[j]) * self.value[a:b].astype(np.int64)
        return out

    def columns(self, batch, i):
        ptr, keys, factors = batch
        result = []
        for j in range(ptr[i], ptr[i + 1]):
            a, b = self.ptr[keys[j] : keys[j] + 2]
            result.append((self.doc[a:b], self.value[a:b], int(factors[j])))
        return result

    def native(self):
        from .threshold_kernel import kernel

        return kernel().Index(self.n, self.ptr, self.doc, self.value)
