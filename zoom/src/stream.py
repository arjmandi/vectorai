"""Equivalent scans and conservative passages on a shared finite lookup."""

from collections import defaultdict

import numpy as np

from .native import extension
from .water_live import Live

SCAN = {
    "paragraph": -1,
    "term": -2,
    "block04": -4,
    "block08": -8,
    "block16": -16,
}
BOUNDS = {
    "mean": 0,
    "post1": 1,
    "post4": 4,
    "mean_take8": 10,
    "mean_take32": 11,
    "stripe2": 20,
    "stripe2_take8": 21,
    "large2": 22,
    "large2_take8": 23,
    "stripe4": 40,
    "stripe4_take8": 41,
    "large4": 42,
    "large4_take8": 43,
}
RULES = {**SCAN, **BOUNDS}


def index(csr):
    """Use the native builder's checks for integer arrays. Reject noninteger counts here."""
    if (
        not csr.has_canonical_format
        or csr.shape[1] > 65536
        or csr.data.min() < 1
        or csr.data.max() > 65535
        or not np.all(np.floor(csr.data) == csr.data)
        or csr.nnz >= 2**31 - 1
    ):
        raise ValueError("Check count representation")
    return extension("stream").Service(
        np.ascontiguousarray(csr.indptr, np.int32),
        np.ascontiguousarray(csr.indices, np.int32),
        np.ascontiguousarray(csr.data, np.int32),
        csr.shape[1],
    )


class Service(Live):
    def __init__(self, shared, packet):
        super().__init__(shared, packet)
        self.fast = index(self.post.hist)
        if self.index.bytes() != self.fast.bytes():
            raise ValueError("Different count indices")

    def get(self, args, rule, k=8):
        return self.fast.answer(*args, k, RULES[rule], False)


def identical(x, y):
    if not (np.array_equal(x["ids"], y["ids"]) and x["values"].tobytes() == y["values"].tobytes()):
        raise ArithmeticError("Search changed a score or order")


def summarize(rows, methods):
    results = []
    data = defaultdict(list)
    for r in rows:
        for mode in (r["input"], "both"):
            data[(mode, r["method"])].append(r)
    for (mode, method), items in data.items():
        seconds = np.asarray([v["seconds"] for v in items])
        results.append(
            dict(
                input=mode,
                method=method,
                kind="scan" if method in SCAN else "adaptive",
                n=len(items),
                seconds=seconds.sum(),
                median=np.median(seconds),
                p95=np.quantile(seconds, 0.95),
                mean=seconds.mean(),
                opened=sum(i["opened"] for i in items),
                groups=sum(i["groups"] for i in items),
                pairs=sum(i["pairs"] for i in items),
                set_cert=sum(i["set_cert"] for i in items),
                order_cert=sum(i["order_cert"] for i in items),
            )
        )
    for mode in ("context", "static", "both"):
        if {r["method"] for r in results if r["input"] == mode} != set(methods):
            raise ValueError("Missing or repeated method")
    return sorted(results, key=lambda a: (a["input"], a["kind"], a["seconds"], a["method"]))


def select(results):
    return [
        min(
            (v for v in results if v["input"] == "both" and v["kind"] == kind),
            key=lambda r: (r["seconds"], r["method"]),
        )
        for kind in ("scan", "adaptive")
    ]
