"""Time the eight services with a fresh query encoder invocation in every call."""

import sys
import time

import numpy as np

from src.data import CACHE
from src.edge_data import digest
from src.last_live import Coarse, Fine
from src.last_service import WARM
from src.native import extension
from src.neighbor_live import FIELDS, Partial
from src.neighbor_service import DIMS, READERS, Service, schedule, verify_cost
from src.vertex_data import D, N, text, titles
from src.vertex_study import verify

from .common import write
from .last_clock import startup
from .last_kernel import identity, read_record
from .neighbor_pilot import policy
from .neighbor_read import csv_rows
from .volume_data import full

HOME = CACHE / "neighbors" / "calls"


def file(split, b):
    return HOME / f"{split}-{b}.npz"


def check(split):
    if split not in ("val", "test"):
        raise ValueError("Check timing stage")
    for x in (
        "NEIGHBORS-CLOCK",
        "NEIGHBORS-LIVE",
        "NEIGHBORS-RESULTS",
        "NEIGHBORS-CHECK",
        "NEIGHBORS-PICK",
        "LAST-CALLS",
        "LAST-PICK",
        "TWINS-BANK",
    ):
        verify(x + ".sha256")
    if split == "test":
        verify("NEIGHBORS-PRACTICE.sha256")


def open_book(split, b, encoder, shared, plans, form, docs):
    t = time.perf_counter()
    first = Coarse(read_record(b, split, "word", shared))
    mid = time.perf_counter()
    raw = read_record(b, split, "rate12", shared)
    fine = Fine(raw, 8)
    end = time.perf_counter()
    small = Partial(read_record(b, split, "rate12", shared))
    closed = time.perf_counter()
    widths = np.diff(raw.index.ends).astype("i")
    meta = dict(
        book=b,
        coarse_s=mid - t,
        full_s=end - mid,
        partial_s=closed - end,
        coarse_bytes=first.size,
        full_bytes=fine.size,
        partial_bytes=small.size,
        coarse_wire=identity(b, split, "word")[0].stat().st_size,
        fine_wire=identity(b, split, "rate12")[0].stat().st_size,
        source_bytes=sum(len(d.encode("utf-8")) for d in docs),
    )
    return Service(encoder, docs, first, fine, small, widths, plans, form), meta


def run(split, b, encoder, shared, plans, form):
    data = full(b)
    service, setup = open_book(split, b, encoder, shared, plans, form, data["docs"])
    for arm in READERS:
        service.serve(WARM, arm)
    n = len(data["questions"]) if split == "test" else 4
    shape = (2, n, len(READERS))
    memo = np.zeros((*shape, len(DIMS)), float)
    address = np.full((*shape, 8), 65535, "<u2")
    bills = np.zeros((*shape, len(FIELDS)), "i")
    seen = np.zeros(n, bool)
    ask = np.empty((n, N, D), "f")
    for rpt, i, arm in schedule(b, n):
        response = service.serve(data["questions"][i], arm)
        if response.passages != tuple(service.docs[j].encode("utf-8") for j in response.ids):
            raise ArithmeticError("Wrong displayed paragraphs")
        if seen[i]:
            if not np.array_equal(ask[i], response.query):
                raise ArithmeticError("Encoder changed between arms")
        else:
            ask[i] = response.query
            seen[i] = True
        idx = (rpt, i, READERS.index(arm))
        memo[idx] = response.measurements
        address[idx] = response.ids
        bills[idx] = response.bill
    np.testing.assert_array_equal(address[0], address[1])
    np.testing.assert_array_equal(bills[0], bills[1])
    verify_cost(memo, address[0], bills[0], data["docs"])
    fn = file(split, b)
    np.savez_compressed(fn, times=memo, ids=address[0], bills=bills[0], queries=ask)
    return dict(
        **setup,
        requests=n,
        calls=int(np.prod(shape)),
        seconds=memo[..., 0].sum(),
        source=digest(text(b)),
        sha256=digest(fn),
    )


def main(split):
    check(split)
    HOME.mkdir(exist_ok=True, parents=True)
    extension("neighbor_live")
    encoder, shared, info = startup()
    opts, _ = policy(split)
    plans = {k: p for k, (_, p) in opts.items()}
    (row,) = csv_rows("pick")
    form = int(row["form"])
    start = time.perf_counter()
    rows = []
    for b in titles(split):
        row = run(split, b, encoder, shared, plans, form)
        rows.append(row)
        print(
            split,
            b,
            row["calls"],
            round(row["seconds"], 3),
            round(time.perf_counter() - start, 3),
            flush=True,
        )
    write(f"neighbor_{split}_calls", rows)
    write(f"neighbor_{split}_hardware", [dict(**info, form=form)])
    print("complete", split, sum(r["calls"] for r in rows), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
