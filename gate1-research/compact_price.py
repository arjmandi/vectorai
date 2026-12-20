"""What individual cap is necessary and sufficient to carry the whole chosen measurement path?"""

import json
import resource
from time import perf_counter as clock

import torch
from angular_wire import inspect
from compact_wire import SIZE
from dyadic_price import price
from front_read import SHEET
from refresh_wire import stream
from sign_interval import PRECISION
from sign_packet import raw
from sign_price import strip
from sign_refresh import PROGRAMS
from string_screen import small, source
from surface_fit import ROOT

from common import save_json


def charge(high, p, public, g):
    f, body = inspect(high)
    k, count = f[9:11]
    base = raw(f, body[:k])
    # Full precision represents any nonempty interval in this stream.
    bits = count * PRECISION
    start = clock()
    out, _, info, interval = stream(base, p, public, g, count, bits, measured=body[k:])
    if out != body[k:] or interval.order != bits:
        raise ValueError("Incomplete price path")
    length, _ = price(interval)
    digits, _ = price(interval, 1)
    if length != (digits + 7) // 8:
        raise ValueError("Grids are not nested")
    return dict(
        method=g,
        signs=count,
        regions=k,
        exact_bits=digits,
        surprise=bits - info["spare"],
        interval_bytes=length,
        cap=SIZE + k + length,
        original=32 + k + length,
        seconds=clock() - start,
    )


def main():
    start = clock()
    torch.set_num_threads(1)
    _, p, public, *_ = small()
    items = [x for x in json.loads(SHEET.read_text())["rows"] if x["cap"] == 512]
    rows = []
    for j, item in enumerate(items, 1):
        high = strip(source(item), 0)
        for g in PROGRAMS:
            rows.append(dict(i=item["i"], version=item["version"], **charge(high, p, public, g)))
        print(j, len(items), round(clock() - start, 1), flush=True)
    save_json(
        ROOT / "compact-price.json",
        dict(
            rows=rows,
            elapsed_s=clock() - start,
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


if __name__ == "__main__":
    main()
