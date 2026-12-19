"""Inspect the stored passage menu using no reference answers or neural forecasts."""

import sys
import time

from src.acorn import LIMITS, analyze
from src.data import squad
from src.rowan import check
from src.rowan_data import Stream
from src.velocity_store import check_seals

from .common import tokens, write


def run(stage):
    check_seals("ACORN-PLAN", "ACORN-CORE", "ACORN-READ-CODE", "WALNUT-CORE")
    check(stage in ("pilot", "all"))
    s = Stream.load("check", "doc")
    p = squad("check")
    check(len(p.docs) + 1 == len(s.ptr) and len(set(p.title)) == 48)
    count = 8 if stage == "pilot" else len(p.docs)
    groups = {v: j for j, v in enumerate(dict.fromkeys(p.title))}
    n = 0
    rows = []
    start = time.monotonic()
    for i in range(count):
        off = s.slots[s.ptr[i] : s.ptr[i + 1]]
        check(len(off) == len(s.tokens(i)))
        obs = analyze(p.docs[i], off, tokens, i < 64)
        check(len(obs) == len(LIMITS))
        for row in obs:
            rows.append(dict(passage=i, article=groups[p.title[i]], **row))
        n += obs[-1]["raw"]
        if i % 100 == 0 or i + 1 == count:
            print(i + 1, count, n, round(time.monotonic() - start, 3), flush=True)
    write("acorn_" + stage, rows)


if __name__ == "__main__":
    run(sys.argv[1])
