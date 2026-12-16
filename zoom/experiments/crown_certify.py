"""Test smaller precisions and determine whether reflection can break a tie."""

import csv

from src.chord import field
from src.crown_certify import certify
from src.data import RESULTS
from src.vertex_study import verify

from .common import write


def main():
    for key in ("RESULTS", "RESOLVED", "CORRECTION"):
        verify(f"CROWN-{key}.sha256")
    with (RESULTS / "crown_dense.csv").open(newline="") as f:
        missed = [r for r in csv.DictReader(f) if int(r["different"])]
    rows = []
    for case in missed:
        if case["field"] != "peaks" or case["forecast"] != "equal":
            raise ValueError("Unplanned case")
        n = int(case["n"])
        a, b = field("peaks", n).astype(int).T.tolist()
        source = int(case["ans_i"]), int(case["ans_stop"]) - 1
        for digits in (8, 12, 16, 20, 24, 32, 48, 72, 128):
            row = certify(a, b, source, digits)
            rows.append(row)
        print(n, rows[-1]["proven"], rows[-1]["mirror_tie"], rows[-1]["i"], rows[-1]["stop"])
    write("crown_certified", rows)


if __name__ == "__main__":
    main()
