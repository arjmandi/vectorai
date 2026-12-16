"""Verify the finite cost certificate using only Python's standard library."""

import gzip
import json
import sys
from pathlib import Path

from .channel import verify_file

DEFAULT = Path(__file__).resolve().parents[1] / "output/channel-optimum.json.gz"


def main(file=DEFAULT):
    with gzip.open(file, "rt") as f:
        data = json.load(f)
    rows, bounds = verify_file(data)
    if not all(low == high for low, high in bounds.values()):
        raise ArithmeticError("The exact verifier requires a tight bound for every comparison")
    for row in rows:
        print(row["view"], row["rule"], row["groups"], format(row["low"], ".12g"))
    print("verified", len(rows), "equal primal and dual prices on", data["denom"][0], "requests")


if __name__ == "__main__":
    main(*sys.argv[1:])
