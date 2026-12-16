"""Independent arithmetic for the two apparent floating-point ties."""

import csv

from src.chord import field
from src.crown_bounds import leading
from src.data import RESULTS
from src.vertex_study import verify

from .common import write


def main():
    for key in ("RESULTS", "PRECISION", "ARITHMETIC"):
        verify(f"CROWN-{key}.sha256")
    with (RESULTS / "crown_dense.csv").open(newline="") as f:
        missed = [r for r in csv.DictReader(f) if int(r["different"])]
    if [(r["field"], r["forecast"], int(r["n"])) for r in missed] != [
        ("peaks", "equal", 64),
        ("peaks", "equal", 256),
    ]:
        raise ArithmeticError("Unrecognized disagreements")
    rows = []
    for r in missed:
        z = field(r["field"], int(r["n"]))
        a, b = z.astype(int).T.tolist()
        if not (z == z.astype(int)).all():
            raise ArithmeticError("Logarithms must be integral")
        for digits in (72, 128):
            v = leading(a, b, 10**digits)
            best = v["i"], v["stop"]
            rows.append(
                dict(
                    digits=digits,
                    **v,
                    tree=int(best == (int(r["ans_i"]), int(r["ans_stop"]))),
                    triangle=int(best == (int(r["ref_i"]), int(r["ref_stop"]))),
                )
            )
            print(
                r["n"],
                digits,
                best,
                v["unique"],
                v["gap_lo"],
                v["initial_minus_final_low"],
                flush=True,
            )
    write("crown_precision", rows)


if __name__ == "__main__":
    main()
