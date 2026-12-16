"""Verify the supporting planes of two post hoc mixture limits using exact CSV decimals."""

import csv
import hashlib
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
A = "plain_48_7_need_score_320_3_100"
B = "average_48_7_need_score_256_15_100"
GROUPS = ("f1", "hit", "late", "hard")


def inputs():
    manifest = (ROOT / "RECHECK-RESULTS.sha256").read_text().splitlines()
    for r in manifest:
        hexd, name = r.split()
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != hexd:
            raise ValueError("Check published evidence")
    out = []
    for stem, n in [("scores", 2556), ("baseline", 1)]:
        with (ROOT / f"results/recheck_{stem}.csv").open() as f:
            rows = list(csv.DictReader(f))
        if len(rows) != n or any(int(r["n"]) != 3072 for r in rows):
            raise ValueError("Unexpected menu or panel")
        out.append(rows)
    return out[0], out[1][0]


def planes(rows, ref, a=A, b=B):
    loss = {r["name"]: tuple(F(ref[k]) - F(r[k]) for k in GROUPS) for r in rows}
    price = {r["name"]: F(r["units"]) for r in rows}
    if (
        len(rows) != len(loss)
        or a not in loss
        or b not in loss
        or min(price.values()) <= 0
        or max(price.values()) >= F(ref["units"])
    ):
        raise ValueError("Missing or repeated choice")
    x, _, _, y = loss[a]
    z, _, _, t = loss[b]
    # Coincidence of two constraints on the proposed pair.
    denom = x - y - z + t
    if not denom or x * t == y * z:
        raise ValueError("Singular supports")
    p = (t - z) / denom
    weight = (t - y) / denom
    d = tuple(p * d1 + (1 - p) * d2 for d1, d2 in zip(loss[a], loss[b], strict=True))
    gap = max(d)
    if not (0 < p < 1 and 0 < weight < 1 and d[0] == d[3] == gap and gap > F(1, 100)):
        raise ArithmeticError("Infeasible proposed mixture")
    # Average loss cannot be above the maximum loss for any point in the simplex.
    if min(weight * w[0] + (1 - weight) * w[3] for w in loss.values()) != gap:
        raise ArithmeticError("Lower-loss alternative")
    full = F(ref["units"])
    first, second = full - price[a], full - price[b]
    u = (first * t - second * y) / (x * t - y * z)
    v = (x * second - z * first) / (x * t - y * z)
    if min(u, v) < 0 or min(price[k] + u * w[0] + v * w[3] for k, w in loss.items()) != full:
        raise ArithmeticError("A cheaper combination may be feasible")
    target = F(1, 100)
    scale = target / gap
    cost = scale * (p * price[a] + (1 - p) * price[b]) + (1 - scale) * full
    if cost != full - (u + v) * target or any(scale * r > target for r in d):
        raise ArithmeticError("Price certificate did not close")
    return dict(
        count=len(rows),
        first=a,
        second=b,
        first_share=p,
        worst=gap,
        weight=weight,
        f1_price=u,
        hard_price=v,
        allowance=target,
        cheap_share_a=scale * p,
        cheap_share_b=scale * (1 - p),
        full_share=1 - scale,
        units=cost,
    )


def main():
    report = planes(*inputs())
    with (ROOT / "results/recheck_bound.csv").open("w") as out:
        w = csv.writer(out)
        w.writerow(["quantity", "exact", "approximate"])
        for k, r in report.items():
            w.writerow([k, str(r), float(r) if isinstance(r, F) else ""])
    print({k: float(v) if isinstance(v, F) else v for k, v in report.items()})


if __name__ == "__main__":
    main()
