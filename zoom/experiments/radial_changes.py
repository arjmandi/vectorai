"""By-width paired changes, including every validation and fixed comparator."""

import sys

from src.data import RESULTS
from src.guten import WIDTHS, check
from src.guten_price import interval, price_draws
from src.velocity_store import check_seals

from .common import write
from .radial_report import SEED, source, text
from .reader_replay import records


def compare(names, who, hits, draws):
    check(hits.shape[0] == draws.shape[1] and hits.shape[2:] == (len(names), 3))
    a = hits[:, :, names.index(who)]
    rows = []
    for j, k in enumerate(names):
        b = hits[:, :, j]
        delta = (a.astype(int) - b).sum(1)
        change = draws @ delta
        for w in (*WIDTHS, 0):
            ix = WIDTHS.index(w) if w else slice(None)
            x = a[:, :, ix]
            y = b[:, :, ix]
            bill = change[:, ix] if w else change.sum(1)
            z, lower, upper = interval(bill * (100 / x.size))
            gained = int((x & ~y).sum())
            lost = int((y & ~x).sum())
            check(gained - lost == int(bill[0]))
            rows.append(
                dict(
                    method=text(who),
                    control=text(k),
                    width=w or "all",
                    views=x.size,
                    hits=int(x.sum()),
                    other=int(y.sum()),
                    gained=gained,
                    lost=lost,
                    points=z,
                    low=lower,
                    high=upper,
                )
            )
    return rows


def main(verify):
    check_seals("RADIAL-REPORT", "RADIAL-CHANGES-CODE")
    names, _, _, who, hits, *_ = source()
    table = compare(names, who, hits, price_draws(SEED, 10000, 60))
    tag = "radial_changes"
    if not verify:
        check(not (RESULTS / (tag + ".csv")).exists())
        write(tag, table)
    else:
        check_seals("RADIAL-CHANGES")
    for a, b in zip(records(tag), table, strict=True):
        check(set(a) == set(b))
        for k, v in b.items():
            if k in ("points", "low", "high"):
                check(abs(float(a[k]) - v) < 1e-10)
            else:
                check(a[k] == str(v))
    print("verified", tag, len(table))


if __name__ == "__main__":
    check(sys.argv[1:] in (["export"], ["verify"]))
    main(sys.argv[1] == "verify")
