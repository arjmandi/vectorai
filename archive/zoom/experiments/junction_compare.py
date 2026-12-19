"""Secondary pairs motivated by the original equilibrium-versus-exchange result."""

import sys

import numpy as np

from src.beacon import require
from src.beacon_stats import draws
from src.feather_grade import COLUMNS, SEED, checked
from src.velocity_store import check_seals
from src.verdict_policy import COLLECTIONS

from .common import write
from .reader_replay import compare, load, records

PAIRS = (
    ("exchange", "path"),
    ("exchange", "exchange_coupled"),
    ("exchange", "main"),
    ("exchange", "coupled"),
)


def contrasts():
    data = load("junction")
    for section, parts in COLLECTIONS.items():
        tab = {
            k: [checked([r for r in v if r["panel"] == p]) for p in parts] for k, v in data.items()
        }
        w = draws(list(map(len, tab["exchange"])), seed=SEED)
        for a, b in PAIRS:
            x, y = np.concatenate(tab[a]), np.concatenate(tab[b])
            require(np.array_equal(x[:, [0, 3]], y[:, [0, 3]]), "Position changed")
            n = w @ x[:, 0]
            difference = w @ (x[:, 1:5] - y[:, 1:5]) / n[:, None]
            entry = dict(panel=section, n=int(n[0]), first=a, second=b)
            for k, t in zip(COLUMNS, difference.T, strict=True):
                lo, hi = np.quantile(t[1:], [0.025, 0.975])
                entry.update({k: t[0], k + "_lo": lo, k + "_hi": hi})
            yield entry


def main():
    check_seals("JUNCTION-GRADES", "JUNCTION-COMPARE-CODE")
    rows = list(contrasts())
    original = {r["panel"]: r for r in records("junction_differences") if r["method"] == "exchange"}
    for r in rows:
        if r["second"] == "coupled":
            old = original[r["panel"]]
            for k in COLUMNS:
                for a, b in (("", ""), ("_lo", "_hi"), ("_hi", "_lo")):
                    require(abs(r[k + a] + float(old[k + b])) < 1e-12, "Incorrect reversal")
    if len(sys.argv) == 1:
        write("junction_contrasts", rows)
    else:
        require(sys.argv[1:] == ["verify"], "Usage: [verify]")
    print("verified", compare(records("junction_contrasts"), rows), "paired comparisons")


if __name__ == "__main__":
    main()
