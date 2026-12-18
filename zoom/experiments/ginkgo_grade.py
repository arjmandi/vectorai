"""Independent headroom calculations on all pages. Replay works with public title counts."""

import sys

import numpy as np

from src.data import RESULTS
from src.ginkgo_stats import compare, describe, pack
from src.guten import check
from src.sumac_data import table
from src.tarragon_stats import PANELS
from src.tulip import save
from src.velocity_store import check_seals

from .common import write


def run(part, action):
    check(part in ("val", "eval") and action in ("export", "verify", "replay"))
    prefix = "GINKGO-" + part.upper()
    check_seals(
        "GINKGO-PLAN",
        "GINKGO-BOUNDS",
        "GINKGO-STATS",
        "GINKGO-GRADE-CODE",
        "GINKGO-LEDGER-CODE",
        "GINKGO-CAPS-CODE",
        prefix + "-LEDGER",
        prefix + "-CAPS",
        "ALMOND-" + part.upper() + "-JOINT",
        "BASIL-" + part.upper() + "-GRADED",
    )
    if action != "export":
        check_seals(prefix + "-GRADED")
    label = "ginkgo_" + part + "_"
    path = RESULTS / (label + "titles.npz")
    check(path.exists() or action == "export")
    if action != "replay":
        from .ginkgo_caps import restore
        from .ginkgo_ledger import read

        d = read(part)
        data = pack(part, d, restore(part))
        del d
        print("frozen", part, save(path, data), flush=True)
        del data
    tables = {t: [] for t in ("summary", "contrasts", "effects", "paired")}
    with np.load(path) as f:
        meta = {k: f[k] for k in ("names", "direct", "matched")}
        for k in PANELS[part]:
            data = {**meta, k: f[k]}
            scores, contrasts, effects = describe(data, k)
            tables["summary"].extend(scores)
            tables["contrasts"].extend(contrasts)
            tables["effects"].extend(effects)
            tables["paired"].extend(compare(data, k))
            print("paired", part, k, len(tables["paired"]), flush=True)
    for name, rows in tables.items():
        key = label + name
        if action == "export":
            write(key, rows)
        check(table(key) == [{k: str(v) for k, v in row.items()} for row in rows])
        print("verified", action, part, key, len(rows), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
