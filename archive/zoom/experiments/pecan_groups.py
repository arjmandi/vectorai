"""Unlabelled article multiplicities, for statistical work after deployment only."""

import sys

import numpy as np

from src.cashew import HOME, load
from src.data import RESULTS
from src.guten import check
from src.mango_stats import DRAWS, SEED
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals
from src.yew_record import fingerprint

from .ash_read import population
from .common import write


def run(act):
    check(act in ("export", "verify"))
    check_seals("CASHEW-CHECK-PLAN", "PECAN-PLAN", "PECAN-CHECK-CHECK", "PECAN-GROUP-CODE")
    _, asks = load("check")
    data, index = population("check")
    check([data.queries[j] for j in index] == asks)
    _, cluster = np.unique(data.cluster[index], return_inverse=True)
    check(len(index) == 2048 and cluster.min() == 0 and cluster.max() == 47)
    w = np.random.default_rng(SEED).multinomial(48, np.full(48, 1 / 48), DRAWS + 1)
    w[0] = 1
    n = w @ np.bincount(cluster)
    with np.load(RESULTS / "pecan_check_coverage.npz") as z:
        check(np.array_equal(w, z["weights"]) and np.array_equal(n, z["n"]))
    name = "pecan_groups"
    f = HOME / "groups.npz"
    check(f.exists() or act == "export")
    sha = save(f, dict(cluster=cluster))
    record = dict(
        groups=48,
        questions=len(asks),
        draws=DRAWS,
        seed=SEED,
        question_hash=fingerprint(asks),
        sha=sha,
    )
    if act == "export":
        write(name, [record])
    check(table(name) == [{k: str(v) for k, v in record.items()}])
    print(act, record, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
