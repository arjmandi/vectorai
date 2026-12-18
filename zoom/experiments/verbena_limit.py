"""Price the information needed even by a verifier that guesses the best order."""

import sys

import numpy as np

from src.guten import check
from src.poppy_store import PER
from src.tulip import digest, save
from src.velocity_store import check_seals
from src.verbena_limit import NAMES, UNITS, prices
from src.verbena_order import NAMES as ORDERS
from src.verbena_order import TARGETS

from .common import write
from .rooted_data import tab
from .verbena_read import bundles, path


def run(split, mode):
    check(mode in ("export", "verify"))
    check_seals(
        "VERBENA-LIMIT-PLAN",
        "VERBENA-LIMIT-CODE",
        "VERBENA-LIMIT-READ",
        "VERBENA-" + split.upper() + "-READ",
    )
    out = []
    for (_, r, items), info in zip(bundles(split), tab("verbena_" + split + "_files"), strict=True):
        k = r["book"]
        f = path(k)
        check(k == info["book"] and r["sha"] == info["features"] and digest(f) == info["sha"])
        with np.load(f) as raw:
            selected = raw["pick"][:, :, 0, :]
            paid = raw["cost"][:, :, :, :2]
        check(selected.shape == (PER, len(TARGETS), 3))
        v = np.empty((PER, len(TARGETS), len(NAMES), len(UNITS)), "i")
        for i, (menus, answers, _) in enumerate(items):
            for j, m in enumerate(menus):
                v[i, j] = prices(m, answers, selected[i, j])
        check((paid >= v[:, :, -1:, :]).all())
        receipt = path(k, "limits")
        if mode == "verify":
            check(receipt.exists())
        key = save(receipt, dict(lower=v, home=selected))
        for j, t in enumerate(TARGETS):
            for q, name in enumerate(NAMES):
                u = v[:, j, q, :]
                perf = paid[:, j, :, :].min(1)
                mass = paid[:, j, ORDERS.index("mass"), :]
                full = paid[:, j, ORDERS.index("full"), :]
                out.append(
                    dict(
                        split=split,
                        book=k,
                        target=t,
                        step=name,
                        questions=PER,
                        **dict(zip(UNITS, u.sum(0), strict=True)),
                        min_observed=int(perf[:, 0].sum()),
                        tight=int((u[:, 0] == perf[:, 0]).sum()),
                        over_mass=int((2 * u[:, 0] > mass[:, 0]).sum()),
                        over_full=int((2 * u[:, 0] > full[:, 0]).sum()),
                        sha=key,
                    )
                )
        print(
            k,
            list(map(int, v[:, 0, :, 0].sum(0))),
            list(map(int, v[:, 1, :, 0].sum(0))),
            flush=True,
        )
    name = "verbena_" + split + "_limits"
    if mode == "export":
        write(name, out)
    check(tab(name) == [{k: str(v) for k, v in row.items()} for row in out])
    print("verified", split, mode, len(out))


if __name__ == "__main__":
    run(*sys.argv[1:])
