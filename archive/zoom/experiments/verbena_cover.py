"""Verify branch bounds on both book splits, using only the actual realized votes."""

import sys

import numpy as np

from src.guten import check
from src.poppy_store import PER
from src.tulip import digest, save
from src.velocity_store import check_seals
from src.verbena_cover import FIELDS, VISITS, solve
from src.verbena_order import TARGETS

from .common import write
from .rooted_data import tab
from .verbena_read import bundles, path


def run(split, mode):
    check(mode in ("export", "verify"))
    base = "VERBENA-" + split.upper()
    check_seals(
        "VERBENA-LIMIT-PLAN",
        "VERBENA-LIMIT-CODE",
        "VERBENA-COVER-PLAN",
        "VERBENA-COVER-CODE",
        "VERBENA-COVER-READ",
        base + "-READ",
        base + "-LIMIT",
    )
    out = []
    rows = {t["book"]: t["sha"] for t in tab("verbena_" + split + "_limits")}
    for (_, r, items), info in zip(bundles(split), tab("verbena_" + split + "_files"), strict=True):
        k = r["book"]
        f = path(k)
        low = path(k, "limits")
        check(
            k == info["book"]
            and r["sha"] == info["features"]
            and digest(f) == info["sha"]
            and digest(low) == rows[k]
        )
        with np.load(f) as raw:
            selected = raw["pick"][:, :, 0, :]
            paid = raw["cost"][:, :, :, :2]
        with np.load(low) as prior:
            check(np.array_equal(selected, prior["home"]))
            lower = prior["lower"][:, :, -1, :]
        v = np.empty((PER, len(TARGETS), len(FIELDS)), "i8")
        for i, (menus, answers, _) in enumerate(items):
            for j, m in enumerate(menus):
                v[i, j] = solve(m, answers, selected[i, j])
        certified = np.maximum(lower, np.maximum(v[:, :, :2], v[:, :, 2:4]))
        check((paid >= certified[:, :, None, :]).all())
        receipt = path(k, "cover")
        if mode == "verify":
            check(receipt.exists())
        key = save(receipt, dict(price=certified, search=v))
        for j, t in enumerate(TARGETS):
            u = certified[:, j]
            perf = paid[:, j, :, :].min(1)
            out.append(
                dict(
                    split=split,
                    book=k,
                    target=t,
                    questions=PER,
                    budget=VISITS,
                    **dict(zip(FIELDS, v[:, j].sum(0), strict=True)),
                    final_calls=u[:, 0].sum(),
                    final_inputs=u[:, 1].sum(),
                    improved=int((u[:, 0] > lower[:, j, 0]).sum()),
                    tight=int((u[:, 0] == perf[:, 0]).sum()),
                    sha=key,
                )
            )
        print(
            k,
            list(map(int, lower[:, :, 0].sum(0))),
            list(map(int, certified[:, :, 0].sum(0))),
            v[:, :, 4].sum(),
            flush=True,
        )
    name = "verbena_" + split + "_cover"
    if mode == "export":
        write(name, out)
    check(tab(name) == [{k: str(v) for k, v in row.items()} for row in out])
    print("verified", split, mode, len(out))


if __name__ == "__main__":
    run(*sys.argv[1:])
