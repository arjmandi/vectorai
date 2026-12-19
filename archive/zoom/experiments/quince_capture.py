"""Reconstruct fixed schedules from the archive and audit with the earlier buyer."""

import sys

import numpy as np

from src import mango, yardstick
from src.guten import check
from src.mango_replay import paid
from src.quince import (
    HOME,
    NAMES,
    PREMIUMS,
    PROFILES,
    closing,
    independent,
    inventory,
    path,
    sources,
    winners,
)
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .ash_read import open_collection
from .common import write


def run(stage, action):
    check(stage in mango.SPLITS and action in ("export", "verify"))
    check_seals(
        "QUINCE-PLAN",
        "QUINCE-CORE",
        "QUINCE-CAPTURE-CODE",
        "YARDSTICK-SERVICE-CODE",
        "NEARBY-FIT",
        "NEARBY-FIT-CODE",
        "GATHER-FIT",
        "GATHER-FIT-CODE",
        "RESCUE-FIT",
        "RESCUE-FIT-CODE",
        "MANGO-CORE",
        "MANGO-GRADE-CODE",
        "YEW-" + stage.upper(),
    )
    if action == "verify":
        check_seals("QUINCE-" + stage.upper() + "-ORDERS")
    HOME.mkdir(exist_ok=True, parents=True)
    state, _ = open_collection(stage)
    d = mango.reopen(stage)
    y = state.prior
    check(
        np.array_equal(state.ids, d["ids"])
        and np.array_equal(y["prior"], d["prior"])
        and np.array_equal(y["head"], d["locator"])
    )
    data = inventory(y, sources(state))
    f = path(stage)
    check(f.exists() or action == "export")
    h = save(f, data)
    raw = paid(stage, d)[0][0]
    out = []
    for i, (name, u, v) in enumerate(PROFILES):
        j = NAMES.index(name)
        src = data["source"][j]
        w = data["premium"][PREMIUMS.index((u, v))]
        order = data["order"][i]
        value = closing(y["prior"], raw, w)
        win = winners(order, value)
        independent(order, value, win)
        rank, code = yardstick.replay(y, src, u, v, raw)
        check(
            np.array_equal(rank, order)
            and np.array_equal(code[:, :, 1:], 1 + 2 * win.transpose(1, 0, 2))
        )
        out.append(
            dict(
                stage=stage,
                name=name,
                u=u,
                v=v,
                n=len(rank),
                late=int((rank[:, 0] >= 3).sum()),
                low=int(
                    (
                        np.argsort(data["opening"], axis=1)[np.arange(len(rank)), rank[:, 0]] >= 3
                    ).sum()
                ),
                winners=win.size,
                bytes=f.stat().st_size,
                sha=h,
            )
        )
    label = "quince_" + stage + "_orders"
    if action == "export":
        write(label, out)
    check(table(label) == [{k: str(v) for k, v in row.items()} for row in out])
    print(stage, action, len(out), sum(r["winners"] for r in out), h, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
