"""Any supervised screen calibration is restricted to the 887 earlier selection rows."""

import sys
import time

import numpy as np

from src.caraway import normalized
from src.caraway_labels import visible_gold
from src.chervil_labels import tags
from src.data import RESULTS
from src.fennel_labels import screen
from src.guten import check
from src.saffron import KERNELS, PENALTIES, TARGETS, moments, train
from src.tulip import save
from src.velocity_store import check_seals

from .common import write
from .saffron_inputs import records


def aggregate():
    t0 = time.perf_counter()
    displays = []
    active = []
    for j, ((e, m, keys, x), (s, pos, title, _, label)) in enumerate(
        zip(records("val"), tags("val"), strict=True)
    ):
        check((e.shard, e.j, normalized(e.title)) == (s, pos, title))
        stat = screen(m.z, visible_gold(label, e.ids))
        y = np.column_stack([stat[t] for t in TARGETS])
        h = moments(m, x, y)
        if not j:
            total = np.zeros_like(h)
            names = keys
        check(keys == names)
        total += h
        displays.append(np.diff(m.ptr))
        active.append(np.any(y[0] != y, 0))
        if (j + 1) % 200 == 0:
            print(j + 1, round(time.perf_counter() - t0, 3), flush=True)
    check(j + 1 == 887)
    return dict(
        moment=total / (j + 1),
        features=np.asarray(names),
        menus=np.sum(displays, axis=0),
        varying=np.sum(active, axis=0),
    )


def run(action):
    check(action in ("export", "replay", "verify"))
    check_seals("SAFFRON-PLAN", "SAFFRON-PATH-PLAN", "SAFFRON-CORE", "SAFFRON-FIT-CODE")
    output = RESULTS / "saffron_fit.npz"
    if action == "export":
        check(not output.exists())
        d = aggregate()
        fit = train(d["moment"], tuple(d["features"]))
        save(output, dict(**d, fit=fit))
    else:
        check_seals("SAFFRON-FITTED")
        with np.load(output) as f:
            d = dict(f)
        fit = train(d["moment"], tuple(d["features"]))
        np.testing.assert_allclose(fit, d["fit"], rtol=1.0e-10, atol=1.0e-10)
    if action == "verify":
        for k, x in aggregate().items():
            if k == "moment":
                np.testing.assert_allclose(x, d[k], atol=1.0e-12)
            else:
                check(np.array_equal(x, d[k]))
    rows = []
    for j, tag in enumerate(KERNELS):
        for i, reg in enumerate(PENALTIES):
            for h, name in enumerate(d["features"]):
                rows.append(
                    dict(
                        model=tag,
                        penalty=reg,
                        feature=name,
                        **dict(zip(TARGETS, fit[j, i, h], strict=True)),
                    )
                )
    if action == "export":
        write("saffron_weights", rows)
    import csv

    with (RESULTS / "saffron_weights.csv").open() as f:
        baseline = list(csv.DictReader(f))
    for a, b in zip(rows, baseline, strict=True):
        check(a["model"] == b["model"] and a["feature"] == b["feature"])
        check(all(abs(a[k] - float(b[k])) < 1.0e-10 for k in ("penalty", *TARGETS)))
    print("verified", action, fit.shape, d["menus"], d["varying"])


if __name__ == "__main__":
    run(*sys.argv[1:])
