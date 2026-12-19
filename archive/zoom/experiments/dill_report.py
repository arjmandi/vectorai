"""Replay numerical results. Never read a question, book or hidden grade at inference."""

import csv
import sys

import numpy as np

from src.data import RESULTS
from src.dill import PRIMARY, TAGS
from src.dill_grade import CEILING, EXTRA, METRICS, MODES, VIEWS
from src.dill_report import indexed, limits
from src.guten import WIDTHS, check
from src.salvia import DETAIL
from src.thyme import FORMER
from src.velocity_store import check_seals

from .common import write
from .dill_grade import replay


def comparisons(t):
    with np.load(RESULTS / "salvia_books.npz") as f:
        check(
            np.array_equal(f["books"], t["books"])
            and f["names"].tolist()[-len(DETAIL) :] == list(DETAIL)
        )
        count = len(f["names"]) - len(DETAIL) + 1
        names = f["names"].tolist()[:count]
        check(names[-1] == "control_blank")
        y = f["counts"][:, :count][:, :, :, [0, 5]]
        check(f["metrics"].tolist()[5] == "novel")
    item, labels, mask = indexed(t["names"].tolist(), t["ordered"], names)
    x = t["scores"].transpose(0, 1, 3, 2, 4).reshape(60, -1, 3, 2)
    return limits(np.concatenate([x, y], axis=1), labels, item, mask)


def tables(t):
    names = t["names"].tolist()
    s = t["summary"]
    o = t["bound"].sum(0)
    vmax = t["union"].sum(0)
    price = t["totals"].sum(0)
    observations = []
    profiles = []
    for i, k in enumerate(names):
        for h, w in enumerate(WIDTHS):
            r = dict(method=k, n=1800, width=w, ordered=int(t["ordered"][i]))
            observations.append(
                dict(
                    r,
                    **dict(zip(CEILING, o[i, h], strict=True)),
                    **{"any_" + a: v for a, v in zip(CEILING, vmax[h], strict=True)},
                    **{"screen_" + a: v for a, v in zip(VIEWS, price[i, h], strict=True)},
                )
            )
            for j, term in enumerate(MODES):
                if k != FORMER and j != PRIMARY:
                    continue
                ctx = (
                    dict(zip(EXTRA, t["change"][i, h - 1, j], strict=True))
                    if j < len(TAGS) and h > 0
                    else {x: "" for x in EXTRA}
                )
                profiles.append(
                    dict(r, focus=term, **dict(zip(METRICS, s[i, h, j], strict=True)), **ctx)
                )
    envelope = []
    for metric in (0, 1, 2, 3):
        for j, focus in enumerate(MODES):
            for group, ids in (
                ("ordered", np.flatnonzero(t["ordered"])),
                ("all", np.arange(len(names))),
            ):
                for h, w in enumerate((*WIDTHS, "mean")):
                    x = s[ids, :3, j, metric]
                    y = x[:, h] if h < 3 else x.mean(1)
                    i = ids[y.argmax()]
                    z = s[i, h, j] if h < 3 else s[i, :, j].mean(0)
                    envelope.append(
                        dict(
                            group=group,
                            objective=METRICS[metric],
                            width=w,
                            n=1800,
                            focus=focus,
                            method=names[i],
                            **dict(zip(METRICS, z, strict=True)),
                        )
                    )
    return observations, profiles, envelope


def main(action):
    check(action in ("export", "replay"))
    check_seals("DILL-REPORT-CODE", "DILL-BOOKS", "SALVIA-BOOKS", "SALVIA-CORE")
    if action == "replay":
        check_seals("DILL-RESULTS")
    t = replay()
    a, b, c = tables(t)
    d = comparisons(t)
    for key, rows in zip(("bounds", "profiles", "envelope", "paired"), (a, b, c, d), strict=True):
        key = "dill_" + key
        f = RESULTS / (key + ".csv")
        if action == "export":
            check(not f.exists())
            write(key, rows)
        with f.open() as stream:
            for x, y in zip(csv.DictReader(stream), rows, strict=True):
                check(x.keys() == y.keys())
                for k, v in y.items():
                    if isinstance(v, float):
                        check(abs(float(x[k]) - v) < 1e-8)
                    else:
                        check(x[k] == str(v))
    print("verified", action, len(a), len(b), len(c), len(d))


if __name__ == "__main__":
    main(sys.argv[1])
