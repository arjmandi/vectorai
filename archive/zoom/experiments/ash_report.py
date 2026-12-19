"""Whole-article paired comparisons on the held-out development questions."""

import sys

import numpy as np

from src.pine_data import receipt
from src.rowan import check
from src.velocity_store import check_seals
from src.yew import FEE, METHODS, SPLITS

from .ash_grade import select
from .ash_read import MOMENTS, PRIMARY, modes
from .common import write

SEED = 201491
DRAWS = 10000
GROUPS = ("given", "late", "hard")
BASE = (
    "n",
    "n_given",
    "n_late",
    "n_hard",
    "exact",
    "f1",
    "source",
    "given",
    "late",
    "hard",
    "identical",
    "supported",
)
KEYS = (*BASE, *MOMENTS)
PANEL = (
    "exact",
    "f1",
    "source",
    "given",
    "late",
    "hard",
    "identical",
    "supported",
    "same",
    "restored",
    "tv",
    "outside",
    "mass_error",
)
LOOK = {k: j for j, k in enumerate(KEYS)}


def grid():
    return [(index, mode) for index in range(len(METHODS)) for mode in modes(index)]


def read(rows, stage):
    labels = grid()
    grouped = {tag: [] for tag in labels}
    for r in rows:
        index = int(r["index"])
        check(r["stage"] == stage and (r["reader"], float(r["rate"])) == METHODS[index])
        values = grouped[index, r["mode"]]
        check(int(r["article"]) == len(values))
        values.append([float(r[k]) for k in KEYS])
    v = np.array([grouped[tag] for tag in labels])
    check(v.ndim == 3 and np.isfinite(v).all() and (v >= -1.0e-8).all() and v.shape[1] >= 30)

    def get(k):
        return v[:, :, LOOK[k]]

    n = get("n")
    check((n > 0).all() and np.all(n.sum(1) == 2048))
    for k in BASE[:4]:
        check(
            np.all(get(k) == get(k)[0])
            and np.all(get(k) == get(k).astype(int))
            and np.all(get(k) <= n)
        )
    for k in BASE[4:]:
        den = get("n_" + k) if k in GROUPS else n
        check((get(k) <= den + 1.0e-8).all())
    check(
        (get("source") <= get("n_given")).all()
        and (get("supported") <= get("given") + 1e-8).all()
        and (get("supported") <= get("f1") + 1e-8).all()
    )
    for k in MOMENTS:
        check((get(k) <= 8 * n + 1e-8).all())
    check(
        (get("mass_error") <= get("tv") + 1e-8).all()
        and (get("outside") <= get("tv") + 1e-8).all()
        and (get("same") - get("earlier") == get("gained") - get("lost")).all()
        and (get("earlier") <= get("possible")).all()
        and (get("restored") <= 8 * n - get("possible")).all()
        and (get("restored") <= get("gained")).all()
        and (get("restored") <= get("extended")).all()
        and (get("same") - get("restored") <= get("possible")).all()
    )
    check((get("identical")[0] == n[0]).all() and (get("same")[0] == 8 * n[0]).all())
    for h, (index, mode) in enumerate(labels):
        base = labels.index((index, "paid"))
        check(
            np.array_equal(get("possible")[h], get("possible")[base])
            and np.array_equal(get("earlier")[h], get("same")[base])
        )
        if mode == "paid":
            check(all(not get(k)[h].any() for k in ("restored", "gained", "lost", "extended")))
    return labels, v


def den(k, t):
    c = "n_" + k if k in GROUPS else "n"
    return t[..., LOOK[c]] * (8 if k in MOMENTS else 1)


def total(labels, y, stage, which):
    rows = []
    cards = receipt("ash_" + stage + "_reads")
    for (index, mode), u in zip(labels, y.sum(1), strict=True):
        r = cards[index]
        reader, rate = METHODS[index]
        check(int(r["index"]) == index and float(r["rate"]) == rate and r["reader"] == reader)
        check(all(den(k, u) > 0 for k in PANEL))
        rows.append(
            dict(
                stage=stage,
                index=index,
                reader=reader,
                rate=rate,
                mode=mode,
                primary=int(index == PRIMARY and mode == which["heat"]),
                control=int(index == PRIMARY and mode == which["basic"]),
                **{k: int(r[k]) for k in FEE},
                **dict(zip(KEYS, u, strict=True)),
                **{k + "_mean": u[LOOK[k]] / den(k, u) for k in PANEL},
            )
        )
    return rows


def sample(count, draws=DRAWS, seed=SEED):
    check(count >= 1 and draws >= 2)
    x = np.random.default_rng(seed).integers(count, size=(draws, count))
    out = np.zeros((draws + 1, count), float)
    out[0] = 1.0
    np.add.at(out, (np.arange(1, draws + 1)[:, None], x), 1.0)
    return out


def interval(k, v, num):
    w = den(k, v)
    keep = w > 0
    check(keep[0] and keep[1:].any())
    z = num[keep] / w[keep]
    lo, hi = np.quantile(z[1:], [0.025, 0.975])
    return {k: z[0], "lo_" + k: lo, "hi_" + k: hi, "valid_" + k: len(z) - 1}


def contrast(left, right, draw):
    check(np.array_equal(left[:, :4], right[:, :4]))
    w = draw @ left
    delta = draw @ (left - right)
    out = {}
    for k in PANEL:
        out.update(interval(k, w, delta[:, LOOK[k]]))
    return out


def differences(labels, y, which):
    draw = sample(y.shape[1])
    out = []
    for index, (reader, rate) in enumerate(METHODS):
        if rate == 1.0:
            continue
        tag = (index, which["heat"])
        left = y[labels.index(tag)]
        for kind, b in (
            ("chosen", (index, which["basic"])),
            ("paid", (index, "paid")),
            ("teacher", (0, "paid")),
        ):
            values = contrast(left, y[labels.index(b)], draw)
            out.append(
                dict(
                    index=index,
                    reader=reader,
                    rate=rate,
                    mode=tag[1],
                    primary=int(index == PRIMARY and kind != "teacher"),
                    reference=kind,
                    other=b[1],
                    seed=SEED,
                    draws=DRAWS,
                    **values,
                )
            )
    return out


def finish(verify):
    check_seals("ASH-CHOICE", "ASH-EVIDENCE", "ASH-GRADE-CODE", "ASH-REPORT-CODE")
    choice = select(receipt("ash_tune_books"))
    check(receipt("ash_choice") == [{k: str(v) for k, v in x.items()} for x in choice])
    which = {r["family"]: r["mode"] for r in choice if r["chosen"]}
    combined = []
    for stage in SPLITS:
        labels, v = read(receipt("ash_" + stage + "_books"), stage)
        combined.extend(total(labels, v, stage, which))
        if stage == "check":
            effects = differences(labels, v, which)
    goals = [r for r in effects if r["primary"]]
    check(len(goals) == 2 and all(r["valid_f1"] == DRAWS for r in goals))
    success = all(r["lo_f1"] > 0 for r in goals)
    print(which, success, [(r["reference"], r["f1"], r["lo_f1"], r["hi_f1"]) for r in goals])
    for name, rows in [("ash_summary", combined), ("ash_differences", effects)]:
        if verify:
            check(receipt(name) == [{k: str(v) for k, v in row.items()} for row in rows])
        else:
            write(name, rows)
        print(name, len(rows))


if __name__ == "__main__":
    check(len(sys.argv) == 2 and sys.argv[1] in ("export", "verify"))
    finish(sys.argv[1] == "verify")
