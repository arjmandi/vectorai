"""Measure extracted words separately from the article, source and address."""

import numpy as np

from .caraway_stats import DRAWS, SEED, ci, cluster_boot, group_ids, ordered
from .rowan import check
from .sumac_pairs import PRIMARY, REFERENCES, SIZES, inventory, select

METRICS = (
    "source",
    "f1",
    "em",
    "address",
    "supported_f1",
    "supported_em",
    "supported_address",
    "joint_em",
    "joint_f1",
    "ceiling",
)


def covers(row, targets, width=30):
    """Any legal contiguous response with both exact endpoints?"""
    for u, v in targets:
        if u < 0 or v <= u:
            continue
        i = np.searchsorted(row[:, 0], u, side="left")
        j = np.searchsorted(row[:, 0], u, side="right")
        if i < j:
            # Even in a tokenizer with duplicated starts, use the whole union of ends.
            if np.any(row[i : min(len(row), j + width - 1), 1] == v):
                return True
    return False


def measure(values, source, sampler, available):
    """Only select reads scores. Truth affects the subsequent accounting."""
    n = len(available)
    k = len(values)
    check(values.shape == (k, 2 * n, 3) and len(source) == 2 * n)
    evidence = np.zeros((n, k, len(METRICS)), "d")
    for j, a in enumerate(values):
        pick = select(a, source)
        ok = pick % 2 == 0
        em, f1, exact = np.asarray([sampler(i, int(a[i, 0]), int(a[i, 1])) for i in pick]).T
        given = np.asarray([sampler(i, int(a[i, 0]), int(a[i, 1])) for i in range(0, 2 * n, 2)])
        check(
            (exact <= ok).all() and (exact <= available).all() and (given[:, 2] <= available).all()
        )
        evidence[:, j] = np.column_stack(
            [ok, f1, em, exact, given[:, 1], given[:, 0], given[:, 2], ok * em, ok * f1, available]
        )
    return evidence


def anonymous(articles, rows):
    check(len(articles) == len(rows) and ((rows >= 0) & (rows <= 1)).all())
    group = group_ids(articles)
    x = np.zeros((group.max() + 1, 1 + np.prod(rows.shape[1:])), "d")
    np.add.at(x, group, np.column_stack([np.ones(len(rows)), rows.reshape(len(rows), -1)]))
    return ordered(x)


def controls(name):
    arms = inventory(name)
    menus = {
        "step": ["step_human_source"],
        "direct": ["direct_human_source"],
        "primary_controls": ["step_human_source", "direct_human_source"],
        "direct_menu": [k for k in arms if k.startswith(("step_", "direct_", "maple_"))],
        "compact": [k for k in arms if k != PRIMARY and not k.startswith("hemlock_")],
        "teacher": ["solve_teacher_source"],
        "cosine": ["solve_human_cosine"],
        **{"drop" + str(i): ["coarse" + str(i) + "_human_source"] for i in range(1, 5)},
    }
    if name in REFERENCES:
        menus.update(
            maple=["maple_peak", "maple_cosine"],
            original=["hemlock_original"],
            adapted=["hemlock_adapted"],
            sort=["hemlock_sort"],
            paid=[k for k in arms if k.startswith("hemlock_")],
        )
    check(all(a and PRIMARY not in a and set(a) <= set(arms) for a in menus.values()))
    return menus


def grade(name, groups):
    arms = inventory(name)
    n = SIZES[name]
    counts = groups[:, 0]
    check(counts.sum() == n and np.array_equal(counts, np.rint(counts)) and np.all(counts > 0))
    data = groups[:, 1:].reshape(len(counts), len(arms), len(METRICS))
    check((data >= 0).all() and (data <= counts[:, None, None] + 1e-10).all())
    check((data[:, :, -1] == data[:, :1, -1]).all())
    raw = data.sum(0)
    avg = 100 * raw / n
    records = [
        dict(
            part=name,
            method=k,
            n=n,
            articles=len(data),
            right=int(raw[j, 0]),
            found=int(raw[j, 3]),
            possible=int(raw[j, -1]),
            **dict(zip(METRICS, avg[j], strict=True)),
        )
        for j, k in enumerate(arms)
    ]
    draws = cluster_boot(data, counts)
    mine = arms.index(PRIMARY)
    pairs = []
    for key, menu in controls(name).items():
        ids = [arms.index(k) for k in menu]
        for j, metric in enumerate(METRICS[:-1]):
            winner = ids[np.argmax(avg[ids, j])]
            delta = 100 * (draws[:, mine, j] - draws[:, ids, j].max(1))
            pairs.append(
                dict(
                    part=name,
                    metric=metric,
                    against=key,
                    leader=arms[winner],
                    choices=len(ids),
                    n=n,
                    articles=len(data),
                    mine=avg[mine, j],
                    rival=avg[winner, j],
                    delta=avg[mine, j] - avg[winner, j],
                    **ci(delta, 2),
                    draws=DRAWS,
                    seed=SEED,
                )
            )
    return records, pairs


def check_paid(rows, old):
    for stage in REFERENCES:
        arms = {r["method"]: r for r in rows if r["part"] == stage}
        previous = [r for r in old if r["stage"] == stage]
        check(len(previous) == len(controls(stage)["paid"]))
        for r in previous:
            actual = arms["hemlock_" + r["mode"]]
            check(int(r["n"]) == actual["n"])
            for key in ("source", "em", "f1"):
                check(abs(100 * float(r[key]) - actual[key]) < 1e-9)
