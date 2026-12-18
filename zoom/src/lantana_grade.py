"""Group and abstention diagnostics. Serving features and estimation are kept separate."""

import numpy as np

from .clover import SIZES
from .clover_compare import weights
from .clover_grade import METRICS, TRAJECTORY, summaries, verify
from .guten import check
from .hibiscus_grade import evaluate
from .lantana_options import DIRECT, MAIN, MENU, ORDER, STREAMS, chosen, policies
from .lilac_grade import DRAWS
from .lobelia_grade import RESULTS, TYPES, summary
from .myrtle import labels
from .myrtle_grade import joined
from .palmetto_grade import BASE, KNOWN

PRIOR = 2757
RESOLUTION = ("n", "changed", "gained", "lost", "exact_correct", "short_correct")


def differences(raw, selected, votes, counts):
    y = labels(raw)[:, None]
    check(counts.shape == votes.shape[:2] and counts.min() == 0 and counts.max() == 12)
    out = np.zeros((len(STREAMS), 4, 13, len(RESOLUTION)), "i")
    for s, k in enumerate(STREAMS):
        a, b = (votes[:, :, selected[k + t]] for t in ("_energy", "_substitute"))
        check((a[counts <= 3] == b[counts <= 3]).all())
        flags = [
            np.ones_like(a, bool),
            a != b,
            (a != y) & (b == y),
            (a == y) & (b != y),
            a == y,
            b == y,
        ]
        for i in range(4):
            for j, f in enumerate(flags):
                out[s, i, :, j] = np.bincount(counts[:, i][f[:, i]], minlength=13)
    return out


def resolution(d, picked):
    r = d["resolution"]
    check(r.shape == (len(STREAMS), 4, 13, len(RESOLUTION)) and r.min() >= 0)
    check((r.sum(2)[:, :, 0] == 7240).all() and not r[:, :, :4, 1:4].any())
    check((r[:, :, :, 1] >= r[:, :, :, 2] + r[:, :, :, 3]).all())
    check(np.array_equal(r[:, :, :, 2] - r[:, :, :, 3], r[:, :, :, 5] - r[:, :, :, 4]))
    rows = []
    for j, k in enumerate(STREAMS):
        for i, width in enumerate(SIZES):
            q = r[j, i]
            a, b = (picked[k + t] for t in ("_energy", "_substitute"))
            check(
                np.array_equal(
                    q.sum(0)[-2:], d["values"][:, i, [a, b], METRICS.index("accuracy")].sum(0)
                )
            )
            for m, counts in enumerate([q.sum(0), *q], -1):
                if counts[0]:
                    rows.append(
                        dict(
                            streams=k,
                            width=width,
                            m=m,
                            **dict(zip(RESOLUTION, counts, strict=True)),
                        )
                    )
    return rows


def check_records(d, selected):
    verify({k: d[k] for k in BASE})
    focus = np.array(sorted(set(selected.values())), int)
    check(np.array_equal(d["focus"], focus) and len(d["count"]) == 700)
    check(np.array_equal(d["count"].sum(0)[[0, 2, 3]], [7240, 2057, 1402]) and d["open"] == 89)
    check(d["pairs"].shape == (700, 4, len(focus), 4, 3) and d["pop"].shape == (700, 4))
    check(np.array_equal(d["pop"].sum(0), [1107, 157, 938, 12]))
    check(np.array_equal(d["pairs"][:, :, :, 1:].sum(3), d["pairs"][:, :, :, 0]))
    check((d["pairs"] <= d["pop"][:, None, None, :, None]).all())
    check((d["pairs"][..., 0, None] <= d["pairs"][..., 1:]).all())
    check(not d["pairs"][:, :, :, 3, :2].any())
    c = d["cross"]
    check(c.shape == (4, len(MENU), len(KNOWN)) and c.min() >= 0)
    j = selected["direct"]
    check(not c[:, j, 3:].any())
    check(np.array_equal(c[:, :, 1], d["moves"][:, :, 2]))
    check(
        (c[:, :, 0] == c[0, 0, 0]).all()
        and (c[:, :, 2] <= np.minimum(c[:, :, 0], c[:, :, 1])).all()
    )
    check(np.array_equal(c[:, :, 3] - c[:, :, 4], c[:, :, 2] - c[:, j : j + 1, 2]))
    a = d["values"].sum(0, dtype=np.int64)[:, :, METRICS.index("available")]
    check(np.array_equal(c[:, :, 8] - c[:, :, 9], a - a[:, j : j + 1]))


def competitions(picked, size):
    n = len(MENU)
    check(size == n + PRIOR)
    b = picked[MAIN]
    a = picked["direct"]
    old = list(range(n, size))
    direct = [i for i, s in enumerate(MENU) if s.eligible("direct")]
    check(len(direct) == 300 and a in direct and b not in direct)
    every = direct + old
    tests = [
        (MAIN, b, "all_direct", every, False),
        (MAIN, b, "fixed", every, True),
        (MAIN, b, "previous", old, False),
        (MAIN, b, "new", direct, False),
        (MAIN, b, "selected", [a], False),
        (MAIN, b, "other", [j for j in range(size) if j != b], False),
        ("direct", a, "previous", old, False),
    ]
    for s in STREAMS:
        name = s + "_energy"
        j = picked[name]
        mine = MENU[j]
        if s == "one":
            tests.append((name, j, "all_direct", every, False))
        tests.append((name, j, "same_streams", [k for k in direct if MENU[k].base == s], False))
        for form in (*DIRECT, "signed", "shortcut", "substitute"):
            if form != "substitute":
                tests.append(
                    (
                        name,
                        j,
                        form,
                        [k for k, p in enumerate(MENU) if p.form == form and p.base == s],
                        False,
                    )
                )
            tests.append((name, j, "matched_" + form, [ORDER[mine.alternative(form)]], False))
        for form in ("direct", "shortcut", "substitute", "signed"):
            tests.append((name, j, "chosen_" + form, [picked[s + "_" + form]], False))
    return tests


def compare(current, records, picked, draws=DRAWS, block=160):
    primary = {k: current[k] for k in BASE}
    sources = [(policies(), primary), *records]
    names, counts = joined(sources)
    check(len(names) == len(MENU) + PRIOR)
    w = weights(len(counts), draws)
    tests = competitions(picked, len(names))
    pairs = []
    for j, t in enumerate(METRICS):
        x = np.concatenate([q["values"][:, :, :, j] for _, q in sources], axis=2)
        if t == "available":
            check(np.array_equal(x.sum(0)[1:, len(MENU) :].max(1), [709, 823, 835]))
        pairs.extend(evaluate(names, x, counts[:, j], w, tests, t, False, block))
    for j, t in enumerate(TRAJECTORY):
        x = np.concatenate([q["all_three"][:, :, j] for _, q in sources], axis=1)
        pairs.extend(
            evaluate(names, x[:, None, :], counts[:, (0, 2, 3)[j]], w, tests, t, True, block)
        )
    positions = list(current["focus"])
    labels = [names[j] for j in positions]
    style = [
        (
            s + "_energy",
            positions.index(picked[s + "_energy"]),
            other,
            [positions.index(picked[key])],
            False,
        )
        for s in STREAMS
        for other, key in (("selected", "direct"), ("substitute", s + "_substitute"))
    ]
    for j, t in enumerate(TYPES[:3]):
        for k, r in enumerate(RESULTS):
            x = current["pairs"][:, :, :, j, k]
            pairs.extend(
                evaluate(labels, x, current["pop"][:, j], w, style, t + "_" + r, False, block)
            )
    return pairs


def replay(d, records, picks, draws=DRAWS):
    selected = chosen(picks)
    check_records(d, selected)
    now = policies()
    focus = [now[i].name for i in d["focus"]]
    cross = [
        dict(name=p.name, width=w, **dict(zip(KNOWN, d["cross"][j, i], strict=True)))
        for i, p in enumerate(now)
        for j, w in enumerate(SIZES)
    ]
    return dict(
        summary=summaries(now, {k: d[k] for k in BASE}, "test"),
        cross=cross,
        resolution=resolution(d, selected),
        changes=summary(focus, d),
        paired=compare(d, records, selected, draws),
    )
