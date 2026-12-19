"""Group and abstention diagnostics. Serving features and estimation are kept separate."""

import numpy as np

from .clover import SIZES
from .clover_compare import weights
from .clover_grade import METRICS, TRAJECTORY, summaries, verify
from .guten import check
from .hibiscus_grade import evaluate
from .lilac import structure
from .lilac_grade import DRAWS
from .lobelia_grade import RESULTS, TYPES, summary
from .myrtle import labels
from .myrtle_grade import joined
from .palmetto_options import FAMILIES, MENU, chosen, policies

PRIOR = 2525
KNOWN = (
    "unknown",
    "issued",
    "correct",
    "gained",
    "lost",
    "lost_binary",
    "regained_binary",
    "different",
    "added_groups",
    "lost_groups",
)
BASE = ("count", "values", "all_three", "moves", "open")


def crossing(raw, votes, reference):
    y = labels(raw)[:, None, None]
    groups = structure(raw)
    check(votes.shape[:2] == (len(raw), 4) and votes.min() >= 0 and votes.max() <= 2)
    answer = votes == y
    old = votes[:, :, reference, None]
    before = answer[:, :, reference, None]
    marked = np.broadcast_to(y == 2, votes.shape)
    binary = np.broadcast_to((y >= 0) & (y < 2), votes.shape)
    complete = np.zeros((len(groups), 4, votes.shape[2]), bool)
    for j, g in enumerate(groups.values()):
        complete[j] = answer[list(g.values())].all(0)
    previous = complete[:, :, reference, None]
    items = (
        marked,
        votes == 2,
        marked & answer,
        marked & answer & ~before,
        marked & ~answer & before,
        binary & before & (votes == 2),
        binary & answer & (old == 2),
        votes != old,
        complete & ~previous,
        previous & ~complete,
    )
    return np.stack([z.sum(0) for z in items], axis=-1).astype("i")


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
    b = picked["area"]
    a = picked["direct"]
    old = list(range(n, size))
    direct = [i for i, s in enumerate(MENU) if s.eligible("direct")]
    check(len(direct) == 202 and a in direct and b not in direct)
    every = direct + old
    tests = [
        ("area", b, "all_direct", every, False),
        ("area", b, "fixed", every, True),
        ("area", b, "previous", old, False),
        ("area", b, "new", direct, False),
        ("area", b, "selected", [a], False),
        ("area", b, "other", [j for j in range(size) if j != b], False),
        ("direct", a, "previous", old, False),
        ("area_ordinary", picked["area_ordinary"], "all_direct", every, False),
    ]
    for k in FAMILIES:
        if k not in ("area", "direct", "area_ordinary"):
            tests.append(("area", b, k, [i for i, s in enumerate(MENU) if s.eligible(k)], False))
    for k in ("history", "matrix", "symmetric", "current", "latest", "products"):
        tests.append(("area", b, "matched_" + k, [MENU.index(MENU[b].matched(k))], False))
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
            check(np.array_equal(x.sum(0)[1:, len(MENU) :].max(1), [644, 729, 732]))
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
            "area",
            positions.index(picked["area"]),
            "selected",
            [positions.index(picked["direct"])],
            False,
        )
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
        changes=summary(focus, d),
        paired=compare(d, records, selected, draws),
    )
