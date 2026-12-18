"""Common title sums. No model selection or answer fitting in the comparison."""

import numpy as np

from .anise import OPTIONS, POLICY
from .caraway_stats import DRAWS, SEED, aggregate, ci, cluster_boot, group_ids, ordered
from .chervil_field import METHODS, PRIMARY
from .fennel import NAMES, POLICIES
from .guten import WIDTHS, check

QA = tuple(prefix + t for prefix in ("base_", "new_") for t in METHODS)
DISPLAY = tuple(prefix + t for prefix in ("base_", "new_") for t in NAMES) + tuple(
    "plan_" + k for k in POLICY
)
FIRST = NAMES.index("average_half_mixed_keep")


def group(rows, part, selected):
    table = dict(answer=np.asarray(QA), display=np.asarray(DISPLAY), selected=np.array(selected))
    names, seen, body = zip(*rows, strict=True)
    mask = np.array(seen, bool)
    limits = (
        {part: np.ones(len(mask), bool)}
        if part == "val"
        else {part: np.ones(len(mask), bool), "familiar": mask, "other": ~mask}
    )
    values = np.stack(body)
    check(
        values.shape[1] == 4 + len(QA) * 4 + len(DISPLAY) * 3
        and ((values >= 0) & (values <= 1)).all()
    )
    for k, use in limits.items():
        total = ordered(aggregate(group_ids(np.asarray(names)[use]), values[use]))
        check(total.min() >= 0 and total.max() < 32768)
        table[k] = total.astype("i2")
    return table


def unpack(x):
    stop = 4 + 4 * len(QA)
    head = x[..., :4]
    pairs = x[..., 4:stop].reshape(*x.shape[:-1], len(QA), 2, 2)
    views = x[..., stop:].reshape(*x.shape[:-1], len(DISPLAY), 3)
    return head, pairs, views


def measures(x):
    h, pairs, views = unpack(x)
    f1 = 200.0 * pairs[..., 1] / np.maximum(pairs[..., 0] + h[..., None, 1:3], 1.0e-12)
    coverage = 100.0 * views / h[..., None, 0, None]
    return f1, coverage


def menus(h, level):
    if level == "answer":
        m = len(METHODS)
        direct = [i for i, t in enumerate(METHODS) if not t.endswith(("_half", "_strong"))]
        return dict(
            same_old=[h - m],
            old_direct=direct,
            new_direct=[i + m for i in direct],
            direct=direct + [i + m for i in direct],
            field_uncoupled=[m + METHODS.index("field_independent")],
            alternatives=[i for i in range(len(QA)) if i != h],
        )
    m = len(NAMES)
    direct = [i for i, p in enumerate(POLICIES) if p.control]
    other = [i + m for i in direct]
    plan = [i + 2 * m for i, (c, p) in enumerate(OPTIONS) if c.control and c.limits == "three"]
    extra = [i + 2 * m for i, (c, p) in enumerate(OPTIONS) if c.control and c.limits != "three"]
    return dict(
        same_old=[h - m],
        chosen_old=[FIRST],
        old_direct=direct + plan,
        new_direct=other,
        direct=direct + other + plan,
        flex_direct=direct + other + plan + extra,
        matching=[
            j for j in direct + other if POLICIES[j % m].nested and POLICIES[j % m].guard == "wide"
        ]
        + [
            j
            for j in plan
            if OPTIONS[j - 2 * m][1] != "free" and OPTIONS[j - 2 * m][0].policy.guard == "wide"
        ],
        alternatives=[i for i in range(len(DISPLAY)) if i != h],
    )


def compare(k, n, titles, design, h, names, level, point, draws):
    labels = ("long", "short") if level == "answer" else (*map(str, WIDTHS), "mean", "fixed")
    output = []
    for group, rivals in menus(h, level).items():
        sample = draws[:, rivals]
        for j, key in enumerate(labels):
            if key == "mean":
                a, b = point[h].mean(), point[rivals].max(0).mean()
                z = (draws[:, h] - sample.max(1)).mean(1)
                name = "per_width"
            elif key == "fixed":
                best = rivals[point[rivals].mean(1).argmax()]
                a, b = point[h].mean(), point[best].mean()
                z = draws[:, h].mean(1) - sample.mean(2).max(1)
                name = names[best]
            else:
                best = rivals[point[rivals, j].argmax()]
                a, b = point[h, j], point[best, j]
                z = draws[:, h, j] - sample[:, :, j].max(1)
                name = names[best]
            output.append(
                dict(
                    part=k,
                    metric=level,
                    design=design,
                    name=names[h],
                    outcome=key,
                    against=group,
                    leader=name,
                    n=n,
                    titles=titles,
                    controls=len(rivals),
                    mine=a,
                    rival=b,
                    delta=a - b,
                    **ci(z, 2 if level == "answer" else 3),
                    seed=SEED,
                    draws=len(draws),
                )
            )
        del sample
    return output


def report(d, k, resamples=DRAWS):
    x = d[k]
    check(tuple(d["answer"]) == QA and tuple(d["display"]) == DISPLAY)
    counts = x[:, 0]
    n = int(counts.sum())
    check((counts > 0).all() and (x >= 0).all() and (x <= counts[:, None]).all())
    h, a, v = unpack(x)
    check(
        (a[..., 1] <= a[..., 0]).all()
        and (a[..., 1] <= h[:, None, 1:3]).all()
        and (v <= h[:, None, 3, None]).all()
    )
    estimates = measures(x.sum(0))
    boot = measures(cluster_boot(x, counts, draws=resamples))
    rows = compare(
        k,
        n,
        len(x),
        "answer",
        len(METHODS) + METHODS.index(PRIMARY),
        QA,
        "answer",
        estimates[0],
        boot[0],
    )
    for name, i in (("fixed", FIRST), ("selected", NAMES.index(str(d["selected"])))):
        rows += compare(k, n, len(x), name, len(NAMES) + i, DISPLAY, "text", estimates[1], boot[1])
    return rows
