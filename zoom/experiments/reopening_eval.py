"""Replay all frozen decisions. Separate an initial miss, insufficient purchases and ranking error."""

import sys

import numpy as np

from src.data import CACHE

from .common import write
from .reopening import ORIGINAL, WEIGHTS, Cases, Plan, chosen

METRICS = (
    "calls",
    "tokens",
    "match",
    "f1",
    "hit",
    "supported",
    "late_f1",
    "hard_f1",
    "hard_hit",
    "late_hit",
)
DIR = CACHE / "reopening"


def groups(c):
    k = np.unique(c.x.cluster, return_inverse=True)[1]
    return k, np.stack([np.bincount(k, weights=v) for v in (np.ones(c.n), c.x.late, c.x.hard)])


def sums(c, g, pay, who, score):
    y = c.x
    return np.stack(
        [
            np.bincount(g, weights=x)
            for x in (
                pay.sum(1),
                np.einsum("ij,ij->i", pay, c.cost),
                who,
                score[:, 1],
                score[:, 2],
                score[:, 3],
                y.late * score[:, 1],
                y.hard * score[:, 1],
                y.hard * score[:, 2],
                y.late * score[:, 2],
            )
        ]
    )


def stats(data, size):
    raw = data.sum(-1) / size.sum(-1)[[0, 0, 0, 0, 0, 0, 1, 2, 2, 1]]
    vals = dict(zip(METRICS, raw, strict=True))
    vals["balanced"] = 0.6 * vals["f1"] + 0.2 * vals["late_f1"] + 0.2 * vals["hard_f1"]
    return vals


def missed(c, tag, active, j, s):
    x = c.x
    paid = (active & x.gold.astype(bool)).any(1)
    teacher = active[c.i, c.best]
    for key, g in [
        ("all", np.ones(c.n, bool)),
        ("hard", x.hard),
        ("late", x.late),
        ("missing", ~c.valid),
    ]:
        if not g.any():
            continue

        def count(u, group=g):
            return int((u & group).sum())

        recovered = count(s[:, 2] > 0)
        away = count(paid & (s[:, 2] == 0))
        notread = count(c.valid & ~paid)
        absent = count(~c.valid)
        assert recovered + away + notread + absent == g.sum()
        lost = c.whole[:, 1] - s[:, 1]
        yield dict(
            method=tag,
            subset=key,
            n=g.sum(),
            absent=absent,
            unread=notread,
            rejected=away,
            correct=recovered,
            read_every=count(active.all(1)),
            winner_miss=count(~teacher),
            changed=count(c.best != j),
            gained=count(lost < 0),
            lost=count(lost > 0),
            f1_delta=-lost[g].mean(),
            late_enough=count(teacher & (c.best != j)),
            rescued=count((s[:, 2] > 0) & (c.whole[:, 2] == 0)),
            harmed=count((s[:, 2] == 0) & (c.whole[:, 2] > 0)),
        )


def grades(c, g, size):
    plans, options = chosen()
    out = []
    errors = []
    items = {}
    by = {}
    for k, item in options.items():
        active = c.purchase(item)
        base = c.offer(active)
        y, j = c.evaluate(active, item.z, item.u)
        hit = active[c.i, c.best]
        if (item.z, item.u) == ORIGINAL:
            assert np.array_equal(hit, j == c.best)
        value = sums(c, g, active, hit, y)
        d = stats(value, size)
        assert (
            abs(base.pop("tokens") - d["tokens"]) < 1e-8
            and abs(base.pop("match") - d["match"]) < 1e-10
        )
        by[k] = dict(
            name=k,
            rule=item.rule,
            price=item.weight,
            cap=item.cap,
            z=item.z,
            u=item.u,
            n=c.n,
            em=y[:, 0].mean(),
            **base,
            **d,
        )
        items[k] = value
        errors.extend(missed(c, k, active, j, y))
    for role, which in plans.items():
        out.append(dict(role=role, **by[which]))
    return out, errors, np.stack([items[plans[k]] for k in plans]), list(plans)


def depth(c):
    rows = []
    for k in (1, 3, 5):
        minimum = k
        for cap in (k, k + 1):
            for name in sorted(c.options):
                x = c.purchase(Plan(name, 0, cap), minimum)
                assert (x.sum(1) >= minimum).all()
                correct = x & (c.rank < k)
                y = np.where(x, c.columns[ORIGINAL], -np.inf)
                top = np.argsort(np.argsort(-y, axis=1, kind="stable"), axis=1, kind="stable") < k
                assert not (top & ~x).any() and not (correct & ~top).any()
                values = dict(
                    method=name,
                    k=k,
                    cap=cap,
                    reads=x.sum(1).mean(),
                    tokens=(c.cost * x).sum(1).mean(),
                    capture=correct.sum(1).mean() / k,
                    complete=(correct.sum(1) == k).mean(),
                    path=(x * c.truth[:, :, 1, k - 1]).sum(1).mean() / k,
                    hit=(top * c.x.gold).sum(1).mean(),
                    emitted=top.sum(1).mean(),
                )
                rows.append(values)
    return rows


def fixed_cost(c, g, size):
    rows = []
    values = []
    for key, active in c.fixed():
        if key.endswith("_8") and key != "initial_8":
            continue
        if key.endswith("_1") and key not in ("initial_1", "leader_0_1"):
            continue
        correct = active[c.i, c.best]
        for z, u in WEIGHTS:
            y, j = c.evaluate(active, z, u)
            x = sums(c, g, active, correct, y)
            if (z, u) == ORIGINAL:
                assert np.array_equal(correct, c.best == j)
            rows.append(
                dict(
                    name=f"{key}_{z:g}_{u:g}",
                    order=key,
                    z=z,
                    u=u,
                    reference=(z, u) == ORIGINAL,
                    **stats(x, size),
                )
            )
            values.append(x)
    return rows, np.stack(values)


def run(split):
    DIR.mkdir(exist_ok=True)
    tag = "reopening_" + split
    c = Cases(split)
    g, size = groups(c)
    assert c.n == size[0].sum()
    print(split, "active", len(c.options), c.n, len(size[0]), flush=True)
    data, err, policies, labels = grades(c, g, size)
    write(tag, data)
    write(tag + "_loss", err)
    write(tag + "_display", depth(c))
    for d in data:
        if d["role"] in (
            "faithful_3",
            "reference_entry",
            "reference_balanced_3",
            "practical_balanced_3",
            "full",
        ):
            print(
                split,
                d["role"],
                *[
                    round(float(d[k]), 5)
                    for k in ("calls", "tokens", "match", "f1", "hit", "hard_f1", "late_f1")
                ],
                flush=True,
            )
    if c.stats is not None:
        write(
            tag + "_sweep",
            [
                dict(
                    n=c.n,
                    atoms=c.stats[:, 0].sum(),
                    changes=c.stats[:, 1].sum(),
                    mean=c.stats[:, 1].mean(),
                    p95=np.quantile(c.stats[:, 1], 0.95),
                    peak=c.stats[:, 1].max(),
                    single=c.stats[:, 2].max(),
                )
            ],
        )
    rows, x = fixed_cost(c, g, size)
    write(tag + "_fixed", rows)
    np.savez_compressed(
        DIR / (tag + ".npz"),
        groups=size,
        values=policies,
        methods=labels,
        fixed=x,
        names=[r["name"] for r in rows],
        keep=[r["reference"] for r in rows],
    )
    print("fixed", len(rows), flush=True)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        assert job in ("check", "test", "adv")
        run(job)
