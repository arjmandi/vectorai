"""An evaluator with the answer key can request one specific missing source."""

import numpy as np

from .guten import check
from .mango_stats import envelope
from .sumac import MODES
from .switch_limit import EPS, LIMIT, METRICS
from .switch_support import PARTS, contributions, largest, name, population

GROUPS = (*PARTS, "any", "late", "hard", "absent")
ORDERS = ("bid", "uncertainty", "margin")
TARGETS = ("hard", "available", "available_hard")


def opened(order, amount):
    rows, cols = order.shape
    check(amount.shape == (rows,) and amount.dtype.kind in "ui" and order.dtype.kind in "ui")
    check((amount >= 0).all() and (amount <= cols).all())
    i, t = np.nonzero(np.arange(cols) < amount[:, None])
    j = order[i, t]
    check((j >= 0).all() and (j < cols).all())
    used = np.zeros_like(order, bool)
    used[i, j] = True
    check(np.array_equal(used.sum(1), amount))
    return used


def extra(old, active, gold, hard, paid):
    """Keep the original span or spend one call to get a real competing span on target cases."""
    n = len(old)
    check(old.shape == (n, 2) and active.shape == gold.shape == paid.shape[:2])
    check(gold.dtype == hard.dtype == active.dtype == bool and hard.shape == (n,))
    check((gold.sum(1) <= 1).all() and gold[hard].any(1).all())
    check(paid.shape[2] == 2 and np.array_equal(paid[:, :, 1], gold))
    choice = hard[:, None] & gold & ~active
    additional = choice.any(1)
    reply = largest(paid, choice)
    better = (reply[:, 0] > old[:, 0]) | ((reply[:, 0] == old[:, 0]) & (reply[:, 1] > old[:, 1]))
    pick = additional & better
    actual = np.where(pick[:, None], reply, old)
    check((actual >= old).all() and not np.any(pick & ~additional))
    return additional, pick, actual, np.maximum(reply, old)


def classes(active, gold, group, gap):
    """Partition each group by where the original service stopped."""
    touched = active.any(1)
    reached = (active & gold).any(1)
    check(not (reached & ~touched).any() and gap.shape == group.shape == touched.shape)
    sub = [group == j for j in range(4)]
    sub.extend([np.ones_like(gap), group % 2 == 1, group >= 2, ~gold.any(1)])
    main = np.stack((~touched, touched & ~reached, reached), axis=1)
    check((main.sum(1) == 1).all())
    return np.stack([np.stack((main[s].sum(0), main[s & gap].sum(0))) for s in sub])


def examine(offers, p, targets):
    """For each ordering count targets seen at each prefix, releasing only fixed cutoffs."""
    n = len(offers)
    check(p.shape == (n, 8) and np.isfinite(offers).all() and np.isfinite(p).all())
    check(len(targets) == len(TARGETS))
    two = np.sort(p, axis=1)[:, -2:]
    key = (-offers, two[:, 1], two[:, 1] - two[:, 0])
    out = np.zeros((len(key), len(targets), 6), int)
    for k, v in enumerate(key):
        idx = np.argsort(v, kind="stable")
        for j, t in enumerate(targets):
            check(t.shape == (n,) and t.dtype == bool)
            r = np.flatnonzero(t[idx]) + 1
            q = len(r)
            out[k, j, :3] = q, (r <= 27).sum(), (r <= LIMIT // 8).sum()
            if q:
                out[k, j, 3:] = r[[(q - 1) // 2, (9 * q - 1) // 10, q - 1]]
    return out


def aggregates(cluster, group, measured, amount, added, switched, old):
    """Whole articles preserve both overlapping groups and all work."""
    n = len(measured)
    check(amount.shape == added.shape == switched.shape == (n,))
    check(not (switched & ~added).any() and (measured >= old).all())
    paid = amount + added.astype(int)
    check(
        (paid >= 0).all()
        and (paid <= 8).all()
        and not (measured[~switched] != old[~switched]).any()
    )
    z = np.zeros((48, 5), int)
    np.add.at(
        z,
        cluster,
        np.column_stack((paid, paid > 0, added, switched, measured[:, 0] > old[:, 0])).astype(int),
    )
    return np.column_stack((contributions(population(cluster, group, measured)), z))


def summary(data, support, limit, panel):
    w = limit["weights"].astype(int)
    n = panel["count"]
    reference = panel["reference"]
    check(w.shape == (10001, 48) and w[0].min() == w[0].max() == 1 and (w.sum(1) == 48).all())
    c = support["count"]
    check(c.shape == (48, 4) and c.sum() == 2048)
    sizes = contributions(np.repeat(c[:, :, None], 2, axis=2))
    check(np.array_equal(w @ sizes, n) and (n > 0).all())
    a = int((sizes[:, 3] > 0).sum())
    check(a == 17 and n[0, 2:].tolist() == [77, 27])
    stages, coverage, scores, ceilings = [], [], [], []
    keys = set()
    for m in MODES:
        baseline = limit[m + "_per_question"]
        old = w @ baseline
        purchased = support[name(m, "purchased", 0)]
        for rep in (1, 2):

            def get(tag, mode=m, r=rep):
                k = name(mode, tag, r)
                keys.add(k)
                return data[k]

            tag = dict(mode=m, rep=rep)
            stage = get("stages")
            check(
                stage.shape == (len(GROUPS), 2, 3)
                and (stage >= 0).all()
                and (stage[:, 1] <= stage[:, 0]).all()
            )
            check(np.array_equal(stage[:4, 0].sum(1), c.sum(0)))
            check(
                np.array_equal(stage[:4].sum(0), stage[4])
                and np.array_equal(stage[[1, 3]].sum(0), stage[5])
                and np.array_equal(stage[[2, 3]].sum(0), stage[6])
            )
            check(not stage[7, :, 2].any())
            for j, g in enumerate(GROUPS):
                for b, T in enumerate(("all", "extra_f1")):
                    s = stage[j, b]
                    stages.append(
                        dict(
                            **tag,
                            group=g,
                            subset=T,
                            n=int(s.sum()),
                            unopened=int(s[0]),
                            other_only=int(s[1]),
                            source_read=int(s[2]),
                        )
                    )
            r = get("coverage")
            check(r.shape == (len(ORDERS), len(TARGETS), 6) and (r >= 0).all())
            for j, o in enumerate(ORDERS):
                for k, t in enumerate(TARGETS):
                    q, at, more, half, nine, full = r[j, k]
                    check(q == (stage[6, 0].sum(), stage[4, 1].sum(), stage[6, 1].sum())[k])
                    check(
                        at <= min(27, more)
                        and more <= min(q, LIMIT // 8)
                        and half <= nine <= full <= n[0, 0]
                    )
                    coverage.append(
                        dict(
                            **tag,
                            order=o,
                            target=t,
                            n=q,
                            first_27=at,
                            first_191=more,
                            need_half=half,
                            need_nine_tenths=nine,
                            need_all=full,
                        )
                    )

            b = get("choice")
            check(b.shape == (48, 9) and (b[:, :4] >= baseline[:, :4] - 1e-10).all())
            check((b[:, :4] <= sizes + 1e-10).all() and (b[:, 4:] == b[:, 4:].astype(int)).all())
            check(
                np.array_equal(b[:, 4], baseline[:, 4] + b[:, 6]) and (b[:, 6] <= sizes[:, 3]).all()
            )
            check(
                (b[:, 5] >= baseline[:, 5]).all()
                and (b[:, 5] <= b[:, 4]).all()
                and (b[:, 6] >= b[:, 7]).all()
                and (b[:, 7] >= b[:, 8]).all()
            )
            diff = b[:, :4] - baseline[:, :4]
            check(np.max(abs(diff[:, 0] - diff[:, 3])) < 1e-8)
            q = w @ b
            y = q[:, :4] / n
            f = q[:, 4] / n[:, 0]
            advantage = y[:, 0] - envelope(panel["envelope"], f)[2]
            gain = 100 * (y - old[:, :4] / n)
            lo, hi = np.quantile(gain[1:, 3], [0.025, 0.975])
            cap = get("upper")
            check(
                cap.shape == purchased.shape
                and (cap >= purchased).all()
                and np.array_equal(cap[:, :2], purchased[:, :2])
            )
            check((cap <= support[name(m, "locator", rep)] + 1e-10).all())
            bound = (w @ contributions(cap)) / n
            for i, tol in enumerate(EPS):
                cheap = panel["price"][:, i] >= (2 - 1e-10) * f
                good = (reference - y <= tol + 1e-12).all(1)
                joint = good & cheap & (advantage > 1e-12)
                scores.append(
                    dict(
                        **tag,
                        tolerance=tol,
                        calls=int(q[0, 4]),
                        paid_questions=int(q[0, 5]),
                        extra=int(q[0, 6]),
                        changed=int(q[0, 7]),
                        better_f1=int(q[0, 8]),
                        **dict(zip(METRICS, 100 * y[0], strict=True)),
                        edge=100 * advantage[0],
                        delta_hard=gain[0, 3],
                        lo=lo,
                        hi=hi,
                        articles=a,
                        observed=int(joint[0]),
                        quality=int(good[1:].sum()),
                        cheap=int(cheap[1:].sum()),
                        joint=int(joint[1:].sum()),
                        draws=len(w) - 1,
                    )
                )
                upper_ok = (reference - bound <= tol + 1e-12).all(1)
                ceilings.append(
                    dict(
                        **tag,
                        tolerance=tol,
                        **dict(zip(METRICS, 100 * bound[0], strict=True)),
                        original=int(upper_ok[0]),
                        quality=int(upper_ok[1:].sum()),
                        draws=len(w) - 1,
                    )
                )
    check(keys == set(data))
    return dict(stages=stages, coverage=coverage, scores=scores, ceilings=ceilings)
