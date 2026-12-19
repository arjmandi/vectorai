"""Rebuild domain-specific and shared fixed competitors from the published aggregates."""

from fractions import Fraction

import numpy as np

from .beacon import require
from .beacon_stats import QUALITY
from .channel import pack_policy, unpack_policy
from .conduit_bench import ALL, check_pair
from .conduit_policy import FREE, HYBRID, JOINT, MAIN, OLD, RANK, RETURN, TERMS
from .crossing import summary
from .menu_bound import SCALE, Problem, check
from .rescue_grade import group_counts
from .squadshifts_rules import DEPTH, INDEX, METHODS, RETURNED
from .yardstick_grade import totals

LABELS = ("f1", "source", "late", "hard")
HIST = tuple("buy" + str(k) for k in range(9))


def problem(tables, den):
    """The combined population can overflow either 48-bit word when added in int64."""
    require(
        len(tables) > 0
        and all(t.shape == (len(ALL), 7) and t.dtype == np.int64 for t in tables)
        and len(den) == 4
        and min(den) > 0
        and den[0] == den[1],
        "Invalid domains",
    )
    scores = []
    for group in zip(*tables, strict=True):
        # Reconstruct each domain in Python integers *before* adding across domains.
        scores.append(tuple(sum(x) for x in zip(*(totals(t) for t in group), strict=True)))
    ref = scores[INDEX]
    limit = tuple(int(n) * SCALE for n in den)
    require(
        all(all(0 <= v <= b for v, b in zip(a, limit, strict=True)) for a in scores),
        "Score exceeds available answers",
    )
    cols = [
        [int(d) * limit[0], *[a - b for a, b in zip(ref, score, strict=True)]]
        for d, score in zip(DEPTH, scores, strict=True)
    ]
    baseline = dict(zip(LABELS, [a / b for a, b in zip(ref, limit, strict=True)], strict=True))
    return Problem([cols], tuple(x // 100 for x in limit)), baseline


def fit(tag, task):
    from .menu_search import solve

    result, w, mu = solve(task, INDEX)
    if not result.exact:
        from .channel_polish import optimize

        result, w, mu, _ = optimize(task, w)
    require(result.exact, "Missing proof of minimum")
    return dict(panel=tag, **pack_policy(w, mu))


def audit_minimum(tag, task, record):
    require(record["panel"] == tag, "Different mixture")
    w, mu = unpack_policy(record)
    exact = check(task, w, mu)
    require(exact.exact and len(w) == 1, "Fixed bound not tight")
    (mix,) = w
    cost = sum(int(DEPTH[k]) * v for k, v in mix.items())
    require(cost * 100 * task.budget[0] == exact.high, "Unbalanced solution")
    row = dict(
        panel=tag,
        candidates=len(ALL),
        active=len(mix),
        reads=float(cost),
        **{
            k: float(-x / (100 * cap))
            for k, x, cap in zip(QUALITY, exact.losses, task.budget, strict=True)
        },
    )
    shares = [
        dict(panel=tag, method=ALL[j], depth=int(DEPTH[j]), share=float(v))
        for j, v in sorted(mix.items())
    ]
    return cost, row, shares


def alternatives(scores, members):
    """All candidates unless equal to each other or dominated by the same observed leader."""
    values = np.ascontiguousarray(scores[:, members].T)
    winner = values.sum(1).argmax()
    # Row counts are nonnegative on every draw, so weak, coordinatewise dominance suffices.
    mask = (values > values[winner]).any(1)
    mask[winner] = True
    block = values[mask]
    raw = block.view(np.dtype((np.void, block.shape[1] * block.itemsize))).ravel()
    positions = np.unique(raw, return_index=True)[1]
    return members[winner], members[mask][np.sort(positions)]


def frontier(tag, scores, counts, w, block=128):
    require(
        scores.shape == (len(counts), len(ALL))
        and w.shape[1] == len(counts)
        and np.all(w[0] == 1)
        and np.all(w >= 0)
        and block > 0,
        "Invalid resampling",
    )
    n = w @ counts[:, 0].astype(float)
    require(n.min() > 0, "Empty draw")
    best = np.full((len(w), 9), -np.inf)
    names, rows = [], []
    for k in range(9):
        members = np.flatnonzero(DEPTH == k)
        j, candidates = alternatives(scores, members)
        names.append(ALL[j])
        for a in range(0, len(candidates), block):
            use = candidates[a : a + block]
            s = (w @ scores[:, use]).max(1)
            best[:, k] = np.maximum(best[:, k], s)
        leader = w @ scores[:, j]
        require(abs(best[0, k] - leader[0]) < 1e-8, "Missing strongest fixed answer")
        rows.append(
            dict(
                panel=tag,
                depth=k,
                method=ALL[j],
                f1=best[0, k] / n[0],
                entries=len(members),
                tested=len(candidates),
                changed=int(((best[1:, k] - leader[1:]) > 1e-10).sum()),
                draws=len(w) - 1,
            )
        )
    best /= n[:, None]
    require((best >= 0).all() and (best <= 1 + 1e-10).all(), "Word scores outside range")
    return (w, names, best, best), rows


def count_table(rows):
    x = {(v["panel"], v["method"]): v for v in rows}
    require(len(x) == len(rows), "Repeated observation")
    return x


def summarize(tag, parts, local, actions, counts, group_sizes, baseline, scores):
    require(tuple(local) == METHODS, "Missing services")
    entries = local[MAIN]
    groups = [(x["panel"], int(x["article"])) for x in entries]
    require(
        groups == [(p, i) for p in parts for i in range(len(group_sizes[p]))],
        "Wrong article order",
    )
    c = np.array([[r[k] for k in ("n", "n", "n_late", "n_hard")] for r in entries])
    require(
        np.array_equal(c, np.vstack([group_sizes[p] for p in parts])), "Inconsistent denominator"
    )
    n, _, late, hard = c.sum(0).astype(np.int64).tolist()
    require(
        np.allclose(scores[:, ALL.index(FREE)], [t["f1"] for t in local[FREE]], atol=1e-10, rtol=0),
        "Free answer changed",
    )
    for k, rows in local.items():
        check_pair(entries, rows)
        z = summary(rows)
        require(
            all(abs(z[h] - z[h + "_delta"] - baseline[h]) < 1e-10 for h in LABELS)
            and np.allclose(
                scores[:, INDEX], [r["f1"] - r["f1_delta"] for r in rows], atol=1e-10, rtol=0
            ),
            "Different exhaustive reference",
        )
        hist = {j: sum(int(counts[p, k][j]) for p in parts) for j in HIST}
        proposals, tokens = 0, 0
        for p in parts:
            a = actions[p, k]
            bill = [int(counts[p, k][j]) for j in HIST]
            m = int(group_sizes[p][:, 0].sum())
            paid = sum(i * t for i, t in enumerate(bill))
            require(
                a["returning"] == RETURNED[k]
                and m == int(a["n"]) == sum(bill)
                and min(bill) >= 0
                and bill[0] == int(a["stops"])
                and m - bill[0] == int(a["paid"])
                and paid == int(a["reads"])
                and (k not in JOINT or paid == m * TERMS[k] // 16)
                and (
                    k not in JOINT + (FREE,)
                    or int(a["proposals"]) == m + (bill[0] if k in HYBRID else 0)
                ),
                "Incorrect paid or proposal count",
            )
            proposals += int(a["proposals"])
            tokens += int(a["tokens"])
        total = sum(i * hist[j] for i, j in enumerate(HIST))
        require(
            sum(hist.values()) == n
            and total == sum(r["reads"] for r in rows)
            and tokens == sum(r["tokens"] for r in rows),
            "Unbalanced work",
        )
        yield dict(
            panel=tag,
            method=k,
            n=n,
            late_n=late,
            hard_n=hard,
            groups=len(rows),
            **z,
            proposals=proposals,
            proposal_rate=proposals / n,
            total_reads=total,
            total_tokens=tokens,
            **hist,
            eligible=int(k not in HYBRID),
        )


def moves(rows, tag, parts, index):
    keys = {"previous": OLD, "returned": RETURN, "ranked": RANK, "current": MAIN}
    names = ("n", "different", "changed_code", "gains", "losses")
    totals = {}
    for r in group_counts(rows, tag, parts, ("group",), (*names, *keys)):
        for k in names:
            require(0 <= r[k] <= r["n"] and r[k] == int(r[k]), "Invalid count")
            r[k] = int(r[k])
        require(r["gains"] + r["losses"] <= r["n"], "Spurious transition")
        totals[r["group"]] = r
    require(
        set(totals) == {"stop_both", "new_read", "new_stop", "read_both"}, "Missing transitions"
    )
    for k, m in keys.items():
        x = index[tag, m]
        require(
            sum(v["n"] for v in totals.values()) == x["n"]
            and abs(sum(v[k] for v in totals.values()) - x["n"] * x["f1"]) < 1e-8,
            "Unbalanced transitions",
        )
    for m, g in ((OLD, "new_read"), (MAIN, "new_stop")):
        require(
            totals["stop_both"]["n"] + totals[g]["n"] == index[tag, m]["buy0"],
            "Changed number of zero decisions",
        )
    return list(totals.values())


def safety(tag, decision, rivals, summaries, minimum, individual, draws, usable):
    require(draws >= usable >= 1 and type(minimum) is Fraction, "Incomplete comparison")
    for row, rival in zip(decision, rivals, strict=True):
        k = row["method"]
        r = summaries[tag, k]
        reads = Fraction(r["total_reads"], r["n"])
        require(
            row["panel"] == tag == rival["panel"]
            and rival["method"] == k
            and 0 < reads <= 1
            and abs(float(reads) - row["reads"]) < 1e-10,
            "Invalid cost",
        )
        eligible = r["eligible"] and r["proposals"] == r["n"]
        work = eligible and row["worst_work"] <= 1
        robust = usable == draws and row["strong_quality"]
        gain = rival["lo"] > 0
        twice = minimum >= 2 * reads
        passed = work and robust and gain and twice
        yield dict(
            panel=tag,
            method=k,
            n=r["n"],
            expected_draws=draws,
            valid_draws=usable,
            eligible=int(eligible),
            quality=row["quality"],
            robust=int(robust),
            work=int(work),
            fixed=float(minimum),
            separate=float(individual),
            reads=float(reads),
            ratio=float(minimum / reads),
            separate_ratio=float(individual / reads),
            twice=int(twice),
            f1_change=rival["estimate"],
            lo=rival["lo"],
            hi=rival["hi"],
            positive=int(gain),
            passed=int(passed),
        )
