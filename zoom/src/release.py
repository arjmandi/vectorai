"""Causal concurrency for the one-read queue. Higher ranks, then smaller question IDs."""

from dataclasses import dataclass
from time import perf_counter as clock

import numpy as np

from .beacon import require
from .beacon_field import POWERS, SIZE
from .capacity import output, to_odds
from .fusion import Decision
from .overtake import chance, strength
from .tilt import weights
from .trail import history
from .verdict_policy import Answer


def optimistic(p, missing, paid, cap, first, positive):
    """The next address is known. Optimistically erase its mass and relax future harm to zero."""
    n = len(p)
    i = np.arange(n)
    require(
        p.shape == paid.shape == positive.shape == (n, 8)
        and first.shape == cap.shape == missing.shape == (n,)
        and np.all(p > 0)
        and np.all(paid >= 0)
        and np.all(positive >= 0)
        and np.all(missing >= 0)
        and np.isfinite(positive).all()
        and np.isfinite(cap).all()
        and np.all(paid[i, first] == 0),
        "Invalid state of a live chain",
    )
    remains = paid == 0
    remains[i, first] = False
    priority = np.full_like(p, -np.inf, dtype=np.float64)
    priority[:, 0] = cap
    ordering = np.argsort(np.where(remains, -positive, np.inf), axis=1, kind="stable")
    known = paid.cumsum(1)[:, -1]
    pending = p * remains
    for stage in range(1, 8):
        j = ordering[:, stage - 1]
        ok = remains[i, j]
        if not ok.any():
            break
        denom = (missing + pending.cumsum(1)[:, -1]) + known
        trial = positive[i, j] / np.where(ok, denom, 1)
        priority[:, stage] = np.where(ok, np.minimum(priority[:, stage - 1], trial), -np.inf)
        pending[i, j] = 0.0
    return priority


def guaranteed(matrix, left):
    """Count attainable heads among the first B optimistic positions, with stable ties."""
    n = len(matrix)
    require(
        matrix.shape == (n, 8) and 0 < left <= n and np.all(matrix[:, 1:] <= matrix[:, :-1]),
        "Invalid priority caps or budget",
    )
    ranks = matrix.ravel()
    cut = np.partition(ranks, len(ranks) - left)[len(ranks) - left]
    high = ranks > cut
    missing = left - int(high.sum())
    filled = np.nonzero(ranks == cut)[0][missing - 1]
    first = matrix[:, 0]
    choose = (first > cut) | ((first == cut) & (8 * np.arange(n) <= filled))
    return np.flatnonzero(choose), cut


def bound(base, group, w, bonus, paid, score, cap, choice):
    best = score.argmax(1)
    threshold = score[np.arange(len(group)), best, None]
    earlier = np.arange(8) < best[:, None]
    rate = chance(base.scores[0], base.prior[group], bonus[group], threshold, earlier)
    p = base.p[group]
    return optimistic(p, base.missing[group], paid, cap, choice, p * w[group] * rate)


def initial(base, w, first, choice):
    n = base.n
    return optimistic(base.p, base.missing, np.zeros((n, 8)), first, choice, base.p * w)


STUDIES = {
    "length": (0, 1, 0),
    "bound": (0, 1, 0),
    "geometric": (2, 5, 0),
    "third": (1, 3, 0),
    "half": (1, 2, 0),
    "geometric8": (2, 5, 8),
    "half8": (1, 2, 8),
    "even8": (0, 1, 8),
    "all": (0, 1, 1),
}


def pace(mode, left, completed):
    num, den, rounds = STUDIES[mode]
    guess = (left * num + den - 1) // den
    if rounds:
        remain = rounds - completed
        require(remain > 0, "Round limit exceeded")
        guess = max(guess, (left + remain - 1) // remain)
    require(0 < guess <= left, "Invalid pace")
    return guess


def allocate(matrix, limit):
    """Stable top-B event counts with question-major, depth-minor ties."""
    flat = matrix.ravel()
    require(
        matrix.shape[1:] == (8,)
        and 0 < limit <= len(matrix)
        and np.all(matrix[:, 1:] <= matrix[:, :-1]),
        "Invalid chains",
    )
    cut = np.partition(flat, len(flat) - limit)[len(flat) - limit]
    high = flat > cut
    require(cut > 0, "Nonpositive selection")
    tail = limit - int(high.sum())
    selected = high.copy()
    selected[np.flatnonzero(flat == cut)[:tail]] = True
    count = selected.reshape(-1, 8).sum(1)
    require(
        np.array_equal(selected.reshape(-1, 8), np.arange(8) < count[:, None]),
        "Infeasible purchase",
    )
    return count


def certificate(acquired, rank, length, limit, upper=True):
    """Bound displacements using the next visible heads and the order on each chain."""
    n = len(rank)
    require(
        acquired.shape == (n, 8)
        and length.shape == (n,)
        and int(length.sum()) >= limit
        and np.array_equal(np.isfinite(acquired), np.arange(8) < length[:, None])
        and np.isfinite(rank).all(),
        "Missing paid rank",
    )
    possible = acquired.copy()
    i = np.flatnonzero(length < 8)
    possible[i, length[i]] = rank[i]
    count = allocate(possible, limit)
    repair = np.flatnonzero(count > length)
    require(
        np.array_equal(count[repair] - length[repair], np.ones(len(repair), int)), "Unseen suffix"
    )
    high = 0
    if upper and len(repair):
        all_heads = np.where(np.arange(8) < length[:, None], acquired, rank[:, None])
        high = int(np.maximum(0, allocate(all_heads, limit) - length).sum())
        require(high >= len(repair), "Wrong displacement bound")
    return count, repair, high


@dataclass
class Delivery:
    early: Answer
    final: Answer
    charged: Decision
    lower: int
    upper: int
    max_extra: int
    rounds: list
    initial: int
    serving: float
    confirming: float
    finishing: float


def execute(base, request, pointer, first, limit, mode="bound", inspect=None):
    """One direct delivery and, if necessary, a separately metered exact correction."""
    start = clock()
    n = base.n
    require(
        0 < limit <= n
        and pointer.shape == first.shape == (n,)
        and np.array_equal(pointer, base.p.argmax(1))
        and (first > 0).all()
        and np.isfinite(first).all()
        and mode in STUDIES,
        "Bad service",
    )
    w = weights(base.locator, 2, 8)
    bonus = 2 * np.log(w)
    choice = (base.p * w).argmax(1)
    rank = first.copy()
    mask = np.zeros(n, np.uint8)
    trace = np.zeros(n, np.uint32)
    billed = np.zeros(n)
    paid = np.zeros((n, 8))
    score = np.full((n, 8), -np.inf)
    marks = np.full((n, 8), np.nan)
    odds = np.full((n, 8), np.nan)
    acquired = np.full((n, 8), -np.inf)
    limits = initial(base, w, first, choice) if mode == "bound" else None
    left = limit
    log = []
    early = None
    while True:
        if left:
            live = np.flatnonzero((mask != 255) & (rank > 0))
            require(len(live) >= left, "Not enough positive heads")
            high = rank[live]
            if mode == "bound":
                safe, cut = guaranteed(limits[live], left)
                i = live[safe]
            elif mode == "length":
                order = live[np.argsort(-high, kind="stable")]
                width = 8 - SIZE[mask[order]].astype(np.int64)
                i = np.sort(order[(np.cumsum(width) - width) < left])
                cut = rank[i].min()
            else:
                count = pace(mode, left, len(log))
                i = np.sort(live[np.argsort(-high, kind="stable")[:count]])
                cut = 0.0
            require(0 < len(i) <= left, "Stalled or invalid release")
        else:
            if early is None:
                act = Decision(mask.copy(), trace.copy(), billed.copy())
                early = output(base, act, pointer, marks, odds, w, ("protected",))["protected"]
                served = clock()
                initial_rounds = len(log)
                count, i, upper = certificate(acquired, rank, SIZE[mask].astype(int), limit)
                lower = len(i)
                cohort = i
                max_extra = int((8 - SIZE[mask[cohort]].astype(int)).sum())
                require(
                    max_extra <= 7 * lower and (SIZE[mask[cohort]] > 0).all(), "Unopened correction"
                )
                require(not lower or mode not in ("length", "bound"), "Uncertified exact mode")
                checked = clock()
            else:
                count, i, _ = certificate(acquired, rank, SIZE[mask].astype(int), limit, False)
            require(np.isin(i, cohort).all(), "Correction outside initial set")
            cohort = i
            if not len(i):
                break
            require(len(log) < initial_rounds + 7, "Too many correction rounds")
            cut = 0.0
        j = choice[i]
        if inspect is not None:
            inspect(i, j, rank, mask, limits)
        packet = request(i, j)
        require(
            packet.shape == (len(i), 7)
            and np.isfinite(packet).all()
            and np.array_equal(packet[:, 6], base.cost[i, j])
            and not (mask[i] & POWERS[j]).any(),
            "Invalid address or unpriced reply",
        )
        log.append(
            dict(
                step=len(log) + 1,
                left=left,
                count=len(i),
                correction=int(not left),
                threshold=rank[i].min(),
                bound=cut,
            )
        )
        acquired[i, SIZE[mask[i]]] = rank[i]
        trace[i] |= (j.astype(np.uint32) + 1) << (4 * SIZE[mask[i]].astype(np.uint32))
        mask[i] |= POWERS[j].astype(np.uint8)
        billed[i] += packet[:, 6]
        if left:
            left -= len(i)
        marks[i, j] = base.prior[i, j] + 1.5 * strength(packet)
        odds[i, j] = to_odds(base.x.weak.after(i, j, packet))
        score[i, j] = marks[i, j] + bonus[i, j]
        still = mask[i] != 255
        if not still.any():
            continue
        a, b = i[still], j[still]
        q = base.x.after(a, b, packet[still])
        require(np.all((q > 0) & (q < 1)), "Bad posterior")
        paid[a, b] = (1 - base.p[a, b]) * q / (1 - q)
        bid = base.bids("trade", a, w, paid[a], None, score[a], bonus)
        choice[a] = bid.argmax(1)
        rank[a] = np.minimum(rank[a], bid.max(1))
        if mode == "bound":
            limits[a] = bound(base, a, w, bonus, paid[a], score[a], rank[a], choice[a])
    charged = Decision(mask, trace, billed)
    require(lower <= int(SIZE[mask].sum()) - limit <= max_extra, "Wrong correction budget")
    require(
        SIZE[early.act.mask].sum() == limit
        and (count <= SIZE[mask]).all()
        and count.sum() == limit,
        "Wrong logical work",
    )
    if len(log) == initial_rounds:
        final = early
    else:
        take = np.arange(8) < count[:, None]
        h = history(trace)
        use = np.where(take, h + 1, 0).astype(np.uint32)
        new_trace = np.bitwise_or.reduce(use << (4 * np.arange(8, dtype=np.uint32)), axis=1)
        new_mask = np.bitwise_or.reduce(np.where(take, POWERS[np.maximum(0, h)], 0), axis=1).astype(
            np.uint8
        )
        keep = (new_mask[:, None] & POWERS) > 0
        new_act = Decision(new_mask, new_trace, (base.cost * keep).sum(1))
        final = output(
            base,
            new_act,
            pointer,
            np.where(keep, marks, np.nan),
            np.where(keep, odds, np.nan),
            w,
            ("protected",),
        )["protected"]
    return Delivery(
        early,
        final,
        charged,
        lower,
        upper,
        max_extra,
        log,
        initial_rounds,
        served - start,
        checked - served,
        clock() - checked,
    )
