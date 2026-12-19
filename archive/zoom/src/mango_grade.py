"""Grade the exact answer returned. Full denominators and hard cases remain fixed."""

from collections import defaultdict

import numpy as np

from .guten import check
from .mango import MODES
from .mango_replay import DESIGN, N_FIXED, PRIMARY_ID, REFERENCE, plan, quoted
from .pear_budget import mixture

QUALITY = ("f1", "source", "late", "hard")
FIELDS = (
    *QUALITY,
    "exact",
    "supported",
    "reads",
    "token_layers",
    "attention_pairs",
    "stops",
    "multiple",
)
ROLES = ("primary", "solve", "step", "direct", "overall")
EPS = 1e-12


def detail(i):
    kind, mode, origin, tag, exp, bill, reader = DESIGN[i]
    return dict(
        index=i,
        kind=kind,
        mode=mode,
        origin=origin,
        answer=tag,
        power=exp,
        eighths=bill,
        reader=reader,
    )


def score_rows(tape, d, job, q, assess):
    n = len(q)
    correct = np.empty(tape.ranks.shape, bool)
    f = np.empty(tape.ranks.shape, "d")
    exact = np.empty(tape.ranks.shape, bool)
    for i in range(n):
        pos = tape.positions[:, i]
        rank = tape.ranks[:, i]
        docs = d["ids"][i, rank]
        correct[:, i] = docs == job.labels[q[i]]
        choices = np.column_stack([docs, pos])
        distinct, take = np.unique(choices, axis=0, return_inverse=True)
        ans = []
        for k, a, b in distinct:
            left, right = quoted(job.docs, k, a, b)
            text = job.docs[k][left:right]
            check(bool(text) and text == text.strip())
            ans.append(assess(text, job.refs[q[i]]))
        result = np.array(ans)[take]
        exact[:, i] = result[:, 0]
        f[:, i] = result[:, 1]
    check((f >= 0).all() and (f <= 1).all())
    return f, correct, exact


def aggregate(d, work, tape, scores, group, cluster, selected=None):
    f, correct, exact = scores
    n = len(cluster)
    j = np.arange(n)
    count = int(cluster.max()) + 1
    late = group["late"]
    hard = group["hard"]
    limits = np.stack(
        [np.bincount(cluster[ok], minlength=count) for ok in (np.ones(n, bool), late, hard)], axis=1
    )
    check(count == 48 and (limits.sum(0) > 0).all() and limits[:, 0].sum() == n)
    size = len(DESIGN)
    arr = np.zeros((size, count, len(FIELDS)), "d")

    def tally(i, shuffle=False):
        z, r = plan(i, work, shuffle)
        y = f[z, j]
        src = correct[z, j]
        price = tape.bill[z, j]
        fields = (
            y,
            src,
            y * late,
            y * hard,
            exact[z, j],
            y * src,
            r,
            price[:, 0],
            price[:, 1],
            r == 0,
            r > 1,
        )
        return np.stack([np.bincount(cluster, weights=v, minlength=count) for v in fields], axis=1)

    for i in range(size):
        arr[i] = tally(i)
    check((arr[:, :, 6].sum(1) == np.array([n * t[5] // 8 for t in DESIGN])).all())
    which = choose(limits, arr) if selected is None else selected
    random = np.stack([tally(i, True) for i in which])
    check(np.array_equal(random[:, :, 6].sum(1), arr[which, :, 6].sum(1)))
    return dict(limit=limits, values=arr, selected=np.asarray(which, "i"), random=random)


def denominators(limits):
    n, late, hard = limits.sum(0)
    return np.array([n, n, late, hard, n, n, n, 1, 1, 1, 1], "d")


def choose(limits, arr):
    quality = arr[:, :, :4].sum(1) / denominators(limits)[:4]
    gap = np.maximum(0, (quality[REFERENCE] - 0.01 - quality).max(1))
    result = [PRIMARY_ID]
    by = defaultdict(list)
    for i in range(N_FIXED, len(DESIGN)):
        key = (0 if gap[i] <= EPS else gap[i], DESIGN[i][5], -quality[i, 0], i)
        by[DESIGN[i][1]].append(key)
        by["overall"].append(key)
    for k in (*MODES, "overall"):
        result.append(min(by[k])[-1])
    return np.array(result, "i")


def metrics(d):
    arr = d["values"]
    indices = d["selected"]
    check(arr.shape == (len(DESIGN), 48, len(FIELDS)))
    check(indices.shape == (len(ROLES),) and indices[0] == PRIMARY_ID)
    check((indices >= N_FIXED).all() and d["random"].shape == (len(ROLES), 48, len(FIELDS)))
    counts = denominators(d["limit"])
    result = arr.sum(1) / counts
    controls = d["random"].sum(1) / counts
    check((result[:, :6] >= 0).all() and (result[:, :6] <= 1 + EPS).all())
    check((result[:N_FIXED, 6] == np.array([t[5] / 8 for t in DESIGN[:N_FIXED]])).all())
    return result, controls


def summary(stage, d):
    scores, shuffled = metrics(d)
    n, late, hard = map(int, d["limit"].sum(0))

    def record(role, i, v):
        short = max(0.0, max(scores[REFERENCE, :4] - v[:4]))
        return dict(
            stage=stage,
            role=role,
            **detail(int(i)),
            n=n,
            late_n=late,
            hard_n=hard,
            **dict(zip(FIELDS, v, strict=True)),
            deficit=short,
            strict=int(short <= EPS),
            tol=int(short <= 0.01 + EPS),
        )

    selected = [record(role, i, scores[i]) for role, i in zip(ROLES, d["selected"], strict=True)]
    selected += [
        record("shuffle_" + role, i, v)
        for role, i, v in zip(ROLES, d["selected"], shuffled, strict=True)
    ]
    selected.append(record("reference", REFERENCE, scores[REFERENCE]))
    for k in range(9):
        ok = np.flatnonzero(scores[:N_FIXED, 6] == k)
        i = ok[np.argmax(scores[ok, 0])]
        selected.append(record("depth" + str(k), i, scores[i]))
    for tol in (0.0, 0.01):
        ok = np.flatnonzero((scores[REFERENCE, :4] - tol - scores[:, :4]).max(1) <= EPS)
        fixed = ok[ok < N_FIXED]
        i = min(fixed, key=lambda j: (scores[j, 6], -scores[j, 0], j))
        selected.append(record("cheapest_fixed" + str(int(tol * 100)), i, scores[i]))
        hits = ok[ok >= N_FIXED]
        if len(hits):
            i = min(hits, key=lambda j: (scores[j, 6], -scores[j, 0], j))
            selected.append(record("retrospective" + str(int(tol * 100)), i, scores[i]))
    return selected


def frontier(stage, d):
    scores, _ = metrics(d)
    rows = []
    for tol in (0.0, 0.01):
        quality = scores[:N_FIXED, :4]
        bill = scores[:N_FIXED, 6]
        floor = scores[REFERENCE, :4] - tol
        # The existing certificate expects positive prices. A common shift of
        # one translates both LP optima by exactly one since weights sum to one.
        result = mixture(quality, bill + 1, floor)
        check(result.feasible and abs(result.lower - result.upper) < 1e-7)
        active = np.flatnonzero(result.weight > 0)
        check(np.all(result.weight @ quality + 2e-8 >= floor))
        for i in active:
            rows.append(
                dict(
                    stage=stage,
                    tolerance=tol,
                    fixed=N_FIXED,
                    components=len(active),
                    lower=result.lower - 1,
                    upper=result.upper - 1,
                    **detail(int(i)),
                    share=result.weight[i],
                    **dict(zip(QUALITY, result.mean, strict=True)),
                    **{"dual_" + k: v for k, v in zip(QUALITY, result.multiplier, strict=True)},
                )
            )
    return rows
