"""Commitment, explicit per-policy purchase masks, and independent comparison views."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .cress_kg import KERNELS, program
from .cress_order import LIMIT, OBJECTIVES, ORDERS, mixture
from .cress_store import PAID
from .guten import check

CAPS = (0, 1, 2, 4, 8, 16, 32)
PRICES = (5, 10, 20, 40, 80, 160, 320)  # units of 1/10000 in mean utility
RAW_ORDERS = ("random", "mass", "plain", "independent", "power")
VIEWS = ("predicted", "clip24", "distinct")
BILL = ("probe", "commit", "spare", "calls", "inputs", "outputs")
SEED = 123626


@dataclass(frozen=True)
class Schedule:
    goal: str
    order: str
    kind: str
    value: int

    @property
    def name(self):
        return f"{self.goal}_{self.order}_{self.kind}_{self.value}"


@dataclass(frozen=True)
class Decision:
    plan: Schedule
    reader: str
    mode: str

    @property
    def name(self):
        return f"{self.plan.name}_{self.reader}_{self.mode}"


def list_plans():
    for goal in OBJECTIVES:
        for rule in ORDERS:
            for k in range(LIMIT + 1):
                yield Schedule(goal, rule, "exact", k)
            for k in CAPS:
                yield Schedule(goal, rule, "cap", k)
            if rule in KERNELS:
                for kind in ("stop", "shuffle"):
                    for t in PRICES:
                        yield Schedule(goal, rule, kind, t)
        yield Schedule(goal, "prior", "all", 0)


class Menu:
    def __init__(self):
        self.plans = tuple(list_plans())
        self.owners = np.array(
            [OBJECTIVES.index(p.goal) * len(ORDERS) + ORDERS.index(p.order) for p in self.plans]
        )
        self.kind = np.asarray([p.kind for p in self.plans])
        self.value = np.array([p.value for p in self.plans])
        self.adapt = np.flatnonzero(self.kind == "stop")
        self.shuffle = np.flatnonzero(self.kind == "shuffle")
        check(
            [(self.owners[j], self.value[j]) for j in self.adapt]
            == [(self.owners[j], self.value[j]) for j in self.shuffle]
        )
        self.adaptive = self.owners[self.adapt]
        self.threshold = self.value[self.adapt] / 10000.0
        self.exact = self.kind == "exact"
        self.full = self.kind == "all"
        plans = []
        owners = []
        columns = []
        for i, p in enumerate(self.plans):
            multi = p.order in RAW_ORDERS or (p.kind == "all" and p.goal == "answer")
            for j, reader in enumerate(VIEWS if multi else VIEWS[:1]):
                owners.append(i)
                columns.append(OBJECTIVES.index(p.goal) if j == 0 else len(OBJECTIVES) + j - 1)
                plans.extend(Decision(p, reader, mode) for mode in ("nested", "free"))
        self.choices = tuple(plans)
        self.refs = np.asarray(owners)
        self.columns = np.asarray(columns)
        self.names = tuple(c.name for c in plans)
        check(len(set(self.names)) == len(self.names) == 2 * len(self.refs))


@lru_cache(maxsize=1)
def menu():
    return Menu()


def shuffled(book, n):
    check(n > 1)
    order = np.random.default_rng([SEED, int(book)]).permutation(n)
    perm = np.empty(n, "i")
    perm[order] = np.roll(order, 1)
    check(np.all(perm != np.arange(n)) and np.array_equal(np.sort(perm), np.arange(n)))
    return perm


def adaptive(gains):
    m = menu()
    v = gains[m.adaptive]
    stop = v <= m.threshold[:, None]
    check((v >= 0).all() and np.isfinite(v).all())
    return np.where(stop.any(1), stop.argmax(1), v.shape[1])


@dataclass(frozen=True)
class Costs:
    paid: np.ndarray
    inputs: np.ndarray
    counts: np.ndarray


def purchase(q, sequence, paths, own, donor):
    m = menu()
    n = len(q.inputs)
    steps = min(n, LIMIT)
    check(sequence.shape == (len(OBJECTIVES) * len(ORDERS), steps))
    check(paths.shape == (*sequence.shape[:1], steps + 1, 3))
    check((sequence >= 0).all() and (sequence < n).all())
    t = np.minimum(m.value, steps)
    t[m.adapt] = own
    t[m.shuffle] = np.minimum(donor, steps)
    t[m.full] = steps
    check((t >= 0).all() and (t <= steps).all())
    position = np.full((len(sequence), n), steps, dtype="i2")
    position[np.arange(len(sequence))[:, None], sequence] = np.arange(steps)
    paid = position[m.owners] < t[:, None]
    check(np.array_equal(paid.sum(1), t))
    chosen = paths[m.owners, t]
    check((chosen >= 0).all() and (chosen < len(q.groups)).all())
    rows = np.arange(len(t))
    paid[rows[:, None], q.groups[chosen]] = True
    commit = paid.sum(1) - t
    check(np.all((commit >= 0) & (commit <= 3)))
    mass = np.bincount(q.groups[(q.index + q.starts).ravel()], minlength=n)
    order = np.argsort(-mass, kind="stable")
    add = np.maximum(0, np.minimum(n, t + 3) - t - commit)
    fill = np.flatnonzero(m.exact & (add > 0))
    gaps = np.ix_(fill, order)
    paid[gaps] |= (~paid[gaps]).cumsum(1) <= add[fill, None]
    paid[m.full] = True
    amount = paid.sum(1)
    spare = amount - t - commit
    check(np.all(amount[m.exact] == np.minimum(t[m.exact] + 3, n)))
    check((spare >= 0).all() and not spare[~(m.exact | m.full)].any())
    # All-prompt methods make no exploration/commitment distinction.
    t[m.full] = n
    commit[m.full] = 0
    spare[m.full] = 0
    check(np.all(paid[rows[:, None], q.groups[chosen]]))
    return Costs(paid, paid @ q.inputs.astype("i8"), np.column_stack([t, commit, spare, amount]))


def final_scores(observed):
    post = observed.post
    raw = observed.measurements
    return np.vstack(
        [
            *(post @ mixture(k)[0] for k in OBJECTIVES),
            np.minimum(raw[:, PAID.index("answer")], 24),
            raw[:, PAID.index("unique_answer")],
        ]
    )


def pick(q, paid, scores):
    """Each row may use exactly its purchased views. No across-row reductions."""
    mask = paid[:, q.groups]
    table = np.where(mask, scores, -np.inf)
    check((np.isfinite(table) == mask).all())
    graph = program(q.edges)
    legal = np.array([graph.profile(row)[0] for row in table], dtype="i2")
    free = np.column_stack(
        [
            v.argmax(1) + i
            for v, i in zip(np.split(table, q.starts[1:], axis=1), q.starts, strict=True)
        ]
    )
    choice = np.stack([legal, free], axis=1)
    check((choice >= 0).all() and mask[np.arange(len(mask))[:, None, None], choice].all())
    return (choice - q.starts).reshape(-1, 3).astype("i2")


def execute(q, archive, cost):
    m = menu()
    check(cost.paid.shape == (len(m.plans), len(q.inputs)))
    # Output lengths enter only the bill, downstream of every purchase.
    _, first = np.unique(q.groups, return_index=True)
    lengths = archive.measurements[first, 0].astype("i8")
    check(np.array_equal(lengths[q.groups], archive.measurements[:, 0]))
    bills = np.column_stack([cost.counts, cost.inputs, cost.paid @ lengths])
    scores = final_scores(archive)
    outcome = pick(q, cost.paid[m.refs], scores[m.columns])
    check(outcome.shape == (len(m.names), 3) and np.all(outcome >= 0))
    for j, e in enumerate(q.edges):
        check(e[outcome[::2, j], outcome[::2, j + 1]].all())
    check(not (bills < 0).any() and np.all(bills < 2**31))
    return outcome, bills.astype("i4")


def blocks(data):
    n = data["size"]
    b = np.r_[0, np.cumsum(n)]
    check(np.all((n > 0) & (n <= LIMIT)) and data["path"].shape[2] == b[-1] + len(n))
    for i, (lft, rgt) in enumerate(zip(b, b[1:], strict=False)):
        seq = data["order"][:, :, lft:rgt].reshape(-1, n[i])
        gains = data["gain"][:, :, lft:rgt].reshape(-1, n[i])
        path = data["path"][:, :, lft + i : rgt + i + 1].reshape(-1, n[i] + 1, 3)
        check(len(seq) == len(OBJECTIVES) * len(ORDERS) and gains.shape == seq.shape)
        yield seq, gains, path


def exposures(book, records, data):
    sizes = data["size"]
    check(len(sizes) == len(records))
    chunks = list(blocks(data))
    perm = shuffled(book, len(records))
    count = [adaptive(v) for _, v, _ in chunks]
    for i, ((q, archive), (sequence, _, paths)) in enumerate(zip(records, chunks, strict=True)):
        cost = purchase(q, sequence, paths, count[i], count[perm[i]])
        yield q, archive, cost
