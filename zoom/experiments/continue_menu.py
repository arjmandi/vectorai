"""Train history trees on the same trajectories. Enumerate fixed and learned stopping controls."""

from dataclasses import dataclass

import numpy as np
from catboost import CatBoostClassifier
from safetensors.numpy import load_file
from scipy.special import expit

from src.audit_policy import steps
from src.finite_audit import plan
from src.stop_bins import Tree, fit
from src.stop_infer import Net
from src.stop_path import heuristics

from .continue_fit import EPOCHS, FORESTS, MODES, ORDERS, ROOT, SEED, examples, name, ordered
from .witness_data import DEV, read, table, write_npz
from .witness_orders import expectation, target

WIDTH = (2, 4, 8)


def tree_path(split, order, goal, w):
    return ROOT / f"{split}_{order}_{goal}_bins_{w}.npz"


def trees(split, order):
    x, y = examples(split, order)
    for goal in y:
        for w in WIDTH:
            t = fit(x, y[goal]["next"], w)
            p = tree_path(split, order, goal, w)
            write_npz(p, **vars(t))
            assert np.array_equal(t.parent, restore(split, order, goal, w).parent)


def restore(split, order, goal, w):
    return Tree(**table(tree_path(split, order, goal, w)))


def net(split, order, goal, kind, epoch, seed):
    state = load_file(str(name(split, order, goal, kind, epoch, seed)))
    return Net.from_state(kind, state)


def forest(split, order, goal, kind):
    return CatBoostClassifier().load_model(str(name(split, order, goal, kind)))


def boost(est, x):
    y = est.predict(x.reshape(-1, x.shape[-1]), prediction_type="RawFormulaVal", thread_count=2)
    return expit(y).reshape(x.shape[:-1])


@dataclass
class Proposal:
    title: str
    family: str
    order: str
    signal: np.ndarray
    fallback: float = 0.0
    eligible: bool = True

    @property
    def key(self):
        return self.order + "__" + self.title

    def schedule(self, trajectory):
        v = np.minimum.accumulate(self.signal, axis=1)
        return steps(
            trajectory.order, np.column_stack([np.ones(len(v)), v]), 1, self.title == "flat"
        )


def records(c, order, goal, t):
    split = c.task if c.task in DEV else "all"
    x = t.x
    yield Proposal("flat", "flat", order, np.ones(x.shape[:2]))
    yield Proposal("original", "simple", order, t.offer[:, 1:])
    for tag, v in heuristics(x).items():
        yield Proposal(tag, "simple", order, v)
    for w in WIDTH:
        h = restore(split, order, goal, w)
        complete, risk = h.predict(x)
        for tag, v in complete.items():
            yield Proposal("bins_" + str(w) + "_" + tag, "tree", order, v, risk.mean())
    for tag in FORESTS:
        m = forest(split, order, goal, tag)
        yield Proposal("boost_" + tag, "boost", order, boost(m, x))
    for mode in MODES:
        group = "field" if "_" in mode else "network"
        for epoch in EPOCHS:
            result = []
            for seed in SEED:
                label = f"net_{epoch}_{mode}"
                f = net(split, order, goal, mode, epoch, seed)
                prob = f.evaluate(x)
                result.append(prob)
                yield Proposal(label + "_" + str(seed), group, order, prob, eligible=False)
            yield Proposal(label, group, order, np.mean(result, 0))


def score(c, order, goal, t):
    expected = target(c, goal)
    n, m = c.shape
    quota = plan(n, n // 100)
    for p in records(c, order, goal, t):
        step = p.schedule(t)
        info = expectation(c, step, expected, quota)
        yield dict(
            task=c.task,
            order=order,
            goal=goal,
            n=n,
            method=p.key,
            family=p.family,
            eligible=p.eligible,
            unseen=p.fallback,
            **info,
        )


def run(task):
    if task not in DEV:
        raise ValueError("Check held-out fold")
    c = read(task)
    for order in ORDERS:
        t = ordered(c, task, order)
        for goal in ("point", "arc"):
            yield from score(c, order, goal, t)
            print(task, order, goal, flush=True)
