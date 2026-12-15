"""Verify every distinct service policy on a development panel against its exact transcript."""

import numpy as np

from src.audit_run import sample
from src.finite_audit import plan, prefix

from .continue_causal import execute
from .continue_fit import DEV, OFFERS, ORDERS, ordered
from .continue_menu import records
from .witness_data import read
from .witness_orders import required, target


def check(c, key, goal, step, rule, seed, split="all"):
    seen = np.zeros(c.shape, "i")

    def buy(i, j):
        np.add.at(seen, (i, j), 1)
        return c.raw[i, j, :5]

    y = execute(c.a, buy, goal, key, rule, seed, split)
    np.testing.assert_array_equal(y.mask, seen)
    unit = sample(rule, np.random.default_rng(seed))
    last = required(step, target(c, goal))
    cut = prefix(last[unit], rule.allowed)
    mask = (step <= cut) | unit[:, None]
    np.testing.assert_array_equal(y.mask, mask, err_msg=key)
    np.testing.assert_array_equal(y.choice, np.where(mask, c.score, -np.inf).argmax(1))
    return y


def demo():
    split = DEV[0]
    c = read(split)
    take = np.arange(227)
    c = type(c)(
        split,
        {k: v[take] for k, v in c.a.items()},
        c.raw[take],
        c.idx[take],
        c.score[take],
        c.path[take],
    )
    for order in ORDERS:
        trajectory = ordered(c, split, order)
        for goal in OFFERS:
            count = 0
            for ix, p in enumerate(records(c, order, goal, trajectory)):
                if not p.eligible:
                    continue
                rule = plan(len(c.raw), 19, ix % 4)
                check(c, p.key, goal, p.schedule(trajectory), rule, 80193 + ix, split)
                count += 1
            print(order, goal, count, flush=True)


if __name__ == "__main__":
    demo()
