"""Verify every wave against a serial queue and every certificate against the realized path."""

import sys
from dataclasses import dataclass

import numpy as np

from src import cherry, lychee, mango, mint, mint_rules, papaya_order, quince
from src.amaranth import STRATEGIES, Dispatch, Reply
from src.guava import literal
from src.guten import check
from src.mango_replay import paid
from src.nectarine import ENTRY, routes
from src.sumac_data import table
from src.velocity_store import check_seals

from .cherry_fit import reopen
from .common import write
from .papaya_path import system


class Purchases:
    def __init__(self, packets):
        self.packets = packets
        self.open = np.zeros(packets.peak.shape, bool)

    def __call__(self, i, j):
        check(len(np.unique(i)) == len(i) and not self.open[i, j].any())
        self.open[i, j] = True
        x = self.packets
        return Reply(x.raw[i, j], x.peak[i, j], x.nonempty[i, j])


@dataclass
class Study:
    reader: object
    offers: np.ndarray
    depth: np.ndarray
    order: np.ndarray
    wins: np.ndarray
    packets: object
    posterior: np.ndarray
    leader: np.ndarray
    words: np.ndarray
    nonempty: np.ndarray
    decisions: np.ndarray

    @classmethod
    def load(cls, stage):
        m, _, h, s, r = routes()[3]
        check((m, h, s, r) == (0, 0, 1.0, 0.25))
        opening = reopen(stage)["bid"][cherry.NAMES.index(cherry.MAIN)]
        prices, depth = lychee.bids(opening, lychee.reopen(stage)["later"][h], s, r)
        order = papaya_order.reopen(stage)
        q = quince.reopen(stage)
        reader, _ = system(stage, q)
        data = mint.reopen(stage)
        true = mint_rules.reopen(stage)[3, :, ENTRY].copy()
        x = mango.reopen(stage)
        raw = paid(stage, x)[0][0]
        diagonal = np.diagonal(data["agreement"][0], axis1=1, axis2=2)
        check(
            np.isin(diagonal, [0, 1]).all() and np.array_equal(data["leader"], reader.p.argmax(1))
        )
        packet = Reply(raw, data["reliability"][0, :, :, 1], diagonal > 0)
        return cls(
            reader,
            prices,
            depth,
            order["order"][h],
            order["win"][h],
            packet,
            data["posterior"][0, 0],
            data["leader"],
            data["qoverlap"][0, 0],
            data["nonempty"][:, 0, 0],
            true,
        )

    def serial(self, budget):
        n = len(self.offers)
        trace = literal(self.offers, self.depth, np.ones(n, int), budget)
        check(len(trace) == budget)
        depth = np.bincount([x[0] for x in trace], minlength=n)
        use = np.arange(8) < depth[:, None]
        seen = np.argsort(self.order, axis=1) < depth[:, None]
        i = np.arange(n)
        winner = self.wins[i, np.maximum(0, depth - 1)]
        choice = np.where(depth, self.decisions[np.maximum(0, depth - 1), i], 8)
        return depth, use, seen, winner, choice

    def audit(self, engine):
        prefix = np.minimum.accumulate(self.offers, axis=1)
        total = realized = 0
        for i, k, cells in engine.history:
            check(np.array_equal(cells[:, 0], prefix[i, k]))
            j = k[:, None] + np.arange(8)
            eligible = j < self.depth[i, None]
            actual = prefix[i[:, None], np.minimum(7, j)]
            check((actual[eligible] <= cells[eligible]).all())
            total += len(i)
            realized += int(eligible.sum())
        return int(total), int(realized)

    def replay(self, stage, budget, method, ref):
        token = Purchases(self.packets)
        engine = Dispatch(self.reader, self.offers[:, 0], method, True).run(token, budget)
        decision = engine.deliver(self.words, self.nonempty)
        depth, use, seen, winner, choice = ref
        check(np.array_equal(seen, token.open) and np.array_equal(engine.depth, depth))
        check(np.array_equal(engine.order, np.where(use, self.order.astype(int), -1)))
        check(np.array_equal(engine.price, np.where(use, self.offers, 0)))
        check(np.isfinite(engine.raw[seen]).all() and np.isnan(engine.raw[~seen]).all())
        check(np.array_equal(engine.raw[seen], self.packets.raw[seen]))
        check(np.array_equal(engine.posterior[seen], self.posterior[seen]))
        check(np.isnan(engine.posterior[~seen]).all())
        check(np.array_equal(winner[depth > 0], engine.score[depth > 0].argmax(1)))
        check(np.array_equal(decision, choice))
        source = np.where(decision == 8, self.leader, decision)
        check(np.array_equal(source, np.where(choice == 8, self.leader, choice)))
        count, actual = self.audit(engine)
        sizes = np.array(engine.sizes, int)
        check(sizes.sum() == budget and np.all(sizes > 0))
        key = dict(stage=stage, allowance=budget, method=method)
        summary = dict(
            **key,
            n=len(depth),
            rounds=len(sizes),
            first=int(sizes[0]),
            first_two=int(sizes[:2].sum()),
            maximum=int(sizes.max()),
            single=int((sizes == 1).sum()),
            small_rounds=int((sizes < 16).sum()),
            small_calls=int(sizes[sizes < 16].sum()),
            half=int(np.searchsorted(sizes.cumsum(), budget / 2) + 1),
            pct90=int(np.searchsorted(sizes.cumsum(), 0.90 * budget) + 1),
            pct99=int(np.searchsorted(sizes.cumsum(), 0.99 * budget) + 1),
            opened=int((depth > 0).sum()),
            extra=int(np.maximum(depth - 1, 0).sum()),
            maximum_depth=int(depth.max()),
            compact=int((decision == 8).sum()),
            profiles=count,
            checked=actual,
            violations=0,
            changed=0,
        )
        steps = [
            dict(**key, round=k + 1, calls=int(v), remaining=int(budget - used))
            for k, (v, used) in enumerate(zip(sizes, sizes.cumsum(), strict=True))
        ]
        return summary, steps


def run(stage, action):
    check(stage in ("tune", "check") and action in ("export", "verify"))
    uid = stage.upper()
    check_seals(
        "AMARANTH-PLAN",
        "AMARANTH-CORE",
        "AMARANTH-CODE",
        "CHERRY-CORE",
        "CHERRY-FIT-CODE",
        "CHERRY-" + uid + "-GRADED",
        "LYCHEE-CORE",
        "GUAVA-CORE",
        "PAPAYA-PATH-CODE",
        "PAPAYA-ORDER-CODE",
        "MINT-CORE",
        "MINT-RULES-CORE",
        "MANGO-GRADE-CODE",
        "QUINCE-CORE",
        "RESCUE-SELECT",
        "RESCUE-FIT",
        "OVERTAKE-SELECT-CODE",
    )
    if action == "verify":
        check_seals("AMARANTH-" + uid + "-ROUNDS")
    study = Study.load(stage)
    results, waves = [], []
    for budget in cherry.BUDGET:
        ref = study.serial(budget)
        for method in STRATEGIES:
            summary, steps = study.replay(stage, budget, method, ref)
            results.append(summary)
            waves.extend(steps)
            print(
                stage,
                action,
                budget,
                method,
                len(steps),
                summary["first"],
                summary["pct90"],
                flush=True,
            )
    for name, rows in (("rounds", results), ("waves", waves)):
        stem = "amaranth_" + stage + "_" + name
        if action == "export":
            write(stem, rows)
        check(table(stem) == [{k: str(v) for k, v in row.items()} for row in rows])
        print(stage, action, "verified", name, len(rows), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
