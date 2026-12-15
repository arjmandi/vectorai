"""Replay and stress the locked purchase schedules. Raw answer tables are evaluation only."""

import sys
from collections import defaultdict

import numpy as np

from src.data import RESULTS
from src.recovery_service import serve

from .common import write
from .recovery_prices import Study
from .recovery_select import selected


def test_access(x, recipe, pay, pos, width):
    """Run a separate live controller on disjoint slices of ungraded observations."""
    source = x.s.raw
    totals = np.zeros_like(source[..., 0], "i")
    for group in x.blocks:
        a = {k: v[group] for k, v in x.s.a.items()}

        def purchase(i, j, w, group=group):
            ii = group[i]
            np.add.at(totals, (ii, j, w - 1), 1)
            return source[ii, j, w - 1, :5], source[ii, j, w - 1, 6]

        z = serve(a, recipe, x.models, purchase)
        np.testing.assert_array_equal(z.opening, pay.w[group])
        np.testing.assert_array_equal(z.second, pay.mask[group])
        np.testing.assert_array_equal(z.answer.rank, pos[group])
        np.testing.assert_array_equal(z.answer.paid, width[group])
        if z.answer.tokens.sum() > recipe.cap * len(group):
            raise ArithmeticError("Unfunded controller")
    if totals.max() > 1:
        raise ArithmeticError("Purchased twice at one width")
    np.testing.assert_allclose(pay.stats["tokens"], (totals * x.c.costs).sum() / x.c.n)
    return int(totals.sum())


def outcome(x, pos, w):
    i = x.c.r
    h = x.s.outcome(pos, w)
    left = np.where(w > 0, x.s.raw[i, pos, np.maximum(0, w - 1), 0], x.s.a["starts"][i, pos])
    right = np.where(w > 0, x.s.raw[i, pos, np.maximum(0, w - 1), 1], x.s.a["ends"][i, pos])
    correct = (pos == x.reference) & (left == x.ends[:, 0]) & (right == x.ends[:, 1])
    return np.column_stack([h, correct])


def paired(x, score, roles, keys):
    columns = ["em", "f1", "hit", "supported", "match"]
    units = np.unique(x.s.cluster, return_inverse=True)[1]
    weights = np.random.default_rng(99881).multinomial(
        int(units.max() + 1), np.full(units.max() + 1, 1.0 / (units.max() + 1)), 5000
    )
    scores = {}
    for name in set(keys):
        data = score[name]
        aggr = np.column_stack([data, data[:, 1] * x.s.hard, data[:, 1] * x.s.late])
        block = np.zeros((weights.shape[1], aggr.shape[1] + 3))
        np.add.at(block, units, np.column_stack([aggr, np.ones(len(data)), x.s.hard, x.s.late]))
        stats = weights @ block

        def divide(a):
            denom = a[:, [7] * 5 + [8, 9]]
            return np.divide(a[:, :7], denom, out=np.full_like(denom, np.nan), where=denom > 0)

        scores[name] = divide(block.sum(axis=0, keepdims=True))[0], divide(stats)
    for k, j in roles:
        for i, col in enumerate([*columns, "hard", "late"]):
            current = scores[k]
            ref = scores[j]
            sample = current[1][:, i] - ref[1][:, i]
            low, high = np.nanquantile(sample, [0.025, 0.975])
            yield dict(
                method=k,
                base=j,
                metric=col,
                estimate=current[0][i],
                reference=ref[0][i],
                diff=current[0][i] - ref[0][i],
                low=low,
                high=high,
                nvalid=np.isfinite(sample).sum(),
            )


def evaluate(split):
    x = Study(split)
    roles, recipes = selected()
    groups = defaultdict(list)
    for label, name in roles.items():
        groups[name].append(label)
    compare = {}
    for target in ("need", "path"):
        for aim in ("protected", "ordinary", "protected_128", "protected_160", "protected_224"):
            key = target + "_core_" + aim
            base = ["full", "alternative_" + aim, "everything_" + aim]
            base.extend(name for name in roles if name.startswith(key + "_use_"))
            base.extend([key + "_original", key + "_unweighted"])
            base.extend(
                v + "_" + aim
                for v in (
                    "need_once",
                    "need_direct",
                    "path_core",
                    "without_core",
                    "gap_core",
                    "repair_core",
                    "source_core",
                )
            )
            compare[key] = [b for b in base if b in roles or b == "full"]
    details = []
    output = {}
    references = np.full(x.s.n, 4, "i")
    base = outcome(x, x.reference, references)

    def summary(k, z):
        same = z[:, 4].astype(bool)
        return dict(
            n=len(z),
            hard_n=x.s.hard.sum(),
            late_n=x.s.late.sum(),
            hits=z[:, 2].sum(),
            em=z[:, 0].mean(),
            supported=z[:, 3].mean(),
            correct=same.sum(),
            reversed=(z[:, 1] < base[:, 1]).sum(),
            gained=(z[:, 1] > base[:, 1]).sum(),
        )

    header = dict(
        name="full",
        start="all",
        task="full",
        solver="none",
        premium=0,
        cap=0,
        z=1.5,
        u=0.0,
        adjust=0.0,
        first=0.0,
        second=x.c.full.sum(1).mean(),
        tokens=x.c.full.sum(1).mean(),
        calls=8.0,
        skipped=0.0,
        returning=0.0,
        extra=0.0,
        revised=0.0,
        initial=0.0,
        fresh=1.0,
        seen=1.0,
        eligible=1.0,
        dif_hard=1.0,
        **x.full_row,
        match=1.0,
        utility=x.level[0] + 0.25 * x.level[1],
        balanced=0.6 * x.level[0] + 0.2 * (x.level[2] + x.level[3]),
        worst=0.0,
        average=0.0,
    )
    details.append(dict(role="full", **header, **summary("full", base)))
    score = {"full": base}
    tested = []
    for k, p in recipes.items():
        pay = x.payment(p)
        w = [(p.z, p.u, p.adjust)]
        pos, width = next(x.c.choose(pay.w, pay.reply, pay.mask, pay.paid, w))
        item = next(x.scores(p, pay, w))
        z = outcome(x, pos, width)
        np.testing.assert_allclose(z[:, 4].mean(), item["match"])
        output[k] = np.column_stack([pos, width, pay.w, np.packbits(pay.mask, axis=1)]).astype("u1")
        facts = summary(k, z)
        if z[:, 1].mean() + 1e-6 < item["f1"]:
            raise ArithmeticError("Wrong scores")
        for role in groups[k]:
            details.append(dict(role=role, **item, **facts))
            score[role] = z
        if any(
            v in compare or v in ("everything_protected", "alternative_protected")
            for v in groups[k]
        ):
            count = test_access(x, p, pay, pos, width)
            tested.append(dict(name=k, n=x.s.n, reads=count, tokens=round(item["tokens"] * x.s.n)))
            print(split, k, count, flush=True)
    pairs = [(name, b) for name, all_ in compare.items() for b in all_]
    keys = {v for pair in pairs for v in pair}
    write("recovery_" + split, details)
    write("recovery_access_" + split, tested)
    write("recovery_paired_" + split, list(paired(x, score, pairs, keys)))
    np.savez_compressed(RESULTS / f"recovery_choices_{split}.npz", **output)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job not in ("check", "test", "adv"):
            raise ValueError("Check input")
        evaluate(job)
