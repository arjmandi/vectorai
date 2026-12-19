"""Label comparisons after locking the normalized response matrices."""

import numpy as np

from .scope_pair import TIMES, check
from .scope_pair_grade import GROUPS, SUBSETS
from .scope_value import FUNCS, GRIDS, PRIMARY_TESTS, WEIGHTS
from .scope_value_probe import pair, significance, targets

SCORES = (
    "supported",
    "pair_two",
    "pair_ties",
    "pair_small",
    "single_two",
    "single_ties",
    "single_small",
    "both",
    "one",
    "answered",
    "changed",
    "yes",
    "no",
    "unknown",
    "switch_pair",
    "switch_single",
    "switch_free",
)
BOTH = (
    "correct_in_both",
    "wrong_in_both",
    "tied_in_either",
    "free_in_both",
    "follow_both",
    "follow_one",
)
CAP = ("pairs", "known", "common_answer", "two_answers", "pair_two")
TASKS = ("all", "required", *GROUPS)
check(TASKS == SUBSETS)


def decisions(odd, single, y, group, reverse=False):
    """Distinguish literal free choices and orientation credit given the correct answer pair."""
    if reverse:
        y = y[:, ::-1]
    supported, hot = targets(y)
    use = supported & (group != 3)
    check(np.array_equal(use, group < 2))
    basis = pair(hot)
    votes = single.argmax(-1)
    right = (votes == y).sum(1)
    check(odd.shape == basis.shape and single.shape == hot.shape)
    paired = np.einsum("ni,ni->n", odd, basis)
    plain = np.einsum("ni,ni->n", pair(single), basis)
    sa, sb = significance(paired), significance(plain)
    check(not sa[~use].any() and not sb[~use].any())
    stats = np.column_stack(
        (
            use,
            (sa + 1) * use,
            (sa == 0) & use,
            (paired != 0) & (sa == 0) & use,
            (sb + 1) * use,
            (sb == 0) & use,
            (plain != 0) & (sb == 0) & use,
            right == 2,
            right == 1,
            right,
            votes[:, 0] != votes[:, 1],
            *((votes == k).sum(1) for k in range(3)),
            np.zeros((len(y), 3), dtype=int),
        )
    ).astype("i4")
    check(stats.shape == (len(y), len(SCORES)))
    return stats, paired, sa, sb, votes


def joint(y, group, records):
    """Per-passage interventions use truth in the opposite order."""
    out = np.stack([r[0] for r in records])
    for j, key in enumerate(FUNCS):
        ref = WEIGHTS.get(key, key)
        if key in GRIDS:
            r = records[FUNCS.index(ref)]
            member = records[j]
            out[j, :, -3] = member[2] != r[2]
            out[j, :, -2] = member[3] != r[3]
            out[j, :, -1] = (member[4] != r[4]).any(-1)
    a = records[FUNCS.index("exact")]
    b = records[FUNCS.index("exchange")]
    check(len(y) == out.shape[1])
    eligible = group < 2
    follow = a[4] == b[4][:, ::-1]
    both = np.column_stack(
        (
            (a[2] > 0) & (b[2] > 0),
            (a[2] < 0) & (b[2] < 0),
            ((a[2] == 0) | (b[2] == 0)) & eligible,
            (a[0][:, 7] > 0) & (b[0][:, 7] > 0),
            follow.all(1),
            follow.any(1),
        )
    )
    # An even split of strict outcomes contributes one half in the mean across worlds.
    check(np.all((both[:, :3].sum(1) <= 1)))
    check((a[0][:, 7] + b[0][:, 7] <= 1 + both[:, 3]).all())
    return out, both.astype(int)


def sum_sources(owner, group, counts, paired):
    n = len(owner)
    m = int(owner.max()) + 1
    check(counts.shape == (len(FUNCS), n, len(SCORES)) and paired.shape == (n, len(BOTH)))
    score = np.zeros((m, len(GROUPS), len(FUNCS), len(SCORES)), dtype="i4")
    world = np.zeros((m, len(GROUPS), len(BOTH)), dtype="i4")
    index = (owner, group)
    np.add.at(score, index, counts.transpose(1, 0, 2))
    np.add.at(world, index, paired)
    check(score.max() <= 65535 and world.max() <= 65535)
    return score.astype("u2"), world.astype("u2")


def capacity(owner, group, y):
    """One pair of votes per passage, with reference answers for setting those two votes."""
    m = int(owner.max()) + 1
    n = len(owner)
    base = np.zeros((m, len(GROUPS)), int)
    np.add.at(base, (owner, group), 1)
    out = np.zeros((m, len(TASKS), len(CAP)), int)
    supported, hot = targets(y)
    choices = np.eye(3)[np.array([(a, b) for a in range(3) for b in range(3)])]
    mark = choices.argmax(-1)
    check(mark.shape == (9, 2))
    full = (y[:, None, :] == mark[None, :, :]).all(-1)
    diff = pair(hot) @ pair(choices).T
    # For unchanging scores permit any ordering of the three answers. Forcing one
    # answer per edition separately only needs the nine label pairs above.
    import itertools

    directions = pair(hot) @ np.asarray(list(itertools.permutations([0, 1, 2]))).T
    order = (1 + np.sign(directions).astype(int)) * (group[:, None] < 2)
    single = (1 + np.sign(diff).astype(int)) * (group[:, None] < 2)
    for k, key in enumerate(TASKS):
        mask = (
            np.ones(n, bool)
            if key == "all"
            else group != 3
            if key == "required"
            else group == GROUPS.index(key)
        )
        count = np.zeros((m, 9), int)
        fixed = np.zeros((m, 6), int)
        fewer = np.zeros((m, 9), int)
        np.add.at(count, owner[mask], full[mask])
        np.add.at(fixed, owner[mask], order[mask])
        np.add.at(fewer, owner[mask], single[mask])
        check((fixed.max(1) >= fewer.max(1)).all())
        out[:, k, 0] = np.bincount(owner[mask], minlength=m)
        out[:, k, 1] = np.bincount(owner[mask & supported], minlength=m)
        out[:, k, 2] = count[:, [0, 4, 8]].max(1)
        out[:, k, 3] = count.max(1)
        out[:, k, 4] = fixed.max(1)
    check(out[:, 1, 2].sum() == 0 and (out[:, 0, 0] == base.sum(1)).all())
    check((out[:, :, 2] <= out[:, :, 3]).all() and (out[:, :, 3] <= out[:, :, 1]).all())
    return base, out


def validate(x, expected=False):
    names = {
        "strategies": FUNCS,
        "measures": SCORES,
        "panels": TASKS,
        "world_fields": BOTH,
        "cap_fields": CAP,
        "refit_names": PRIMARY_TESTS,
        "strengths": TIMES,
    }
    for k, v in names.items():
        check(x[k].tolist() == list(v))
    pop = x["population"].astype(int)
    totals = x["score"].astype(int)
    n = len(pop)
    check(pop.shape == (n, 4) and (pop >= 0).all() and (pop.sum(1) > 0).all())
    check(totals.shape == (2, n, 4, len(FUNCS), len(SCORES)) and (totals >= 0).all())
    count = pop[None, :, :, None]
    check((totals[..., 0] <= count).all() and (totals[..., 1] <= 2 * totals[..., 0]).all())
    check((totals[..., 4] <= 2 * totals[..., 0]).all())
    check(np.array_equal(totals[..., 9], 2 * totals[..., 7] + totals[..., 8]))
    check((totals[..., 7] + totals[..., 8] <= count).all())
    check((totals[..., 11:14].sum(-1) == 2 * count).all())
    check((totals[..., 10] <= count).all())
    check((totals[:, :, :3, :, 7] <= totals[:, :, :3, :, 10]).all())
    check(not totals[:, :, 2, :, 7].any() and not totals[:, :, 2:, :, 0].any())
    check(not totals[:, :, :, FUNCS.index("query"), 10].any())
    check(
        (totals[:, :, :, FUNCS.index("query"), 1] == totals[:, :, :, FUNCS.index("query"), 0]).all()
    )
    for i, tag in enumerate(FUNCS):
        if tag not in GRIDS:
            check(not totals[:, :, :, i, -3:].any())
    check(x["paired"].shape == (2, n, 4, len(BOTH)))
    p = x["capacity"]
    check(p.shape == (n, len(TASKS), len(CAP)) and np.array_equal(p[:, 2:, 0], pop))
    check((p[:, 0, 0] == pop.sum(1)).all() and (p[:, 1, 0] == pop[:, :3].sum(1)).all())
    check((x["paired"][..., :3].sum(-1) <= pop[None]).all())
    check((x["paired"][..., 3] <= x["paired"][..., 4]).all())
    check((x["paired"][..., 4] <= x["paired"][..., 5]).all())
    for i, k in enumerate(PRIMARY_TESTS):
        empirical = totals[:, :, :, FUNCS.index(k), 1].sum((1, 2))
        check(np.array_equal(empirical, x["null"][:, i, 0, 0]))
        ties = totals[:, :, :, FUNCS.index(k), 2].sum((1, 2))
        check(np.array_equal(ties, x["null"][:, i, 0, 1]))
    if expected:
        check(n == 664 and pop.sum(0).tolist() == [938, 157, 12, 461])
        check(x["null"].shape == (2, 3, 10000, 2))
