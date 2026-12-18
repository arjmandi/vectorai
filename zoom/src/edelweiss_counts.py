"""Group and original-edit diagnostics. Only anonymous counts leave the grading boundary."""

import numpy as np

from .clover import SIZES
from .clover_grade import METRICS
from .edelweiss import integer, permutation_check, response, solve
from .guten import check
from .lilac import structure
from .lilac_grade import normalized
from .myrtle import labels

LEVELS = (*map(str, SIZES), "shared")
PAIRS = METRICS[4:]
TALLY = (
    "n",
    "correct",
    "unsupported",
    "constant",
    "varied",
    "can",
    "blocked",
    "tied",
    "reversed",
    "triple",
    "rescued",
    "constant_correct",
    "varied_correct",
    "varied_can",
    "blank_diff",
    "only_separate",
)
RESPONSE = (
    "n",
    "correct",
    "changed",
    "failed",
    "unsupported",
    "positive",
    "tied",
    "reversed",
    "miss_positive",
    "miss_tied",
    "miss_reversed",
    "miss_unsupported",
    "other_error_positive",
    "identical",
    "same_blank",
    "miss_positive_same_blank",
)


def markers(raw, z):
    check(z.shape == (len(raw), 4, 3) and np.isfinite(z).all())
    groups = structure(raw)
    owner = {k: i for i, k in enumerate(dict.fromkeys(t[0] for t in groups))}
    target = labels(raw).tolist()
    actual = [normalized(r["label"]) for r in raw]
    guess = z.argmax(-1).tolist()
    words, scale = integer(z.reshape(-1, 3))
    blocks = np.zeros((len(owner), 2, 5, len(TALLY)), "i")
    changes = np.zeros((len(owner), 3, 2, 4, len(RESPONSE)), "i")
    for (pid, _), members in groups.items():
        p = owner[pid]
        ix = list(members.values())
        y = [target[i] for i in ix]
        shared = len({words[4 * i] for i in ix}) == 1
        varied = len({actual[i] for i in ix}) > 1
        all_fit = True
        for t in range(5):
            levels = [t] if t < 4 else [1, 2, 3]
            s = [words[4 * i + w] for w in levels for i in ix]
            wanted = y * len(levels)
            right = all(guess[i][w] == target[i] for w in levels for i in ix)
            c = solve(s, wanted)
            if t < 4 and c.valid:
                check(c.sign == permutation_check(s, wanted))
            can = c.feasible()
            check(not right or can)
            check(not c.valid or c.same != varied)
            if t in (1, 2, 3):
                all_fit &= can
            if t == 4:
                check(not can or all_fit)
            row = np.array(
                [
                    1,
                    right,
                    not c.valid,
                    c.same,
                    varied,
                    can,
                    c.valid and not can,
                    c.valid and c.sign == 0,
                    c.sign < 0,
                    c.cycle == 3,
                    can and not right,
                    c.same and right,
                    varied and right,
                    varied and can,
                    not shared,
                    t == 4 and all_fit and not can,
                ],
                "i",
            )
            blocks[p, 0, t] += row
            if len(ix) == 4:
                blocks[p, 1, t] += row
        for sid in (1, 2, 3):
            if 0 not in members or sid not in members:
                continue
            a, b = members[0], members[sid]
            u, v = target[a], target[b]
            different = actual[a] != actual[b]
            legal = min(u, v) >= 0
            same_blank = words[a * 4] == words[b * 4]
            for t in range(4):
                first, second = words[a * 4 + t], words[b * 4 + t]
                good = guess[a][t] == u and guess[b][t] == v
                flip = guess[a][t] != guess[b][t]
                missed = flip != different
                pos = tie = rev = False
                if different and legal:
                    delta = response(first, second, u, v)
                    check(delta == solve([first, second], [u, v]).sign)
                    pos, tie, rev = delta == 1, delta == 0, delta == -1
                    check(not good or pos)
                changes[p, sid - 1, int(different), t] += np.array(
                    [
                        1,
                        good,
                        flip,
                        missed,
                        not legal,
                        pos,
                        tie,
                        rev,
                        missed and pos,
                        missed and tie,
                        missed and rev,
                        missed and not legal,
                        pos and flip and not good,
                        first == second,
                        same_blank,
                        missed and pos and same_blank,
                    ],
                    "i",
                )
    check(blocks.max() < 65536 and changes.max() < 65536 and scale > 0)
    return blocks.astype("u2"), changes.astype("u2")


def certify(b, x):
    def verify_sum(array, fields, total, *keys):
        check(
            np.array_equal(
                array[..., fields.index(total)], array[..., [fields.index(t) for t in keys]].sum(-1)
            )
        )

    for names in (
        ("n", "can", "blocked", "unsupported"),
        ("blocked", "tied", "reversed"),
        ("correct", "constant_correct", "varied_correct"),
        ("can", "constant", "varied_can"),
        ("can", "correct", "rescued"),
    ):
        verify_sum(b, TALLY, *names)
    h = x[..., 1, :, :]
    verify_sum(h, RESPONSE, "n", "positive", "tied", "reversed", "unsupported")
    verify_sum(
        h, RESPONSE, "failed", "miss_positive", "miss_tied", "miss_reversed", "miss_unsupported"
    )
    verify_sum(h, RESPONSE, "positive", "correct", "miss_positive", "other_error_positive")
    check((b[..., 1] <= b[..., 0]).all() and (x[..., 1] <= x[..., 0]).all())
