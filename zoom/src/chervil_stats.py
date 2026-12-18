"""Exact address and refusal comparisons with intact title clusters."""

import numpy as np

from .caraway_stats import DRAWS, SEED, aggregate, ci, cluster_boot, group_ids, ordered
from .chervil_field import METHODS, PRIMARY, threshold
from .guten import check

TASKS = ("long", "short")
MODES = ("selected", "forced", "oracle")
SCORES = ("f1", "accuracy", "positive")
METRICS = ("n", "gold", "issued", "good", "false", "mismatch")


def cutoffs(scores, truth, made, good):
    n = len(scores)
    check(
        truth.shape == (n, 2) and made.shape == good.shape == scores.shape == (n, len(METHODS), 2)
    )
    t = np.zeros(scores.shape[1:])
    for j in range(len(METHODS)):
        for k in range(2):
            t[j, k] = threshold(
                scores[:, j, k], good[:, j, k], int(truth[:, k].sum()), made[:, j, k]
            )
    return t


def pack(title, truth, made, good, mismatch):
    """Output title-level counts reordered by their numeric pattern."""
    x = np.stack(
        np.broadcast_arrays(
            1,
            truth[:, None, :],
            made,
            good & made,
            made & ~truth[:, None, :],
            (made.all(2) & mismatch)[:, :, None],
        ),
        axis=3,
    )
    y = aggregate(group_ids(title), x)
    check(y.max() < 32768)
    return ordered(y).astype("i2")


def fractions(data):
    n, eligible, given, correct, false_alarm, _ = np.moveaxis(data.astype(float), -1, 0)
    zero = n - eligible - false_alarm
    p = 100 * correct / np.maximum(n, 1e-12)
    return np.stack(
        (
            200 * correct / np.maximum(eligible + given, 1e-12),
            100 * (correct + zero) / np.maximum(n, 1e-12),
            p,
        ),
        axis=-1,
    )


def report(part, mode, x):
    data = x.reshape(len(x), len(METHODS), len(TASKS), len(METRICS))
    summary = []
    paired = []
    sizes = data[:, 0, 0, 0]
    check(
        (data >= 0).all() and (sizes > 0).all() and (data[:, :, :, 0] == sizes[:, None, None]).all()
    )
    total = data.sum(axis=0)
    value = fractions(total)
    for i, name in enumerate(METHODS):
        for j, key in enumerate(TASKS):
            n, eligible, issued, good, false, mismatch = (int(v) for v in total[i, j])
            wrong = issued - good - false
            missed = eligible - issued + false
            refused = n - eligible - false
            check(min(wrong, missed, refused) >= 0 and good + wrong + missed + false + refused == n)
            summary.append(
                dict(
                    part=part,
                    mode=mode,
                    name=name,
                    task=key,
                    n=n,
                    gold=eligible,
                    issued=issued,
                    good=good,
                    false=false,
                    missed=missed,
                    wrong=wrong,
                    refused=refused,
                    mismatch=mismatch,
                    precision=100 * good / max(issued, 1),
                    recall=100 * good / max(eligible, 1),
                    **dict(zip(SCORES, value[i, j], strict=True)),
                )
            )
    if mode != "selected":
        return summary, []
    draws = fractions(cluster_boot(data, sizes))
    h = METHODS.index(PRIMARY)
    menus = {
        "all": [i for i in range(len(METHODS)) if i != h],
        "direct": [i for i, t in enumerate(METHODS) if not t.endswith(("_half", "_strong"))],
        "without": [METHODS.index("field_independent")],
        "same_solver": [METHODS.index("direct_half")],
        "prior": [METHODS.index("marginprior_16")],
    }
    for j, task in enumerate(TASKS):
        for k, metric in enumerate(SCORES):
            for menu, rival in menus.items():
                lead = rival[int(value[rival, j, k].argmax())]
                diff = draws[:, h, j, k] - draws[:, rival, j, k].max(1)
                paired.append(
                    dict(
                        part=part,
                        task=task,
                        metric=metric,
                        against=menu,
                        n=int(sizes.sum()),
                        clusters=len(sizes),
                        controls=len(rival),
                        leader=METHODS[lead],
                        mine=value[h, j, k],
                        rival=value[lead, j, k],
                        delta=value[h, j, k] - value[lead, j, k],
                        **ci(diff, 2),
                        draws=DRAWS,
                        seed=SEED,
                    )
                )
    return summary, paired
