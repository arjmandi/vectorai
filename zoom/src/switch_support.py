"""What can selecting from already returned intervals achieve if the labels are known?"""

import numpy as np

from .guten import check
from .sumac import MODES
from .switch_limit import EPS, METRICS

PARTS = ("other", "retrieval_only", "locator_only", "both")
READERS = (*MODES, "union")


def partitions(late, hard):
    check(late.shape == hard.shape and late.dtype == hard.dtype == bool)
    return late.astype(int) + 2 * hard.astype(int)


def largest(items, ok):
    """The result can combine F1 and a source location from different answers."""
    check(items.ndim == 3 and items.shape[2] == 2 and items.shape[:2] == ok.shape)
    check(
        ok.dtype == bool and np.isfinite(items).all() and (items >= 0).all() and (items <= 1).all()
    )
    return np.max(np.where(ok[:, :, None], items, 0.0), axis=1)


def possible(compact, terminal, paid, groups, active):
    n = len(compact)
    check(terminal.shape[:1] == (n,) and terminal.shape[2] == 2 and active.shape == paid.shape[:2])
    check(
        np.array_equal(terminal[:, 0], compact)
        and groups.shape == (n,)
        and (groups < terminal.shape[1]).all()
    )
    keep = np.arange(terminal.shape[1]) <= groups[:, None]
    checked = largest(terminal, keep)
    all_spans = np.maximum(compact, largest(paid, active))
    check((all_spans >= checked).all())
    return checked, all_spans


def extra_alternatives(current, opened, more, hard):
    check(np.array_equal(hard, hard.astype(bool)))
    prior = largest(more, opened)
    new = largest(more, ~opened)
    saved = np.maximum(current, prior)
    extra = np.maximum(current, new)
    everything = np.maximum(extra, saved)
    return dict(
        same=saved, new=extra, all=everything, locator=np.where(hard[:, None], everything, current)
    )


def population(cluster, group, values, articles=48):
    check(cluster.shape == group.shape == (len(values),) and values.shape[1] == 2)
    check(
        (cluster >= 0).all()
        and (cluster < articles).all()
        and (group >= 0).all()
        and (group < 4).all()
    )
    block = np.zeros((articles, 4, 2))
    np.add.at(block, (cluster, group), values)
    return block


def contributions(rows):
    check(rows.ndim == 3 and rows.shape[1:] == (4, 2) and (rows >= 0).all())
    return np.column_stack((rows.sum(1), rows[:, [1, 3], 0].sum(1), rows[:, [2, 3], 0].sum(1)))


def name(mode, tier, r):
    return f"{mode}_{tier}_{r}"


def list_cases():
    for m in READERS:
        for t in ("terminal", "purchased"):
            yield m, t, 0
        for rep in (1, 2):
            for t in ("same", "new", "all", "locator"):
                yield m, t, rep
    for m in MODES:
        yield m, "delivered", 0
        yield m, "chosen", 0
    for rep in (1, 2):
        yield "eight", "delivered", rep


def summary(data, panel, limit, delivery):
    w = limit["weights"].astype(int)
    c = data["count"]
    reference = panel["reference"]
    d = panel["count"]
    all_scores = []
    parts = []
    hits = []
    check(w.shape == (10001, 48) and w[0].min() == w[0].max() == 1 and (w.sum(1) == 48).all())
    check(c.shape == (48, 4) and (c >= 0).all() and c.sum() == 2048)
    sizes = contributions(np.repeat(c[:, :, None], 2, axis=2))
    check(np.array_equal(w @ sizes, d) and (d > 0).all())
    check(set(data) == {name(*k) for k in list_cases()} | {"count"})
    for m, t, r in list_cases():
        block = data[name(m, t, r)]
        check((block <= c[:, :, None] + 1.0e-10).all())
        by_article = contributions(block)
        total = w @ by_article
        moved = ""
        if t == "chosen":
            target = limit[m + "_per_question"][:, :4]
            check(np.max(abs(by_article - target)) < 1.0e-8)
        elif t == "delivered" and m != "eight":
            replanned = delivery["metrics_" + m + "_s0"][:, :4]
            change = np.max(abs(total - replanned), axis=1)
            check(change[0] < 1.0e-8)
            moved = int((change[1:] > 1.0e-8).sum())
            check(moved == {"solve": 8865, "step": 9140, "direct": 7732}[m])
        y = total / d
        tag = dict(mode=m, tier=t, rep=r)
        all_scores.append(
            dict(
                **tag,
                **dict(zip(METRICS, 100 * y[0], strict=True)),
                **{"ref_" + k: 100 * value for k, value in zip(METRICS, reference[0], strict=True)},
                largest_ref_difference=100 * np.max(abs(y - reference)),
                different_after_reallocation=moved,
            )
        )
        for j, k in enumerate(PARTS):
            v = block[:, j].sum(0)
            n = int(c[:, j].sum())
            parts.append(
                dict(
                    **tag,
                    group=k,
                    n=n,
                    f1_total=v[0],
                    f1=100 * v[0] / n if n else "",
                    source_total=int(round(v[1])),
                )
            )
        for tol in EPS:
            fail = reference - y > tol + 1.0e-12
            possible = ~fail.any(1)
            hits.append(
                dict(
                    **tag,
                    tolerance=tol,
                    original=int(possible[0]),
                    passes=int(possible[1:].sum()),
                    failures=int((~possible[1:]).sum()),
                    draws=len(w) - 1,
                    **{"fail_" + k: int(v) for k, v in zip(METRICS, fail[1:].sum(0), strict=True)},
                    exclusively_hard=int((fail[1:, 3] & ~fail[1:, :3].any(1)).sum()),
                )
            )
    return dict(scores=all_scores, parts=parts, limits=hits)
