"""Document-level counts for the shared-quotation task. The predictor never imports this file."""

import numpy as np

from .sheet_controls import answer_key

PANELS = ("all", "multi", "shared", "contradiction", "cue")
COUNT = (
    "signed",
    "complete",
    "coverage",
    "marked",
    "repeated",
    "unique",
    "words",
    "spans",
    "rooms",
    "drop",
)


def document(shown, mark, tag, estimate, cost, cue, caps):
    """One row per method and level. The same source can be necessary for multiple answers."""
    m = np.asarray(mark)
    if m.ndim != 2 or m.dtype.kind != "b" or shown.ndim != 3 or shown.dtype.kind != "b":
        raise ValueError("Check display and evidence layout")
    n, k = m.shape
    if (
        n != len(cost)
        or shown.shape[2] != n
        or shown.shape[1] != len(caps)
        or tag.shape != (k,)
        or estimate.shape != tag.shape
    ):
        raise ValueError("Topic layout")
    sizes = m.sum(0)
    mentioned = tag != 0
    if not np.array_equal(sizes > 0, mentioned):
        raise ValueError("Mismatched evidence")
    good = (estimate == tag) & mentioned
    counts = m.sum(1)
    groups = np.stack([mentioned, sizes > 1, m[counts > 1].any(0), tag == 2, m[cue].any(0)])
    if not np.array_equal(groups, groups & mentioned):
        raise ArithmeticError("Unexpected group")
    words = shown @ cost
    if (words > caps).any():
        raise ValueError("Exceeded word cap")
    number = shown.astype(np.int32) @ m.astype(np.int32)
    complete = number == sizes
    signed = complete & good
    total = cost @ (counts > 0)
    repeated = cost @ counts
    unique = shown @ (cost * (counts > 0))
    marker = shown @ (cost * counts)
    amounts = np.stack(
        [
            signed @ mentioned.astype(int),
            complete @ mentioned.astype(int),
            (number / np.maximum(sizes, 1)).sum(-1),
            marker,
            marker - unique,
            unique,
            words,
            shown.sum(-1),
            np.maximum(0, np.asarray(caps) - words),
            np.concatenate(
                [np.zeros((len(shown), 1)), (shown[:, :-1] & ~shown[:, 1:]).sum(-1)], axis=1
            ),
        ],
        -1,
    )
    # count nonempty incidence overlap, never reward absence
    assert np.all(amounts >= 0)
    hits = signed.astype(int) @ groups.T
    assert np.array_equal(hits[..., 0], amounts[..., 0])
    correct, unshared, _ = answer_key(m, cost, good, caps)
    upper, repeat_upper, least = answer_key(m, cost, mentioned, caps)
    if np.any(amounts[:, :, 0] > correct) or np.any(amounts[:, :, 1] > upper):
        raise ArithmeticError("Exceeded oracle")
    return dict(
        count=groups.sum(1),
        marks=amounts,
        groups=hits,
        total=total,
        repeated=repeated,
        good=good.sum(),
        correct=correct,
        unshared=unshared,
        upper=upper,
        repeat_upper=repeat_upper,
        minimum=least[-1],
    )


def summarize(records, names, families, caps):
    """Use equal weighting over (document, mentioned question) pairs, then over levels."""
    x = {k: np.stack([z[k] for z in records]) for k in records[0]}
    n = len(records)
    partial = x["groups"]
    count = x["count"][:, 0]
    active = count > 0
    expected = count.sum()
    if not expected or partial.shape[1:3] != (len(names), len(caps)):
        raise ValueError("Check documents or labels")
    entries = []
    totals = []
    for b in (*range(len(caps)), None):
        label = caps[b] if b is not None else "average"

        def report_value(column, b=b):
            return column.mean(-1) if b is None else column[..., b]

        measures = report_value(x["marks"].transpose(0, 1, 3, 2))
        breakdown = report_value(partial.transpose(0, 1, 3, 2))
        total = measures.sum(0)
        rates = total[:, :3] / expected
        docmean = (measures[active, :, 0] / count[active, None]).mean(0)
        denominator = x["count"].sum(0)
        stats = breakdown.sum(0) / np.where(denominator > 0, denominator, np.nan)
        for i, k in enumerate(names):
            entries.append(
                dict(
                    method=k,
                    family=families[i],
                    nested=int(not k.endswith("_single")),
                    cap=label,
                    n=n,
                    questions=expected,
                    signed=rates[i, 0],
                    complete=rates[i, 1],
                    fraction=rates[i, 2],
                    docs=docmean[i],
                    corrected=total[i, 0],
                    words=total[i, 6] / n,
                    spans=total[i, 7] / n,
                    drop=total[i, 9],
                    unused=total[i, 8] / n,
                    shown=total[i, 5],
                    charged=total[i, 3],
                    saved=total[i, 4],
                    unique_fraction=total[i, 5] / x["total"].sum(),
                    marked_fraction=total[i, 3] / x["repeated"].sum(),
                    **dict(zip(PANELS[1:], stats[i, 1:], strict=True)),
                )
            )
        totals.append(
            dict(
                cap=label,
                docs=n,
                questions=expected,
                correct=x["good"].sum() / expected,
                available=x["total"].sum(),
                incidences=x["repeated"].sum(),
                independent=report_value(x["repeat_upper"]).sum() / expected,
                union=report_value(x["upper"]).sum() / expected,
                signed_independent=report_value(x["unshared"]).sum() / expected,
                signed_union=report_value(x["correct"]).sum() / expected,
                **dict(zip(PANELS[1:], denominator[1:], strict=True)),
            )
        )
    return entries, totals, x


def ballots(count, seed=6347, reps=5000):
    a = np.random.default_rng(seed)
    return a.multinomial(count, np.full(count, 1 / count), size=reps).astype(float)


def intervals(x, names, contrasts, caps, draws):
    count = x["count"]
    signed = x["groups"]
    if draws.shape[1] != count.shape[0]:
        raise ValueError("Mismatched documents")
    diffs = []
    for method, prior in contrasts:
        u = signed[:, names.index(method)].astype(float)
        v = signed[:, names.index(prior)].astype(float)
        for panel in range(len(PANELS)):
            weights = count[:, panel].astype(float)
            if not weights.sum():
                continue
            delta = u[:, :, panel] - v[:, :, panel]
            voters = draws @ weights
            block = np.column_stack([delta, delta.mean(1)])
            score = block.sum(0) / weights.sum()
            repeats = (draws @ block)[voters > 0] / voters[voters > 0, None]
            lower, lo, hi, upper = np.quantile(repeats, [0.0125, 0.025, 0.975, 0.9875], axis=0)
            for i, level in enumerate((*caps, "average")):
                diffs.append(
                    dict(
                        method=method,
                        prior=prior,
                        cap=level,
                        group=PANELS[panel],
                        n=weights.sum(),
                        delta=score[i],
                        lo=lo[i],
                        hi=hi[i],
                        lower=lower[i],
                        upper=upper[i],
                        resamples=len(repeats),
                        higher=(block[:, i] > 0).sum(),
                        lower_count=(block[:, i] < 0).sum(),
                    )
                )
    return diffs
