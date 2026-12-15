"""Evaluation only. Scores are additive across statements before ratio aggregation."""

import numpy as np

from .clause_metric import classify, evaluate
from .opinion_law import COSTS


def columns(book, answers, shown):
    y = answers.marked
    if shown.shape != (len(COSTS), *y.shape) or not np.all(shown[1:] >= shown[:-1]):
        raise ValueError("Non-nested display")

    def sums(v):
        return np.add.reduceat(v, book.ptr[:-1], axis=0)

    z = shown.transpose(1, 2, 0)
    required = sums(y)
    if not np.array_equal(required > 0, answers.tag != 0):
        raise ValueError("Missing or surplus mark")
    complete = sums(y[..., None] & ~z) == 0
    words = sums(z * book.words[:, None, None])
    if not np.all(words <= np.array(COSTS)):
        raise ValueError("Over budget")
    return dict(
        complete=complete,
        words=words,
        required=required,
        cue=sums(y & book.cues[:, None]) > 0,
        charge=sums(y * book.words[:, None]),
    )


def outcomes(tag, guess, c):
    good = guess == tag
    complete = c["complete"]
    signed = complete & good[:, :, None]
    rewards = signed.mean(-1)
    # A blank reference is complete at every level, including all false alarms.
    # A false alarm earns zero inspection reward because the sign is wrong.
    out = dict(
        inspection=rewards,
        accuracy=good * 1.0,
        signed=rewards,
        all_sources=complete.mean(-1),
        words=c["words"].mean(-1),
        blank=(c["words"] == 0).mean(-1),
        contradiction=rewards,
        multiple=rewards,
        cue=rewards,
        silence=rewards,
        short_fit=rewards,
        late_fit=rewards,
        unfit=rewards,
    )
    for i, b in enumerate(COSTS):
        out.update(
            {
                f"inspection_{b}": signed[:, :, i] * 1.0,
                f"signed_{b}": signed[:, :, i] * 1.0,
                f"words_{b}": c["words"][:, :, i] * 1.0,
                f"all_sources_{b}": complete[:, :, i] * 1.0,
            }
        )
    return out


def subsets(tag, c, values):
    mentioned = tag != 0
    use = {
        "signed": mentioned,
        "all_sources": mentioned,
        "blank": mentioned,
        "contradiction": tag == 2,
        "multiple": c["required"] >= 2,
        "cue": c["cue"],
        "silence": ~mentioned,
        "short_fit": mentioned & (c["charge"] <= min(COSTS)),
        "late_fit": (c["charge"] > min(COSTS)) & (c["charge"] <= max(COSTS)),
        "unfit": c["charge"] > max(COSTS),
    }
    return {
        k: use.get(
            k, mentioned if k.startswith(("all_sources_", "signed_")) else np.ones_like(mentioned)
        )
        for k in values
    }


def selected(tag, guess, c):
    sign = tag == guess
    pos = tag != 0
    w = c["complete"].mean(-1) * sign
    scores = classify(tag, guess)
    return dict(inspect=w.mean(), signed=w[pos].mean(), **{k: scores[k] for k in ("acc", "e", "c")})


def evidence(book, answers, x):
    info = evaluate(book, answers, x["score"], x["guess"])
    return {k: info[k] for k in ("map", "p80", "p80all")}


def objective(row):
    return float(
        np.mean(
            [
                (row["inspect"] + row["signed"]) / 2,
                (row["acc"] + row["e"] + row["c"]) / 3,
                (row["map"] + row["p80"]) / 2,
            ]
        )
    )


def pairs(tag, guess, c):
    y = outcomes(tag, guess, c)
    return y, subsets(tag, c, y)


def expectation(left, right, prob):
    return {k: left[k] + prob * (right[k] - left[k]) for k in left}


def point(columns, mask):
    return {k: float(v[mask[k]].mean()) if mask[k].any() else np.nan for k, v in columns.items()}


def draws(groups, samples=5000, seed=4807):
    n = len(groups)
    return np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=samples)


def comparison(groups, reps, x, y, mask, level=0.95):
    if not (0 < level < 1):
        raise ValueError("Confidence level outside (0,1)")

    def group_sum(a):
        return np.array([a[g].sum() for g in groups])

    a = (1 - level) / 2
    for k, j in mask.items():
        d = group_sum(j)
        if not d.sum():
            continue
        count = reps @ d
        delta = group_sum((x[k] - y[k]) * j)
        ok = count > 0
        scores = (reps[ok] @ delta) / count[ok]
        lo, hi = np.quantile(scores, [a, 1 - a])
        yield dict(
            metric=k,
            pairs=d.sum(),
            level=level,
            valid=ok.sum(),
            first=x[k][j].mean(),
            control=y[k][j].mean(),
            diff=delta.sum() / d.sum(),
            low=lo,
            high=hi,
        )
