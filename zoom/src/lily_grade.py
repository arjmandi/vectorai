"""Measure the exact arithmetic, forecast and decision losses at each stage."""

import numpy as np

from .jury import choose
from .lily import components
from .lily_choose import RANKS, coordinates, offered
from .lily_model import PIVOTS, check

REPEATS = 20000
SEED = 670357


def audit(data, predicted, labels):
    width, active = offered(data)
    q = data["question"]
    grades = np.where(active, labels[q[:, None], data["prefix"].clip(min=0)], 0)
    ref = np.maximum(1, data["ref"])
    check(np.max(ref) <= 128)
    phi, rem = components(ref, PIVOTS)
    true = phi[np.repeat(q, data["mask"])] * data["hit"][:, None]
    proj = coordinates(data, true)
    _, extra = components(np.maximum(width, 1), PIVOTS)
    check(np.allclose(proj[:, :, -1], grades * (1 - rem[q, None] * extra), atol=1e-14, rtol=0))
    values = {"known" + str(rank): proj[:, :, rank - 1] for rank in RANKS}
    values.update(predicted)
    for count in sorted(set(data["n"])):
        take = data["n"] == count
        y = grades[take, :count]
        w = data["weight"][take]
        check(np.isclose(w.sum(), len(labels)))
        best = choose(y)
        hi = y.max(1)
        for tag, z in values.items():
            x = z[take, :count]
            arg = choose(x)
            dif = np.abs(x - y)
            loss = hi - y[np.arange(len(y)), arg]
            yield dict(
                prefix=int(count),
                method=tag,
                n=len(labels),
                rows=len(x),
                mae=np.average(dif.mean(1), weights=w),
                mse=np.average((dif**2).mean(1), weights=w),
                peak=dif.max(),
                regret=np.average(loss, weights=w),
                suboptimal=np.average(loss > 1e-10, weights=w),
                changed=np.average(arg != best, weights=w),
                largest=loss.max(),
                outside=int(((x < 0) | (x > 1)).sum()),
            )


def oracle(order, grades):
    y = grades[:, order]
    out = np.empty(y.shape, int)
    for i in range(y.shape[-1]):
        k = i - y[:, :, : i + 1][:, :, ::-1].argmax(axis=2)
        out[:, :, i] = order[np.arange(len(order))[None, :], k]
    return out


def trajectory(order, route, grades, polarity, times, abstain, em, extra):
    r = np.arange(len(grades))[:, None, None]
    seen = grades[:, order]
    score = grades[r, route]
    check(seen.shape == score.shape)
    for i in range(score.shape[-1]):
        check(np.all((route[:, :, i, None] == order[None, :, : i + 1]).any(axis=2)))
    best = np.maximum.accumulate(seen, axis=2)
    harm = np.maximum.accumulate(np.maximum.accumulate(score, axis=2) - score, axis=2)
    negative = polarity[r, route]
    exact = em[r, route]
    shifted = np.zeros_like(score, bool)
    discard = np.zeros_like(score, bool)
    changed = np.zeros_like(score, bool)
    shifted[:, :, 1:] = negative[:, :, 1:] != negative[:, :, :-1]
    discard[:, :, 1:] = negative[:, :, :-1] & ~negative[:, :, 1:]
    changed[:, :, 1:] = route[:, :, 1:] != route[:, :, :-1]
    initial = score[:, :, :1]
    details = dict(
        f1=score,
        em=exact,
        improved=score > initial,
        harmed=score < initial,
        falls=harm > 0,
        lost=harm,
        replaced=route != order[None, :, :],
        better=score > seen,
        worse=score < seen,
        regret=best - score,
        missed=best > score,
        abstain=abstain[r, route],
        seconds=times[:, order].cumsum(axis=2),
        em_lost=(np.maximum.accumulate(exact, axis=2) > exact),
        em_ever_lost=np.maximum.accumulate(np.maximum.accumulate(exact, axis=2) > exact, axis=2),
        cue=negative,
        cue_change=shifted,
        cue_drop=discard,
        ever_change=np.maximum.accumulate(shifted, axis=2),
        ever_drop=np.maximum.accumulate(discard, axis=2),
        switch=changed,
    )
    for k, v in extra.items():
        check(k not in details)
        details[k] = v[r, route]
    return {k: v.mean(1) for k, v in details.items()}


def bootstrap(books, scores, comparisons, draws=REPEATS):
    """Resample whole works, retaining each associated question with its original weight."""
    check(draws >= 2000)
    ids, groups = np.unique(books, return_inverse=True)
    names = list(scores)
    check(len(ids) >= 2)
    n = len(books)
    count = np.bincount(groups)
    total = np.stack([np.bincount(groups, weights=scores[k]) for k in names], axis=1)
    rng = np.random.default_rng(SEED)
    sample = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), draws)
    shares = (sample @ total) / (sample @ count)[:, None]
    actual = total.sum(0) / n
    for subject, against, rivals in comparisons:
        check(len(set(rivals)) == len(rivals) and subject not in rivals and len(rivals) > 0)
        j = names.index(subject)
        idx = [names.index(x) for x in rivals]
        b = idx[np.argmax(actual[idx])]
        v = shares[:, j] - shares[:, idx].max(1)
        lo, hi, left, right = np.quantile(v, [0.025, 0.975, 0.025 / 4, 1 - 0.025 / 4])
        diff = total[:, j] - total[:, b]
        yield dict(
            subject=subject,
            against=against,
            methods=len(idx),
            top=names[b],
            n=n,
            mine=actual[j],
            rival=actual[b],
            delta=actual[j] - actual[b],
            lo=lo,
            hi=hi,
            sim_lo=left,
            sim_hi=right,
            wins=int((diff > 1e-10).sum()),
            losses=int((diff < -1e-10).sum()),
            positive=int((v > 1e-12).sum()),
            draws=draws,
            seed=SEED,
        )
