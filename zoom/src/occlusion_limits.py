"""After grading only. What could perfect foresight fix with the same purchased reads?"""

import numpy as np

from .occlusion_decide import quota, top
from .occlusion_scores import fraction


def foresight(rows, share):
    ok = rows["eligible"]
    n = quota(ok, share)
    changed = rows["truth"]
    true = rows["correct"]
    fp = rows["called"] - true
    fn = changed - true
    if np.any((fp < 0) | (fn < 0)) or np.any(rows["reads"]):
        raise ValueError("An uncorrected prediction is required")
    total = int(changed[ok].sum())
    tp = int(true[ok].sum())
    mistakes = int(fp[ok].sum())
    missed = int(fn[ok].sum())
    percent = fraction(n, int(ok.sum()))

    def rate(t, surplus):
        return fraction(2 * t, total + t + surplus)

    value = 1.0
    for _ in range(64):
        keys = (2 - value) * fn + value * fp
        take = top(keys, ok, n)
        best_tp = tp + int(fn[take].sum())
        best_fp = mistakes - int(fp[take].sum())
        best = rate(best_tp, best_fp)
        if abs(value - best) < 1e-14:
            break
        value = best
    else:
        raise ArithmeticError("Best repair did not converge")
    best_found = tp + int(fn[top(fn, ok, n)].sum())
    good = int((rows["exact"] & ok).sum())
    return dict(
        cap=n,
        initial_f1=rate(tp, mistakes),
        initial_recall=fraction(tp, total),
        random_f1=rate(tp + percent * missed, (1 - percent) * mistakes),
        random_recall=fraction(tp + percent * missed, total),
        random_em=fraction(good + percent * (ok.sum() - good), ok.sum()),
        limit_f1=best,
        recall_at_limit=fraction(best_tp, total),
        limit_recall=fraction(best_found, total),
        limit_em=min(fraction(good + n, ok.sum()), 1.0),
        min_perfect=int(ok.sum() - good),
        min_recall95=reads_needed(fn[ok], total),
    )


def reads_needed(fn, truth):
    """Minimum exact calls for 95% recall. Count all unproposed missed appearances."""
    allowed = int(truth) // 20
    gaps = np.r_[int(fn.sum()), int(fn.sum()) - np.sort(fn)[::-1].cumsum()]
    return int(np.flatnonzero(gaps <= allowed)[0])
