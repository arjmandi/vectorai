"""Separate a restricted menu, misselection and incompatible objectives. Diagnostic only."""

import numpy as np

from .guten import WIDTHS, check
from .peony import TOL, feasible, intersect, whole_best


def meet(g, flags, one=None):
    v = g.restrict(flags)
    if one is None:
        return bool(v[0].any())
    return any(b.any() for b in intersect(v, one))


def relative(g, hit, score, primary):
    success = []
    either = []
    all_answer = []
    all_hit = []
    both = []
    result = {}
    for h, (x, y) in enumerate(zip(hit, score, strict=True)):
        a, b = x[primary[h]], y[primary[h]]
        ok = (x >= a) & (y + TOL >= b)
        fg = y > b + TOL
        hg = x > a
        success.append(ok)
        either.append(hg | fg)
        all_answer.append(ok & fg)
        all_hit.append(ok & hg)
        both.append(fg & hg)
    result["dominates"] = meet(g, success, either)
    result["better_f1_everywhere"] = meet(g, all_answer)
    result["better_hit_everywhere"] = meet(g, all_hit)
    result["strict_both_everywhere"] = meet(g, both)
    return {k: int(v) for k, v in result.items()}


def sealed(g, hit, score, primary):
    g.verify(hit)
    g.verify(score)
    check(all(((x == 0) | (x == 1)).all() for x in hit))
    check(all(((x >= 0) & (x <= 1)).all() for x in score))
    check((g.paths == primary).all(1).any())
    check(
        all(
            np.all((x[:, None] <= y[None, :]) | ~e)
            for x, y, e in zip(hit[:-1], hit[1:], g.edges, strict=True)
        )
    )

    def direct(v):
        return float(sum(a[i] for i, a in zip(primary, v, strict=True)))

    h = int(direct(hit))
    f = direct(score)
    free_hit = int(sum(x.max() for x in hit))
    free_answer = sum(a.max() for a in score)
    hmask = whole_best(hit)
    fmask = whole_best(score)
    independent_with_hits = sum(a[m].max() for a, m in zip(score, hmask, strict=True))
    existing_h = g.on_paths(hit).sum(1)
    existing_y = g.on_paths(score).sum(1)
    original_hit = existing_h.max()
    original_answer = existing_y.max()
    original_both = existing_y[existing_h == original_hit].max()
    # Increasing support by one exceeds the largest possible change of three F1 points.
    nested_hit = int(g.total(hit))
    nested_answer = g.total(score)
    lex = g.total(tuple(x * 4 + y for x, y in zip(hit, score, strict=True)))
    nested_both = lex - 4 * nested_hit
    check(h <= original_hit <= nested_hit <= free_hit <= 3)
    check(
        f <= original_answer + TOL
        and original_answer <= nested_answer + TOL
        and nested_answer <= free_answer + TOL
    )
    check(nested_both >= -TOL and nested_both <= nested_answer + TOL)
    check(original_hit != nested_hit or original_both <= nested_both + TOL)
    joint = g.total(score, hmask)
    hit_possible = np.isfinite(joint)
    check(hit_possible == (nested_hit == free_hit))
    if hit_possible:
        check(abs(joint - nested_both) < TOL)
    mono = g.total(score, monotone=True)
    strict = g.total(score, hmask, True)
    drop = g.drop(score)
    both_drop = g.drop(score, hmask)
    check(0 <= drop <= 1 and np.isfinite(mono) == (drop <= TOL))
    check(np.isfinite(strict) == (both_drop <= TOL))
    check(np.isfinite(both_drop) == hit_possible)
    all_scores = feasible(g, fmask)
    check((not all_scores or abs(nested_answer - free_answer) <= 3 * TOL))
    return dict(
        n=1,
        paths=g.count(),
        registered=len(g.paths),
        primary_f1=f,
        primary_hits=h,
        free_f1=free_answer,
        free_hits=free_hit,
        free_hit_f1=independent_with_hits,
        existing_f1=original_answer,
        existing_hits=original_hit,
        existing_hit_f1=original_both,
        nested_f1=nested_answer,
        nested_hits=nested_hit,
        nested_hit_f1=nested_both,
        switch_help=int(nested_answer > original_answer + TOL),
        switch_hits=int(nested_hit > original_hit),
        tradeoff=int(nested_both + TOL < nested_answer),
        all_hits=int(hit_possible),
        all_peaks=int(all_scores),
        all_both=int(feasible(g, intersect(hmask, fmask))),
        jointly_scored=joint if hit_possible else 0.0,
        joint_or_primary=joint if hit_possible else f,
        stable=int(np.isfinite(mono)),
        stable_f1=mono if np.isfinite(mono) else 0.0,
        stable_or_primary=mono if np.isfinite(mono) else f,
        stable_all=int(np.isfinite(strict)),
        stable_all_f1=strict if np.isfinite(strict) else 0.0,
        stable_all_or_primary=strict if np.isfinite(strict) else f,
        worst_drop=drop,
        worst_drop_all=both_drop if hit_possible else 0.0,
        **relative(g, hit, score, primary),
    )


def widths(g, hit, score, answers, primary):
    viable = g.restrict(g.all_nodes())
    out = []
    for h in range(len(WIDTHS)):
        x, y = hit[h], score[h]
        i = primary[h]
        best = y.max()
        support = x.max()
        gap = best - y[x == support].max()
        out.append(
            dict(
                n=1,
                nodes=len(x),
                viable=viable[h].sum(),
                replies=len(set(answers[h])),
                primary_hits=x[i],
                primary_f1=y[i],
                any_hit=support,
                all_hit=x.min(),
                f1_high=best,
                f1_low=y.min(),
                f1_hit_loss=gap,
                conflict=int(gap > TOL),
                answers_change=int(len(set(answers[h])) > 1),
                grades_change=int(y.min() + TOL < best),
                exact_possible=int(best >= 1 - TOL),
                any_positive=int(best > TOL),
                possible_nested=y[viable[h]].max(),
                possible_hit=x[viable[h]].max(),
                missed_all=int(x[i] == 0 and support == 1),
                worse_than_available=int(y[i] + TOL < best),
            )
        )
    return out
