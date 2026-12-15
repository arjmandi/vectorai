"""Exact flip accounting, including surprises outside the proposal list."""

from dataclasses import dataclass

import numpy as np

from .occlusion import DEPTHS, THRESHOLD


@dataclass
class Answers:
    margins: dict
    outside: dict
    matches: dict

    @property
    def true(self):
        return self.margins[12]

    def flips(self, panel):
        return (self.true > THRESHOLD) != (panel.raw > THRESHOLD)

    def verify(self, panel):
        for d in DEPTHS:
            if (
                len(self.margins[d]) != len(panel.keys)
                or len(self.outside[d]) != panel.size
                or len(self.matches[d]) != panel.size
                or (self.matches[d] > np.minimum(self.outside[d], self.outside[12])).any()
                or not np.isfinite(self.margins[d]).all()
            ):
                raise ValueError("Check responses")
        return self


def align(keys, ids, values):
    """No proposal determined by future scores. Save all other positive calls separately."""
    if (
        len(values) != len(ids)
        or np.any(np.diff(ids) <= 0)
        or np.any(np.diff(keys) <= 0)
        or not np.isfinite(values).all()
    ):
        raise ValueError("Bad sparse record")
    take = np.searchsorted(ids, keys)
    if np.any(take >= len(ids)) or not np.array_equal(ids[take], keys):
        raise KeyError("A proposal was not scored")
    extra = values > THRESHOLD
    extra[take] = False
    return values[take], ids[extra]


def targets(panel, records):
    scores = {}
    news = {}
    for d in DEPTHS:
        ptr, ids, values = (records[s + str(d)] for s in ("p", "k", "z"))
        if (
            len(ptr) != panel.size + 1
            or ptr[0] != 0
            or ptr[-1] != len(ids)
            or np.any(np.diff(ptr) < 0)
        ):
            raise ValueError("Mismatched sentences")
        query = []
        outside = []
        for a, b, i, j in zip(panel.ptr[:-1], panel.ptr[1:], ptr[:-1], ptr[1:], strict=True):
            z, others = align(panel.keys[a:b], ids[i:j], values[i:j])
            query.append(z)
            outside.append(others)
        scores[d] = np.concatenate(query)
        news[d] = outside
    counts, matches = {}, {}
    for d in DEPTHS:
        counts[d] = np.asarray(list(map(len, news[d])), "i")
        matches[d] = np.asarray(
            [
                np.intersect1d(i, j, assume_unique=True).size
                for i, j in zip(news[12], news[d], strict=True)
            ],
            "i",
        )
    return Answers(scores, counts, matches).verify(panel)


def combine(answers):
    def join(name):
        return {d: np.concatenate([getattr(a, name)[d] for a in answers]) for d in DEPTHS}

    return Answers(join("margins"), join("outside"), join("matches"))


def fraction(x, y):
    return float(x / y) if y else 0.0


def accounts(panel, ref, proposed, purchased, depth=None):
    """Exact counts for every request. depth supplies any unmodeled gains found by a re-read."""
    initial = panel.raw > THRESHOLD
    changed = ref.flips(panel)
    if (
        proposed.shape != initial.shape
        or proposed.dtype != bool
        or purchased.shape != (panel.size,)
        or purchased.dtype != bool
        or np.any((panel.costs["pairs"] == 0) & purchased)
    ):
        raise ValueError("Invalid decisions")
    if depth is None:
        further = found = np.zeros(panel.size, "i")
    else:
        further, found = ref.outside[depth], ref.matches[depth]
    group = panel.group()

    def total(ind):
        return np.bincount(group[ind], minlength=panel.size)

    original = total(initial)
    appeared = total(changed & ~initial) + ref.outside[12]
    vanished = total(changed & initial)
    rise = np.where(purchased, appeared, total(proposed & ~initial) + further)
    fall = np.where(purchased, vanished, total(proposed & initial))
    new_ok = np.where(purchased, appeared, total(proposed & changed & ~initial) + found)
    old_ok = np.where(purchased, vanished, total(proposed & changed & initial))
    truth = appeared + vanished
    called = rise + fall
    right = new_ok + old_ok
    final = original + appeared - vanished
    output = original + rise - fall
    errors = truth + called - 2 * right
    same = (final + output - errors) // 2
    if (
        (errors < 0).any()
        or (same < 0).any()
        or (right > np.minimum(truth, called)).any()
        or (final + output - errors != 2 * same).any()
        or (same > np.minimum(final, output)).any()
        or (final > panel.costs["pairs"] * 96).any()
    ):
        raise ArithmeticError("Inconsistent positive or negative edits")
    return dict(
        eligible=(panel.costs["pairs"] > 0),
        reads=purchased,
        original=original,
        appears=appeared,
        vanished=vanished,
        truth=truth,
        called=called,
        correct=right,
        errors=errors,
        changed=truth > 0,
        exact_change=(truth > 0) & (errors == 0),
        exact=errors == 0,
        added=rise,
        removed=fall,
        true_add=new_ok,
        true_remove=old_ok,
        final=final,
        returned=output,
        kept=same,
    )


def metrics(rows, subset=None):
    ok = rows["eligible"].copy()
    if subset is not None:
        ok &= subset
    r = {k: int(v[ok].sum()) for k, v in rows.items()}
    f = fraction
    n = r["eligible"]
    return dict(
        **r,
        fraction=f(r["reads"], n),
        precision=f(r["correct"], r["called"]),
        recall=f(r["correct"], r["truth"]),
        f1=f(2 * r["correct"], r["truth"] + r["called"]),
        miss=f(r["errors"], n),
        em=f(r["exact"], n),
        em_changed=f(r["exact_change"], r["changed"]),
        gain_recall=f(r["true_add"], r["appears"]),
        loss_recall=f(r["true_remove"], r["vanished"]),
        output_f1=f(2 * r["kept"], r["final"] + r["returned"]),
    )
