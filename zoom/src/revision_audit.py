"""Independent accounting of which changed decisions determine the value of a review."""

import numpy as np

from .revision_area import HIGH, LOW

TERMS = ("add_name", "drop_name", "go_silent", "stop_silence")


def finite_case():
    gold = np.array([1] * 7 + [0] * 3 + [1] * 3 + [0] * 7)
    before = np.array([0.7] * 10 + [0.3] * 10)
    after = np.full(20, 0.5)
    after[[7, 8]] = 0
    after[[10, 11]] = 1
    rows = []
    for name, p in (("local", before), ("full", after)):
        for score in np.unique(p):
            cell = gold[p == score]
            if abs(cell.mean() - score) > 1e-14:
                raise ArithmeticError("Wrong calibration cells")
        expected = np.where(p > 0.5, after, 1 - after)
        rows.append(
            dict(
                method=name,
                n=len(gold),
                brier=np.mean((p - gold) ** 2),
                correct=np.sum((p > 0.5) == gold),
                expected=expected.sum(),
            )
        )
    return rows


def midpoint(a, b, gold):
    # Slopes are constant as long as neither display changes. Count both decisions
    # directly at one interior point rather than integrating the exposure vectors.
    sites = sorted({LOW, HIGH, *[float(v) for m in (a, b) for v in m.release if LOW < v < HIGH]})
    total = np.zeros(4)
    for left, right in zip(sites[:-1], sites[1:], strict=True):
        t = (left + right) / 2
        for offset, m in enumerate((a, b)):
            chosen = m.decision(t)
            charge = t * max(1, len(chosen))
            est = sum(b.mapping[k] for k in chosen) if chosen else b.e
            real = len(gold & chosen) + int(not gold and not chosen)
            total[offset] += (right - left) * (est - charge)
            total[2 + offset] += (right - left) * (real - charge)
    return total / (HIGH - LOW), len(sites) - 1


def split(a, b, gold):
    if not a.mapping.keys() <= b.mapping.keys():
        raise ValueError("Incompatible menus")
    factors = np.zeros((4, 4))
    old = dict(zip(a.names, a.exposure.shown, strict=True))
    for k, t, p in zip(b.names, b.exposure.shown, b.p, strict=True):
        diff = t - old.get(k, 0.0)
        j = int(diff < 0)
        factors[j] += [float(diff != 0), abs(diff), abs(diff) * p, abs(diff) * (k in gold)]
    diff = b.exposure.silence - a.exposure.silence
    factors[2 + int(diff < 0)] = [
        float(diff != 0),
        abs(diff),
        abs(diff) * b.e,
        abs(diff) * int(not gold),
    ]
    closed = np.array([a.value(b), b.value(), a.value(gold), b.value(gold)])
    direct, n = midpoint(a, b, gold)
    error = np.max(np.abs(closed - direct))
    model = closed[1] - closed[0]
    real = closed[3] - closed[2]
    residue = np.array([1, -1, 1, -1]) @ (factors[:, 3] - factors[:, 2])
    if error > 1e-10 or abs(real - model - residue) > 1e-10 or model < -1e-10:
        raise ArithmeticError("The accounts do not balance")
    return factors, np.array([model, real, residue, n, error])


def aggregate(factors, values, weights):
    count = weights.sum()
    if not count > 0:
        raise ValueError("No requests")
    totals = np.einsum("i,ijk->jk", weights, factors)
    estimated, real, residual, segments = weights @ values[:, :4]
    lines = []
    for i, (events, mass, predicted, observed) in enumerate(totals):
        lines.append(
            dict(
                kind=TERMS[i],
                events=events,
                exposure=mass,
                expected=predicted,
                hits=observed,
                predicted_fraction=predicted / mass if mass > 0 else "",
                observed_fraction=observed / mass if mass > 0 else "",
                residual=(-1) ** i * (observed - predicted),
            )
        )
    if abs(sum(r["residual"] for r in lines) - residual) > 1e-8:
        raise ArithmeticError("Lost mass")
    return lines, dict(
        n=count,
        estimated=estimated,
        real=real,
        residual=residual,
        exposure=totals[:, 1].sum(),
        segments=segments,
        max_error=values[weights > 0, 4].max(),
    )
