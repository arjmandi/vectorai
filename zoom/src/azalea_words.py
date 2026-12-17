"""Linear out-of-book readouts of conventional attention and its response to masking."""

import numpy as np

from .azalea import STEPS, channels

KINDS = ("direct", "slope", "joint")
CUT = 304
INPUTS = 424
OUTPUTS = 4
LAMBDA = 0.25
FOLDS = 4


def matrix(values):
    if values.ndim != 2 or len(values) < 1 or not np.isfinite(values).all():
        raise ValueError("Invalid attention measurements")
    direct, h, marginal = channels(values.astype("f"))
    if (direct < 0).any() or (marginal[..., 1] < 0).any():
        raise ValueError("Negative probabilities or variation")
    attention = np.log1p(2048 * direct).reshape(len(direct), -1)
    signs = np.arcsinh(4096 * marginal).reshape(len(direct), -1)
    return np.column_stack((attention, h, signs))


def coordinates(book):
    n = np.diff(book["ptr"])
    if (n < 1).any() or not np.array_equal(n, book["hi"] - book["lo"]):
        raise ValueError("Wrong number of word rows")
    group = np.repeat(np.arange(len(n)), n)
    word = np.arange(len(group)) + np.repeat(book["lo"] - book["ptr"][:-1], n)
    return group, word


def targets(book, task):
    group, pos = coordinates(book)
    sizes = np.diff(book["ptr"])
    if len(task.spans) * STEPS != len(sizes):
        raise ValueError("Wrong request count")
    y = np.zeros((len(pos), OUTPUTS), "f")
    for j, spans in enumerate(task.spans):
        view = slice(book["ptr"][j * STEPS], book["ptr"][(j + 1) * STEPS])
        location = pos[view]
        for a, b, _ in spans:
            if not 0 <= a < b <= task.n:
                raise ValueError("Unknown reference")
            y[view, 0] = np.maximum(y[view, 0], (a <= location) & (location < b))
            y[view, 1] = np.maximum(y[view, 1], np.exp(-np.abs(location - a) / 3))
            y[view, 2] = np.maximum(y[view, 2], np.exp(-np.abs(location + 1 - b) / 3))
    y[:, 3] = y[:, 0] - (np.bincount(group, weights=y[:, 0]) / sizes)[group]
    return y


def cross(x, y):
    if x.shape != (len(y), INPUTS) or y.shape != (len(x), OUTPUTS) or not np.isfinite(y).all():
        raise ValueError("Invalid regression design")
    z = np.column_stack([np.ones(len(x)), x, y])
    return z.T @ z


def ridge(cov, kind, penalty=LAMBDA):
    if (
        cov.shape != (INPUTS + OUTPUTS + 1,) * 2
        or not np.isfinite(cov).all()
        or cov[0, 0] < 1
        or penalty <= 0
    ):
        raise ValueError("Invalid matrix or normalization")
    if kind not in KINDS:
        raise ValueError(kind)
    scale = cov[0, 0]
    means = cov[0, 1:] / scale
    second = cov[1:, 1:] / scale - np.outer(means, means)
    sel = np.arange(INPUTS)
    if kind == "direct":
        sel = sel[:CUT]
    elif kind == "slope":
        sel = sel[CUT:]
    sq = np.maximum(np.diag(second)[sel], 1e-8)
    penalty_matrix = np.diag(sq * penalty)
    weight = np.zeros((INPUTS + 1, OUTPUTS))
    weight[1 + sel] = np.linalg.solve(
        second[np.ix_(sel, sel)] + penalty_matrix, second[sel, INPUTS:]
    )
    weight[0] = means[INPUTS:] - means[:INPUTS] @ weight[1:]
    return weight


def fits(books, folds=FOLDS):
    if len(books) < folds or folds < 2:
        raise ValueError("Expected multiple training folds")
    all_fits = []
    for hold in range(-1, folds):
        z = sum(x for j, x in enumerate(books) if j % folds != hold)
        all_fits.append(np.stack([ridge(z, k) for k in KINDS]))
    return np.stack(all_fits)


def probe(x, weights):
    if x.shape != (len(x), INPUTS) or weights.shape != (len(KINDS), INPUTS + 1, OUTPUTS):
        raise ValueError("Unexpected projection dimensions")
    v = np.stack([x @ w[1:] + w[0] for w in weights], axis=1)
    if not np.isfinite(v).all():
        raise ArithmeticError("Nonfinite projection")
    return v.astype("<f4")


def diagnostics(book, y, pred):
    ptr = book["ptr"]
    hits = y[:, 0] > 0
    rows = []
    for i, tag in enumerate(KINDS):
        score = pred[:, i, 0]
        correct = best = any_word = local = eligible = 0
        local_centered = 0
        for first in range(0, len(ptr) - 1, STEPS):
            question = slice(ptr[first], ptr[first + STEPS])
            correct += int(hits[question][score[question].argmax()])
            any_word += int(hits[question].any())
            ok = False
            for j in range(first, first + STEPS):
                sl = slice(ptr[j], ptr[j + 1])
                if not hits[sl].any():
                    continue
                eligible += 1
                match = bool(hits[sl][score[sl].argmax()])
                local += int(match)
                ok |= match
                local_centered += int(hits[sl][pred[sl, i, 3].argmax()])
            best += int(ok)
        if not (
            0 <= correct <= best <= any_word <= (len(ptr) - 1) // STEPS
            and best <= local <= eligible
        ):
            raise ArithmeticError("Inconsistent diagnostics")
        rows.append(
            dict(
                method=tag,
                all=(len(ptr) - 1) // STEPS,
                present=any_word,
                pick=correct,
                one_of_eight=best,
                eligible=eligible,
                within=local,
                centered=local_centered,
                words=len(y),
                positive=int(hits.sum()),
            )
        )
    return rows
