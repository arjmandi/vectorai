"""Learn a sparse support from current embeddings only, before fitting the coefficients."""

import numpy as np
import spectral as law
from innovation import Basis, compress, encode, mode_count
from machine import attributes, words
from phase_fit import ranking
from static import kmeans


def transitions(a, b):
    return np.column_stack(
        [
            np.eye(k + 1)[x + 1] - np.eye(k + 1)[y + 1]
            for x, y, k in zip(a.T, b.T, attributes.WIDTHS, strict=True)
        ]
    )


def assign(v, idx, n, k):
    out = np.zeros(n, int)
    if not len(idx):
        return out
    x = v[idx]
    types, assignment = np.unique(x, axis=0, return_inverse=True)
    if len(types) > k:
        _, _, assignment = kmeans(x, k, seed=95342)
        assignment = np.unique(assignment, return_inverse=True)[1]
    out[idx] = 1 + assignment
    return out


def harmonic(y, rank):
    return law.expand(law.transform(y)[rank], rank, len(y))


def candidates(y, score, head, fields, cap, options):
    n = len(y)
    empty = np.zeros(n, int)
    full = mode_count(cap, empty)
    yield "global", Basis(np.sort(score[:full]), empty)
    for count in options["base"]:
        size = min(count, full)
        estimate = harmonic(y, score[:size])
        pred, _ = attributes.infer(estimate, head)
        mask = np.flatnonzero((fields != pred).any(axis=1))
        if not len(mask):
            continue
        diff = transitions(fields, pred)
        for k in options["modes"]:
            labels = assign(diff, mask, n, k)
            m = mode_count(cap, labels)
            if m < 9:
                continue
            try:
                basis = Basis(np.sort(score[:m]), labels)
            except ValueError:
                continue
            yield f"attr-{size}-{k}", basis


def estimate_risk(x, estimate, fields, head, word, slots, objective):
    sse = np.sum((estimate - x) ** 2)
    err = sse / (np.sum(x * x) + sse)
    if objective == "state":
        return err
    pred, _ = attributes.infer(estimate, head)
    changed = (fields != pred).any(axis=1)
    reversals = (fields[:, 0] == 1) != (pred[:, 0] == 1)
    word_ids = words.predict(estimate, word)
    wording = (word_ids != slots).sum() / max(1, np.sum((word_ids != 0) | (slots != 0)))
    if objective == "meaning":
        return 0.72 * changed.mean() + 0.18 * reversals.mean() + 0.07 * wording + 0.03 * err
    if objective == "literal":
        return 0.2 * changed.mean() + 0.1 * reversals.mean() + 0.6 * wording + 0.1 * err
    raise ValueError("Invalid purpose")


def inspect(y, head, word, cap, objective, options):
    fields, _ = attributes.infer(y, head)
    score = ranking(y, fields, word)["state" if objective == "state" else "zoom"]
    slots = words.predict(y, word)
    best = None
    for name, basis in candidates(y, score, head, fields, cap, options):
        theta = basis.analyze(y) / law.A
        _, rounded = law.quantize(theta, 4)
        proxy = law.A * basis.expand(rounded)
        objective_value = estimate_risk(y, proxy, fields, head, word, slots, objective)
        if best is None or objective_value < best[0]:
            best = (objective_value, name, basis)
    return best


def package(y, basis, family, cap, objective):
    coef = basis.fit(y, family)
    wire = encode(basis, coef, family, cap, ("meaning", "literal", "state").index(objective))
    return wire, dict(
        global_modes=basis.r,
        local_modes=basis.k,
        sites=int(np.count_nonzero(basis.labels)),
        support_bytes=len(compress(basis.labels)),
        smallest=basis.min_eigen,
    )
