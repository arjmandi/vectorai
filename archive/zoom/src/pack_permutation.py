"""Separate order, threshold, sign and screen instability for packed evidence."""

import numpy as np


def difference(book, a, b, tau):
    """Count altered replies per document and topic. Reuse coordinates only within a document."""
    p, v, z = a
    q, w, y = b
    shape = (book.ptr[-1], len(book.keys))
    for u, s, visible in (a, b):
        if (
            u.shape != shape
            or s.shape != shape
            or visible.shape != (3, *shape)
            or not np.isfinite(u).all()
            or visible.dtype != np.bool_
            or not np.all((s == 1) | (s == 2))
            or not np.all(visible[:-1] <= visible[1:])
        ):
            raise ValueError("Check ordered evidence")
    if len(book) == 0 or np.any(np.diff(book.ptr) <= 0):
        raise ValueError("Every document must contain a source segment")
    if not 0 <= tau <= 1:
        raise ValueError("Invalid threshold")

    def any_item(m):
        return np.logical_or.reduceat(m, book.ptr[:-1], axis=0)

    lhs, rhs = p >= tau, q >= tau
    positive = lhs != rhs
    signed = (v != w) & lhs & rhs
    flips = any_item(positive)
    sign_flips = any_item(signed)
    screens = np.array([any_item(i != j) for i, j in zip(z, y, strict=True)])
    changed = screens.any(0)
    # A sign is serialized even for a segment that is visible only in an expandable level.
    payload_labels = any_item((v != w) & (lhs | z[-1]) & (rhs | y[-1]))
    report = flips | changed | payload_labels
    error = np.abs(p - q)
    return dict(
        assignments=p.size,
        requests=flips.size,
        cards=screens.size,
        error_max=error.max(),
        error_mean=error.mean(),
        over_1e3=(error > 1e-3).sum(),
        crossings=positive.sum(),
        polarity=signed.sum(),
        positive_pairs=flips.sum(),
        polarity_pairs=sign_flips.sum(),
        signed_pairs=(flips | sign_flips).sum(),
        visible_pairs=changed.sum(),
        card_changes=screens.sum(),
        returned_pairs=report.sum(),
        documents=report.any(1).sum(),
        **{f"level_{n}": x.sum() for n, x in zip((48, 112, 224), screens, strict=True)},
    )


def consensus(a, b):
    """A two-order diagnostic from the information retained in both service traces."""
    p, v, _ = a
    q, w, _ = b
    # The trace does not store raw class logits. Average the evidence scores.
    # Predict the sign of the higher evidence score, with a symmetric tie break.
    return (p + q) / 2, np.where(p == q, np.minimum(v, w), np.where(p > q, v, w))


def arrange(groups, n, k):
    """Check that the reference permutation is a partition for each document."""
    if len(groups) != n:
        raise ValueError("Reference must supply each document exactly once")
    for row in groups:
        if not all(row) or sorted(i for g in row for i in g) != list(range(k)):
            raise ValueError("Invalid claim partition")
    return groups
