"""Train the eight-state nonoverlap model with a balanced log-space scan."""

import mlx.core as mx

# The table's rows indicate the old state and its columns the new state.
# States 0..3 have closed intervals only. States 4..7 have an open one too.
IMPOSSIBLE = -1.0e20


def pattern():
    index = [[1] * 8 for _ in range(8)]
    for c in range(4):
        d = min(3, c + 1)
        index[c][c] = index[4 + c][4 + c] = 0
        index[c][4 + c] = 2
        index[4 + c][d] = 3
        index[c][d] = 4 if d != c else 5
    return index


def transfer(scores, valid):
    if (
        scores.ndim != 3
        or scores.shape[-1] != 2
        or valid.shape != scores.shape[:2]
        or scores.shape[1] < 1
    ):
        raise ValueError("Check endpoint dimensions")
    x = scores.astype(mx.float32)
    a, b = x[:, :, 0], x[:, :, 1]
    z = mx.zeros_like(a)
    pair = a + b
    entries = mx.stack([z, z + IMPOSSIBLE, a, b, pair, mx.logaddexp(z, pair)], axis=-1)
    select = mx.array(pattern())
    mat = mx.take(entries, select, axis=-1)
    eye = mx.where(mx.eye(8, dtype=mx.bool_), 0.0, IMPOSSIBLE)
    return mx.where(valid[..., None, None], mat, eye)


def partitions(scores, valid):
    m = transfer(scores, valid)
    while m.shape[1] > 1:
        even = 2 * (m.shape[1] // 2)
        left = m[:, :even:2, :, :, None]
        right = m[:, 1:even:2, None, :, :]
        product = mx.logsumexp(left + right, axis=-2)
        m = mx.concatenate([product, m[:, -1:]], axis=1) if m.shape[1] > even else product
    return m[:, 0, 0, :4]


def gather(x, c):
    return mx.take_along_axis(x, c[:, None], axis=1)[:, 0]


def losses(scores, logits, valid, marked, counts):
    """Three unscaled losses per example. Count uses unnormalized source intervals."""
    if (
        logits.shape != (valid.shape[0], 4)
        or marked.shape != scores.shape
        or counts.shape != (valid.shape[0],)
    ):
        raise ValueError("Check target shapes")
    z = partitions(scores, valid)
    cls = mx.minimum(counts, 3)
    head = mx.where(
        mx.arange(4)[None, :] <= valid.sum(1)[:, None], logits.astype(mx.float32), IMPOSSIBLE
    )
    truth = (marked * scores.astype(mx.float32)).sum((1, 2))
    joint = mx.logsumexp(z, axis=1) - truth
    conditional = gather(z, cls) - truth
    count = mx.logsumexp(head, axis=1) - gather(head, cls)
    return mx.stack([joint, conditional, count], axis=-1)


def criterion(loss, counts):
    return (
        0.5 * (loss[:, 0] + loss[:, 1]) * mx.rsqrt(mx.maximum(counts, 1).astype(mx.float32))
        + loss[:, 2]
    )
