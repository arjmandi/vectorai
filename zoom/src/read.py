"""Decode exact spans. All input lengths and truncations are defined here."""

import numpy as np

# Columns carry a source interval, best span logit, CLS, gap, length and coverage.
START, END, SCORE, NULL, GAP, SIZE, LENGTH, TRUNC = range(8)


def decode(out, tokenization, text, max_tokens=30):
    positions = np.array([i for i, n in enumerate(tokenization.sequence_ids) if n == 1])
    if not len(positions):
        return [0, 0, -1e3, 0, 0, 0, len(out), 1]
    lo, hi = positions[0], positions[-1]
    y = out[lo : hi + 1]
    span = (
        np.lib.stride_tricks.sliding_window_view(
            np.pad(y[:, 1], (0, max_tokens - 1), constant_values=-np.inf), max_tokens
        )
        + y[:, :1]
    )
    best = span.argmax()
    i, j = divmod(int(best), max_tokens)
    a = tokenization.offsets[lo + i][0]
    b = tokenization.offsets[lo + i + j][1]
    while a < b and text[a].isspace():
        a += 1
    while b > a and text[b - 1].isspace():
        b -= 1
    raw = float(span[i, j])
    span[i, j] = -np.inf
    return [
        a,
        b,
        raw,
        out[0].sum(),
        raw - max(-1e3, span.max()),
        j + 1,
        len(out),
        int(tokenization.offsets[hi][1] < len(text.rstrip())),
    ]


class SpanReader:
    def __init__(self, name="reader"):
        from .net import Net

        self.net = Net(name)

    def __call__(self, pairs, batch=16):
        data = self.net.batch(pairs, n=batch, limit=384, detail=True)
        return np.array(
            [decode(out, enc, pairs[i][1]) for i, (out, enc) in enumerate(data)], dtype="f"
        )
