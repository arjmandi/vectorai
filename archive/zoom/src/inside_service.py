"""Coordinates and invoicing for the two possible continuations of a paid interval."""

from dataclasses import dataclass

import numpy as np

from .focus_path import Focus, round_width
from .inside_route import Exit, score_head


@dataclass(frozen=True)
class Schedule:
    layer: int
    kind: str
    epoch: int
    width: int
    way: str
    threshold: float
    gap: float

    def __post_init__(self):
        if (
            self.kind not in ("input", "joint", "token", "flow")
            or self.epoch not in (4, 8, 16)
            or self.layer not in (4, 6, 8)
            or self.width < 0
            or type(self.width) is not int
            or self.width
            and self.way == "always"
            or self.width == 0
            and self.way == "never"
        ):
            raise ValueError("Check continuation rule")
        self.gate()

    def gate(self):
        return Exit(self.way, self.threshold, self.gap)

    def cut(self):
        return Focus((self.layer,), ((self.width,),)) if self.width else Focus()

    def file(self):
        return f"future-{self.layer}-{self.kind}-{self.epoch}.safetensors"


def features(layout, logs):
    """Align the original two-channel prior with this exact paid window. No external padding."""
    if layout.cuts or len(logs) != len(layout.ids):
        raise ValueError("Forecast expects a full ordered window")
    p = np.zeros((*layout.ids.shape, 2), "f")
    for (i, s, t, _, a), z in zip(layout.regions, logs, strict=True):
        if a < 0 or t <= s or a + t - s > len(z) or z.shape[1] < 2:
            raise ValueError("Invalid address map")
        p[i, s:t] = z[a : a + t - s, :2]
    return p


def remaining(layout, prediction, indices, rule):
    """A gather from original hidden rows. Never renumber surviving context positions in the model."""
    ix = np.asarray(indices)
    if (
        ix.ndim != 1
        or ix.dtype.kind not in "iu"
        or not len(ix)
        or np.any(ix < 0)
        or np.any(ix >= len(layout.ids))
        or np.any(ix[1:] <= ix[:-1])
        or len(rule.at) > 1
        or rule.method != "joint"
        or not rule.bridge
        or layout.cuts
        or prediction.shape != (*layout.ids.shape, 2)
    ):
        raise ValueError("Check pending rows")
    r = layout.regions[ix].copy()
    r[:, 0] = np.arange(len(r))
    m = layout.ids.shape[1]
    if not rule.at:
        return r, {}, m, 0.0
    path = np.stack(
        [rule.get(prediction[i, s:t])[0] for i, (_, s, t, _, _) in zip(ix, r, strict=True)]
    )
    old = r[:, 2].copy()
    left, right = path[:, :2].astype("i").T
    if np.any((left < 0) | (left >= right) | (right > old - r[:, 1])):
        raise ArithmeticError("Invalid continuation")
    r[:, 4] += left
    end = r[:, 2] = r[:, 1] + right - left
    width = round_width(end + 1)
    j = np.arange(width, dtype="i")[None, :]
    pointer = np.where(j < r[:, 1, None], j, j + left[:, None])
    pointer = np.where(j == end[:, None], old[:, None], pointer)
    valid = j <= end[:, None]
    return (
        r,
        {rule.at[0]: (np.where(valid, pointer, 0).astype("i"), valid)},
        width,
        float(path[:, 2].sum()),
    )


def bill(layout, route, still, after, capture):
    """Count projections for **executed** padded rows. Include full QKV on the bridge layer."""
    n, m = layout.ids.shape
    if not (0 <= still <= n and 0 <= after <= m and (still > 0) == (after > 0)):
        raise ValueError("Check residual bill")
    front = n * m * route.layer
    tail = still * after * (12 - route.layer)
    qkv = front + tail + still * (m - after)
    dot = front * m + tail * after + still * after * (m - after)
    return dict(
        pairs=n,
        raw=layout.paid,
        padded=n * m,
        states=front + tail,
        qkv=qkv,
        dots=dot,
        linear=9 * (front + tail) + 3 * qkv,
        front=n * m,
        peak=n * m,
        final=still * after,
        measured=still if route.width else 0,
        captured=capture,
        exited=n - still,
        forecast=float(n * score_head(m)),
        remaining=still,
    )
