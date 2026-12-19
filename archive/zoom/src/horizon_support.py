"""Verify the stored story keys after serving all questions. Never used to route a read."""

import mlx.core as mx
import numpy as np

from .bary_audit import metrics, require
from .folio_data import KEEP_LEFT, KEEP_RIGHT
from .horizon_menu import SCALES, WIDTHS
from .match_local import padded
from .match_pack import Ragged

PUBLIC = ("raw", "published", "relative", "tangent", "share_1_1", "share_1_4")
SINGLE = ("future_raw", "once", "once_rate", "future_share")
CHECKED = PUBLIC + SINGLE


def subset(smaller, bigger, a, b):
    """Check all valid keys, moving the final protected positions to their true indices."""
    left = smaller.key
    right = bigger.key
    if not (
        len(a) == len(b) == left.shape[0] == right.shape[0]
        and left.shape[1] == max(a)
        and right.shape[1] == max(b)
        and smaller.offset == bigger.offset
        and all(KEEP_LEFT + KEEP_RIGHT < i <= j for i, j in zip(a, b, strict=True))
    ):
        raise ArithmeticError("Non-nested head sizes or offsets")
    i = mx.arange(left.shape[1])[None, :]
    length = mx.array(a)[:, None]
    gap = mx.array(b)[:, None] - length
    remap = mx.where(i < length, mx.where(i < length - KEEP_RIGHT, i, i + gap), 0)
    mapped = mx.take_along_axis(right, remap[:, :, None], axis=1)
    return mx.all((i >= length)[:, :, None] | (left == mapped))


def audit(frames, article):
    groups = {k: [] for k in CHECKED}
    total = 0
    for i, source in enumerate(frames["full"].banks):
        ragged = {k: frames[k].banks[i] for k in (*CHECKED, "low", "high", "wide")}
        if any(not isinstance(v, Ragged) for v in ragged.values()):
            raise ValueError("Check head grouping")
        banks = {k: padded(t) for k, t in ragged.items()}
        tests = [mx.array_equal(frames["angle"].banks[i].key, frames["response"].banks[i].key)]
        for row, name in enumerate(SCALES[:-1]):
            other = SCALES[row + 1]
            tests.append(subset(banks[name], banks[other], ragged[name].sizes, ragged[other].sizes))
            total += sum(ragged[name].sizes)
        for k in CHECKED:
            basis = "raw" if k in PUBLIC else "future_raw"
            lengths = ragged[k].sizes
            if lengths != ragged[basis].sizes:
                raise ArithmeticError("Comparison changed the selected lengths")
            score = metrics(source, banks[basis], banks[k], lengths, False, k == basis)
            groups[k].append(score)
        mx.eval(tests, [g[-1] for g in groups.values()])
        if not bool(mx.stack(tests).all()):
            raise ArithmeticError("Selected keys changed")
    result = []
    for name in CHECKED:
        a = np.array(mx.stack(groups[name])).astype(float)
        if not np.isfinite(a).all() or not (a[:, :3] == 1).all():
            raise ArithmeticError("Keys or protected coordinates changed")
        result.append(
            dict(
                article=article,
                name=name,
                positions=int(a[:, 3].sum()),
                outside=int(a[:, 4].sum()),
                heads_outside=int(a[:, 5].sum()),
                original=float(a[:, 6].max()),
                peak=float(a[:, 7].max()),
                low=float(a[:, 8].min()),
                high=float(a[:, 9].max()),
            )
        )
    return result, total


def verify(x):
    scale = 6 if x["short"] else 1
    counts = [288 * (w // scale + KEEP_LEFT + KEEP_RIGHT) for w in WIDTHS]
    if x["nested"] != sum(counts[:-1]):
        raise ArithmeticError("Invalid nested key count")
    for count, k in zip(counts, SCALES, strict=True):
        if x["writer"]["methods"][k]["useful"] != count:
            raise ArithmeticError("Wrong positions in the nested support")
    require(x["audit"], CHECKED, x["article"], 192 // scale * 288)
