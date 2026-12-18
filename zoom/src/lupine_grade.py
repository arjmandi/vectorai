"""Reference-only comparisons at exact coordinates. Do not use in answer generation."""

import numpy as np

from .almond_panel import READERS
from .caraway_scope import Scope
from .chervil import original_spans
from .chervil_field import METHODS, NO, NULL, PRIMARY, YES, threshold
from .ginkgo import price
from .guten import WIDTHS, check
from .lupine_answer import COLUMNS, INDEX, TAGS

HISTORICAL = tuple(reader + "_" + rule for reader in READERS for rule in METHODS)
DIRECT = np.asarray([not t.endswith(("_half", "_strong")) for t in HISTORICAL])
BASE = HISTORICAL.index("almond_address_" + PRIMARY)
HEAD = ("n", "long", "short", "text", "multi", "verdict")
RAW = ("literal", "multi_found", "screen48", "screen112", "screen224")
GRADE = ("issued", "correct", "multi_right")
FAMILY = tuple(
    tag + "_" + col + "_" + verdict
    for tag in TAGS
    for col in COLUMNS
    for verdict in ("pure", "fallback")
)
MAIN = INDEX * len(COLUMNS) * 2
MODES = ("initial", "refined", "recalibrated")


def header(t):
    return [
        1,
        bool(t.long),
        bool(t.short),
        bool(t.text),
        bool(t.text) and all(len(x) > 1 for x in t.text),
        any(isinstance(x, int) for x in t.short),
    ]


def original(entries, choices, issued, t):
    e = entries[0]
    guard = Scope.make(e.bits, "wide")
    multi = header(t)[4]
    check(choices.shape == issued.shape == (len(READERS), len(METHODS)))
    check(((choices == issued) | (issued == NULL)).all())
    raw = np.zeros((*choices.shape, len(RAW)), bool)
    correct = np.zeros_like(choices, bool)
    cache = {}
    for i, x in enumerate(entries):
        for j in np.unique(choices[i]):
            take = choices[i] == j
            if j < 0:
                check(j in (NULL, NO, YES))
                if j != NULL:
                    correct[i, take] = int(j == YES) in t.short
                continue
            unit = x.unit[j]
            if unit not in cache:
                good = original_spans(e.ids, unit) in t.text
                hit = np.asarray(WIDTHS) >= price(unit, guard) if good else np.zeros(3, bool)
                cache[unit] = [good, good and multi, *hit]
            raw[i, take] = cache[unit]
            correct[i, take] = cache[unit][0]
    accepted = issued != NULL
    right = correct & accepted
    old = np.stack([accepted, right, right & multi], axis=-1).reshape(-1, len(GRADE))
    k = issued.ravel()[BASE]
    verdict = k in (NO, YES)
    return raw.reshape(-1, len(RAW)), old, (verdict, verdict and old[BASE, 1])


def fresh(read, i, t):
    supported = read["sizes"][i]
    correct = np.array(
        [
            bool(k) and tuple(map(tuple, v[:k])) in t.text
            for k, v in zip(supported, read["source"][i], strict=True)
        ],
        bool,
    )
    seen = correct[:, None] & (read["costs"][i, :, None] <= np.asarray(WIDTHS))
    return np.column_stack([correct, correct & header(t)[4], seen])


def calibrate(read, good, total):
    check(len(read["sizes"]) == len(good) == 887)
    return np.array(
        [
            [
                threshold(read["scores"][:, i, j], good[:, i], total, read["sizes"][:, i] > 0)
                for j in range(len(COLUMNS))
            ]
            for i in range(len(TAGS))
        ]
    )


def grade(read, raw, cut, verdict, multi):
    issued = ((read["scores"] >= cut[None, :, :]) & (read["sizes"][:, :, None] > 0)).reshape(
        len(raw), -1
    )
    right = issued & np.repeat(raw[:, :, 0], len(COLUMNS), axis=1)
    answer = np.stack([issued, right], axis=2)
    both = np.repeat(answer, 2, axis=1)
    both[verdict[:, 0], 1::2] = verdict[verdict[:, 0], None, :]
    check((both[:, :, 1] <= both[:, :, 0]).all())
    return np.concatenate([both, (both[:, :, 1] & multi[:, None])[:, :, None]], axis=-1)
