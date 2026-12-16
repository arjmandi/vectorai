"""Separate purchase commitments, model checks and reference-dependent grading."""

from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter

import numpy as np

from .beacon import require
from .beacon_field import SIZE
from .chime import EXACT, NOW, WEIGHT, blind
from .chime_fit import LEVELS, NAMES, calibration, truth
from .chime_policy import FAMILIES, PRIMARY, reader
from .prism_trial import fixed

REFERENCES = {
    "lantern": ("fixed_2", "fixed_15", "source_score_target", "source_force_target"),
    "prism": ("winner_binary", "source_binary", "winner_15_128", "source_15_128"),
    "trail": ("source_paid_target", "source_start15_target"),
}
BASES = ("retrieval_0", "retrieval_1", "locator_1", "learned_1", "retrieval_8")


def queue(rules):
    tests = [PRIMARY]
    for k in rules:
        if k != PRIMARY and (
            k.startswith("fixed_") or k.endswith(("_target", "_at100", "_half", "_strict"))
        ):
            tests.append(k)
    tests += ["blind_" + k + f for k in NAMES for f in ("", "_paid")]
    return [*tests, *(k for v in REFERENCES.values() for k in v), *BASES]


@dataclass(frozen=True)
class Decision:
    mask: np.ndarray
    trace: np.ndarray | None
    bill: np.ndarray | None
    value: np.ndarray | None
    expected: np.ndarray | None
    rounds: np.ndarray


def describe(panel, label, action, result, sec):
    mask = action.mask
    stats = None if result is None else result.initial
    return dict(
        panel=panel,
        method=label,
        n=len(mask),
        reads=int(SIZE[mask].sum()),
        rounds=int(action.rounds.sum()),
        paid=int((mask > 0).sum()),
        net=None if action.value is None else action.value.mean(),
        expected=None if action.expected is None else action.expected.mean(),
        root_cells=None if stats is None else stats.cells.mean(),
        root_lines=None if stats is None else stats.lines.mean(),
        root_pieces=None if stats is None else stats.pieces.mean(),
        root_max_pieces=None if stats is None else int(stats.pieces.max()),
        largest_hull=None if stats is None else int(stats.largest.max()),
        cells=None if result is None else result.visits.mean(),
        lines=None if result is None else result.actions.mean(),
        pieces=None if result is None else result.pieces.mean(),
        seconds=sec,
        mask_sha=sha256(mask.tobytes()).hexdigest(),
        order_sha=""
        if action.trace is None
        else sha256(action.trace.astype("<u4").tobytes()).hexdigest(),
    )


def contrast(panel, label, alt, left, right):
    delta = left.value - right.value
    require(np.min(delta) >= -1e-9, "Dominated optimal policy " + label)
    return dict(
        panel=panel,
        method=label,
        other=alt,
        n=len(left.mask),
        gain=delta.mean(),
        maximum=delta.max(),
        strict=int((delta > 1e-9).sum()),
        sets=int((left.mask != right.mask).sum()),
        first=None if right.trace is None else int(((left.trace & 15) != (right.trace & 15)).sum()),
        paths=None if right.trace is None else int((left.trace != right.trace).sum()),
        difference=(SIZE[left.mask] - SIZE[right.mask]).mean(),
    )


def commit(panel, est, view, raw, rules, verbose=False):
    batch = {}
    receipts = []
    start = perf_counter()
    for key in NAMES:
        price, field = fixed(est, key)
        for force, suffix in ((False, ""), (True, "_paid")):
            t = perf_counter()
            bits, value, count = blind(field, price, force)
            act = Decision(bits, None, None, value, count, (bits > 0).astype(int))
            label = "blind_" + key + suffix
            batch[label] = act
            receipts.append(describe(panel, label, act, None, perf_counter() - t))
    for j, (label, rule) in enumerate(rules.items(), 1):
        begin = perf_counter()
        mask, result = reader(est, view, raw, rule)
        if result is None:
            act = Decision(mask, None, None, None, None, np.ones(len(mask), int))
        else:
            opt = FAMILIES[rule.family][1] != NOW
            initial = result.initial
            require(
                np.all(initial.cells <= 255)
                and np.all(initial.lines <= 8 * 3**7)
                and np.all(initial.pieces <= 6561)
                and np.all(initial.largest <= 256),
                "Impossible state count",
            )
            act = Decision(
                mask,
                result.trace,
                result.billed,
                initial.value[0] if opt else None,
                initial.expected[0] if opt else None,
                SIZE[mask],
            )
        batch[label] = act
        receipts.append(describe(panel, label, act, result, perf_counter() - begin))
        if verbose and j % 16 == 0:
            print(panel, j, label, round(perf_counter() - start, 2), flush=True)
    diagnostics = []
    for label, rule in rules.items():
        name, mode, force = FAMILIES[rule.family]
        act = batch[label]
        if mode == EXACT and not rule.full:
            rivals = [label.replace("_full", "_weight")]
            if label.startswith("fixed_"):
                rivals.extend(
                    (label.replace("_full", "_prior"), "blind_" + name + ("_paid" if force else ""))
                )
            for alt in rivals:
                diagnostics.append(contrast(panel, label, alt, act, batch[alt]))
        if label.startswith("fixed_") and mode in (EXACT, WEIGHT) and rule.level != "direct":
            direct = batch["fixed_" + rule.family + "_direct"]
            require(
                np.array_equal(direct.value, act.value)
                and np.array_equal(direct.expected, act.expected),
                "Response consulted before opening",
            )
    return batch, receipts, diagnostics


def inspect(panel, view, est, raw, source):
    targets = truth(view.y, raw, source)
    for name in NAMES:
        for h in LEVELS:
            times = view.replay(name, h, raw)
            yield dict(
                panel=panel, **calibration(targets[name], name, h, getattr(est, name), times)
            )
