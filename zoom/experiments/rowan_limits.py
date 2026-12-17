"""Diagnostic only. Oracle saliency and endpoint scores come from the complete teacher."""

import sys
import time
from collections import defaultdict

import mlx.core as mx
import numpy as np

from src.net import Net
from src.rowan import LEVELS, SOFT, channels, check, response, retain, scores
from src.rowan_data import Source
from src.rowan_field import full, reference, shortened
from src.velocity_store import check_seals

from .common import write


def compute(net, bank, ix):
    x = bank.batch(ix)
    _, ref, attention, gradient = reference(net, x)
    channel = channels(gradient, attention, x.doc)
    base = full(net, x, np.zeros_like(x.ids, float))
    before = response(base, x.doc)[0]
    target = x.choose(base)
    grad = gradient.astype(float).sum(1)
    per_word = scores(x, ref, channel, bank.random(ix, x))
    for mode, s in per_word.items():
        seen = np.zeros_like(x.doc)
        for level in LEVELS:
            keep = retain(s, x.doc, level)
            check(not (seen & ~keep).any())
            seen = keep
            drop = x.doc & ~keep
            kept = x.surviving(keep, target)
            forced = x.choose(base, keep)
            same_first = np.all(forced[:, 1:3] == target[:, 1:3], axis=1)
            check(np.array_equal(kept, same_first))
            gate = -1.0e4 * drop
            v = full(net, x, gate)
            small = shortened(net, x, keep)
            actual = x.choose(small, keep)
            masked = x.choose(v, keep)
            valid = (x.valid & ~drop)[:, :, None]
            shift = np.where(valid, np.abs(small - v), 0.0).max((1, 2))
            same = np.all(actual[:, 1:3] == target[:, 1:3], axis=1)
            check(not (same & ~kept).any())
            preserved = np.all(actual[:, 1:3] == masked[:, 1:3], axis=1)
            start = target[:, 1] == actual[:, 1]
            end = target[:, 2] == actual[:, 2]
            fixed = response(v, x.doc)[0]
            cut = response(small, keep)[0]
            delta = dict(
                same=same,
                possible=kept,
                lost=~kept,
                context=kept & ~same,
                first=start,
                last=end,
                physical=preserved,
                max_difference=shift,
                pool=np.abs(fixed - before),
                visible=np.abs(cut - before),
                restricted=np.abs(response(base, keep)[0] - before),
                signed=fixed - before,
                tokens=keep.sum(1),
                original=x.length,
            )
            yield "hard", mode, level, delta
            if level != 0.5:
                continue
            d = -(grad * drop).sum(1)
            for strength in SOFT:
                new = full(net, x, -strength * drop)
                observed = response(new, x.doc)[0] - before
                predicted = strength * d
                gap = observed - predicted
                yield (
                    "soft",
                    mode,
                    strength,
                    dict(
                        observed=observed,
                        forecast=predicted,
                        absolute=np.abs(observed),
                        error=np.abs(gap),
                        error2=gap**2,
                        actual2=observed**2,
                        forecast2=predicted**2,
                        joint=observed * predicted,
                        positive=(observed * predicted > 0),
                    ),
                )


def run(pilot):
    check_seals("ROWAN-PLAN", "ROWAN-CORE", "ROWAN-FIELD", "ROWAN-AUDIT-GPU", "ROWAN-LIMIT-CODE")
    bank = Source.make("pilot" if pilot else "tune")
    net = Net("reader", mx.float32)
    cells = defaultdict(lambda: defaultdict(float))
    names = {}
    charge = 0
    start = time.perf_counter()
    for j, ix in enumerate(bank.order(24, 1200000)):
        for phase, mode, level, stats in compute(net, bank, ix):
            names[phase] = tuple(stats)
            values = np.column_stack(list(stats.values())).astype(float)
            check(values.shape == (len(ix), len(stats)) and np.isfinite(values).all())
            for i, vector in enumerate(values):
                role = "source" if ix[i] % 2 == 0 else "rival"
                key = (phase, mode, level, int(bank.title[ix[i]]), role)
                cell = cells[key]
                cell["pairs"] += 1
                for name, v in zip(stats, vector, strict=True):
                    if name == "max_difference":
                        cell[name] = max(cell[name], v)
                    else:
                        cell[name] += v
        charge += len(ix)
        if j % 5 == 0:
            print(bank.name, j, charge, len(bank.ask), time.perf_counter() - start, flush=True)
    check(charge == len(bank.ask))
    for phase in names:
        rows = [
            dict(method=mode, resolution=level, article=title, role=role, **cell)
            for (p, mode, level, title, role), cell in sorted(cells.items())
            if p == phase
        ]
        write(f"rowan_{bank.name}_{phase}", rows)
    print("verified", bank.name, charge, time.perf_counter() - start, flush=True)


if __name__ == "__main__":
    run({"pilot": True, "tune": False}[sys.argv[1]])
