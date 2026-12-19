"""Verify the boundary contraction, original answer head, targets and live continuation."""

import argparse

import mlx.core as mx
import numpy as np

from src.net import Net
from src.outside_data import KINDS, WIDTHS
from src.outside_field import Memory, direct, prepare
from src.outside_io import law, summarize
from src.outside_model import base, forward, storage
from src.outside_optim import Trainer, training
from src.outside_set import Study

from .common import write


def audit(device):
    data = Study.load(("fit",), cpu=device == "cpu")
    rng = np.random.default_rng(625363)
    take = rng.choice(len(data.frame.i), 32, replace=False)
    mode = np.arange(len(take)) % len(WIDTHS)
    batch = data.pack(take, mode)
    fields = [batch.signal[i] + np.arange(t) for i, t in enumerate(batch.n)]
    codes = [batch.doc[i] + np.arange(t) for i, t in enumerate(batch.n)]
    # Only the rows needed by this audit cross to the reference implementation.
    ix = mx.array(np.concatenate(fields).astype("i"))
    iy = mx.array(np.concatenate(codes).astype("i"))
    mem = Memory(mx.take(data.bank.code, iy, axis=0), mx.take(data.bank.hint, ix, axis=0))
    from dataclasses import replace

    ptr = np.r_[0, batch.n.cumsum()][:-1]
    sub = replace(batch, signal=ptr, doc=ptr)
    rows = []
    for kind in KINDS:
        weights, frozen = base(kind)
        inputs = prepare(batch, data.bank, kind)
        high = prepare(batch, data.bank, kind, mx.float32)
        error = roundoff = 0.0
        if kind != "plain":
            expected = direct(
                sub, np.asarray(mem.code), np.asarray(mem.hint), average=kind == "average"
            )
            if kind == "local":
                expected = expected[:, :, :100]
            error = float(np.max(abs(expected - np.asarray(high[4]))))
            roundoff = float(np.max(abs(expected - np.asarray(inputs[4]))))
            if error > 1e-4 or roundoff > 0.005:
                raise ArithmeticError("Boundary discrepancy")
        alternate = storage(weights, mx.float16)
        primary, state = forward(alternate, frozen, inputs)
        first, mid = forward(alternate, frozen, inputs, stop=7, all_exits=False)
        last, finish = forward(alternate, frozen, inputs, resume=mid)
        mx.eval(primary, first, last, finish, state)
        transition = max(
            float(mx.max(mx.abs(a - b)))
            for a, b in zip([*primary, state], [first[0], last[0], finish], strict=True)
        )
        if transition:
            raise ArithmeticError("Continuation changed a state")
        record = summarize(np.asarray(primary[-1]), batch)
        norm = max(np.max(abs(law(np.asarray(h), batch)[0].sum(1) - 1)) for h in primary)
        if norm > 1e-5 or not np.isfinite(record).all():
            raise ArithmeticError("Invalid prediction")
        teacher_error = 0.0
        matched = -1
        if kind == "plain":
            ref = Net("reader", mx.float32).predict(batch.ids, batch.types)
            out = forward(weights, frozen, high, dtype=mx.float32)[0][-1]
            teacher_error = float(np.max(abs(np.asarray(out)[:, :-2] - ref)))
            ref_summary = summarize(np.pad(ref, ((0, 0), (0, 2), (0, 0))), batch)
            ours = summarize(np.asarray(out), batch)
            matched = int((ours[:, :2] == ref_summary[:, :2]).all(1).sum())
            if teacher_error > 1e-4 or matched != len(take):
                raise ArithmeticError("Retained original layers disagree")
        _, z, y = training(data, kind, take, mode)
        mass = float(mx.max(mx.abs(y[0].sum(1) - 1)))
        if mass > 2e-6:
            raise ArithmeticError("Forecast mass")
        trainer = Trainer.initial(weights.copy())
        value, _, magnitude, attempts = trainer.advance(frozen, z, y, 1000)
        if not (np.isfinite(value) and np.isfinite(magnitude) and magnitude > 0):
            raise ArithmeticError("Invalid first step")
        row = dict(
            device=device,
            kind=kind,
            pairs=len(take),
            raw=int((batch.ids != 0).sum()),
            outside=int((batch.n - batch.size).sum()),
            padded=batch.ids.size,
            both=int(((batch.left > 0) & (batch.left + batch.size < batch.n)).sum()),
            trainable=sum(v.size for v in weights.values()),
            frozen=frozen.size,
            max_field_error=error,
            half_error=roundoff,
            teacher_error=teacher_error,
            teacher_addresses=matched,
            exit_error=transition,
            soft_mass_error=mass,
            forecast_mass_error=norm,
            loss=value,
            grad=magnitude,
            tries=attempts,
        )
        print(row, flush=True)
        rows.append(row)
        del weights, frozen, trainer, alternate
        mx.clear_cache()
    write("outside_audit_" + device, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    if args.cpu:
        mx.set_default_device(mx.cpu)
    audit("cpu" if args.cpu else "gpu")
