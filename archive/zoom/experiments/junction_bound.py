"""Trace progressive word-pair decisions separately from the trained answer timings."""

from copy import deepcopy
from time import perf_counter as clock

import numpy as np
import torch

from src.beacon import require
from src.junction import Coupled, contraction, validate
from src.junction_bound import (
    ALLOWANCE,
    DENSITIES,
    Iteration,
    candidate,
    certify,
    dominates,
    first_pass,
    logits,
    propagate,
)
from src.pointer import anchors

from .feather_quotes import inputs


def capture(model, args):
    seen = []

    def record(module, arguments):
        seen.append(arguments)

    handle = model.refine.register_forward_pre_hook(record)
    try:
        output = model(*args)
    finally:
        handle.remove()
    require(len(seen) == 1 and seen[0][-1] == "coupled", "Missing transport")
    h = seen[0][0]
    valid = args[6]
    start = clock()
    eq = model.refine.before(*seen[0][:-1])
    elapsed = clock() - start
    validate(*eq)
    return output, h.double(), valid, tuple(z.double() for z in eq), elapsed


def trace(model, wide, args, expected):
    small, old, valid, eq, construction = capture(model, args)
    # Padded batch widths can change rounded scores. Check this against the separately timed run.
    output = anchors(small.numpy().astype("f2"))
    drift = (expected[:, :2] != output[:, :2]).any(1)
    t = clock()
    reference, _ = Coupled.apply(*eq)
    solved = clock() - t
    t = clock()
    truth = logits(wide, old, eq[2], reference, valid)
    goal = candidate(truth.numpy())
    finish = clock() - t
    ordinary = candidate(small[:, :, :2].numpy())
    require(
        np.array_equal(
            ordinary,
            (output[:, 1] - output[:, 0] - 1 + min(30, valid.shape[1]) * output[:, 0]).astype(int),
        ),
        "Different decoder",
    )
    t = clock()
    iteration = Iteration.make(eq)
    prep = clock() - t
    t = clock()
    aux = iteration.barrier()
    setup = clock() - t
    require(
        (aux[0] > 0).all() and (aux[0] <= 1 + 1e-12).all() and (aux[2] > 0).all(),
        "Invalid source weights",
    )
    rate = contraction(eq[0], eq[3], eq[5])
    require((rate < 1).all(), "Lost contraction")
    h = eq[5]
    timing = dict(
        n=len(h),
        tokens=int(valid.sum()),
        length=valid.shape[1],
        question=eq[3].shape[1],
        batch_changes=int(drift.sum()),
        precision_changes=int((ordinary != goal).sum()),
        bound_rate=float(rate.max()),
        mean_rate=float(rate.mean()),
        mean_link=float((h.sum(-1)[valid]).mean()),
        min_local=float(aux[0].min()),
        mean_local=float(aux[0][valid].mean()),
        construction=construction,
        solve=solved,
        readout=finish,
        prep=prep,
        barrier=setup,
    )
    reports = []
    z = eq[2]
    choices = []
    proved = {"uniform": [], "local": []}
    spent = 0.0
    for k in range(1, 1 + max(DENSITIES)):
        t = clock()
        z, s = iteration.advance(z)
        spent += clock() - t
        if k not in DENSITIES:
            continue
        t = clock()
        approx = logits(wide, old, eq[2], z, valid)
        code = candidate(approx.numpy())
        read = clock() - t
        matches = code == goal
        t = clock()
        radii = iteration.radii(z, s, aux)
        residual = clock() - t
        require(
            torch.all(radii[1] <= radii[0] + 1e-11) and radii[1].min() >= -1e-12,
            "An estimate increased",
        )
        for (strategy, previous), radius in zip(proved.items(), radii, strict=True):
            start = clock()
            width = propagate(wide, eq[2], radius.clamp_min(0) + ALLOWANCE, valid) + ALLOWANCE
            step = clock()
            predicted, cert = certify(approx.numpy(), width.numpy())
            compare = clock() - step
            dr = dominates(reference, z, radius)
            dx = dominates(truth, approx, width)
            require(
                dr <= ALLOWANCE
                and dx <= 0.0
                and matches[cert].all()
                and np.array_equal(predicted[cert], code[cert]),
                "Invalid residual or endpoint bound",
            )
            previous.append(cert)
            if strategy == "local":
                require((~proved["uniform"][-1] | cert).all(), "Lost a uniform certificate")
            already = np.any(previous, axis=0)
            stable = np.zeros_like(cert) if not choices else choices[-1] == code
            reports.append(
                dict(
                    method=strategy,
                    exchanges=k,
                    n=len(code),
                    agreed=int(matches.sum()),
                    stable=int(stable.sum()),
                    stable_wrong=int((stable & ~matches).sum()),
                    certified=int(cert.sum()),
                    cumulative=int(already.sum()),
                    failed=int((cert & ~matches).sum()),
                    gap_state=dr,
                    gap_output=dx,
                    actual=float((reference - z).abs().amax()),
                    predicted=float(radius.amax()),
                    output=float(width.amax()),
                    update=spent,
                    readout=read,
                    residual=residual,
                    propagate=step - start,
                    compare=compare,
                )
            )
        choices.append(code)
    counts = []
    for name, b in proved.items():
        first = first_pass(np.stack(choices), np.stack(b))
        costs = np.where(first != 0, first, max(DENSITIES))
        counts.append(
            dict(
                method=name,
                n=len(first),
                total=int(costs.sum()),
                **{f"at_{k}": int((first == k).sum()) for k in (0, *DENSITIES)},
            )
        )
    return timing, reports, counts


@torch.inference_mode()
def inspect(w, weights, ref, pilot):
    model = weights
    wide = deepcopy(model).double().eval()
    n = 64 if pilot else 512
    rows = w.queries(False)[:n]
    length = w.features.d.length[rows[:, 1]]
    order = np.argsort(length, kind="stable")
    timings, records, counts = [], [], []
    for b, start in enumerate(range(0, n, 32)):
        i = order[start : start + 32]
        costs, notes, hist = trace(model, wide, inputs(w.features, rows[i]), ref[i])
        extra = dict(panel=w.panel, batch=b)
        timings.append(dict(**extra, **costs))
        records.extend(dict(**extra, **r) for r in notes)
        counts.extend(dict(**extra, **r) for r in hist)
    for k in ("uniform", "local"):
        cols = [
            sum(r["cumulative"] for r in records if r["method"] == k and r["exchanges"] == j)
            for j in DENSITIES
        ]
        print("bound", w.panel, k, *cols, flush=True)
    return timings, records, counts
