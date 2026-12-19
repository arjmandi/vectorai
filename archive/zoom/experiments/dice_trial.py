"""Freeze opening choices and every interval before scoring words against references."""

from time import perf_counter
from types import SimpleNamespace

import numpy as np

from src.beacon import require, visible_only
from src.data import CACHE
from src.dice import CAP, kernels
from src.dice_trial import CHAINS, accuracy, adaptive, config_row, full, measurement
from src.halo import TIMES
from src.halo_grade import allocate
from src.native import extension
from src.rank_forecast import opening
from src.velocity_store import check_seals

from .common import write
from .halo_fit import extra, forecast
from .nearby_compare import get
from .nearby_data import file_digest, subset

HOME = CACHE / "dice"


def data():
    with np.load(CACHE / "checks" / "check-input.npz") as f:
        y = visible_only(f)
    d = SimpleNamespace(y=y, streams=subset("check", y))
    features, (x, p, span) = extra("check", d)
    view = get("field").observe(y, d.streams)
    f = forecast(view, features)
    cuts = np.stack(
        [
            m
            for k, v, _, m in allocate(view.values["source"], view.leader, opening(y), f)
            if k == "missing" and v == "times"
        ]
    )
    require(cuts.shape == (4, 3072), "Unexpected opening")
    return x, p, span, cuts


def file(t):
    return HOME / ("choices-%.1f.npz" % t)


def main():
    check_seals(
        "DICE-PLAN",
        "DICE-NUMERIC",
        "DICE-TRIAL-CODE",
        "HALO-FIT",
        "HALO-FIT-CODE",
        "HALO-GRADE",
        "HALO-GRADE-CODE",
        "NEARBY-FIT",
    )
    HOME.mkdir(exist_ok=True, parents=True)
    ops = extension("dice")
    x, p, span, cuts = data()
    bank = kernels()
    stamp = []
    methods = []
    dynamic = []
    # Shared 64-question dry run. The opening is immutable.
    stop = p[64]
    warm, _ = ops.tickets(x[:stop].astype(float), p[:65], CAP, 1.0)
    for m in bank.values():
        m.replay(warm, p[:65])
    full(warm, p[:65])
    repeats = 3
    for t in TIMES:
        start = perf_counter()
        w, tv = ops.tickets(x.astype(float), p, CAP, t)
        cost = perf_counter() - start
        ref, bill = full(w, p, repeats)
        config = config_row(t, tv, ref, w, p)
        choices = dict(pointer=span, exact=ref[:, :2])
        methods.append(
            dict(
                strength=t,
                policy="exact",
                correct=len(span),
                certified=len(span),
                mistakes=0,
                **bill,
            )
        )
        for key, m in bank.items():
            reply, stats = measurement(m, w, p, repeats)
            proof = accuracy(reply, ref, p)
            choices[key] = reply[:, :2]
            choices["cert_" + key] = reply[:, 2]
            methods.append(dict(strength=t, policy=key, **proof, **stats))
        for chain in CHAINS:
            times = []
            for _ in range(repeats):
                tick = perf_counter()
                act, stats = adaptive(w, p, bank, chain)
                times.append(perf_counter() - tick)
                require(np.array_equal(act, ref[:, :2]), "Refinement mismatch")
            dynamic.append(
                dict(
                    strength=t,
                    chain=chain,
                    **stats,
                    seconds=float(np.median(times)),
                    repeats=repeats,
                )
            )
        np.savez_compressed(file(t), cuts=cuts, **choices)
        stamp.append(dict(**config, seconds=cost, logit_bytes=x.nbytes, sha=file_digest(file(t))))
        print(t, len(methods), round(perf_counter() - start, 3), "seconds", flush=True)
        del w
    write("dice_trial", stamp)
    write("dice_time", methods)
    write("dice_adaptive", dynamic)
    print("verified", len(methods), len(dynamic), "methods and chains")


if __name__ == "__main__":
    main()
