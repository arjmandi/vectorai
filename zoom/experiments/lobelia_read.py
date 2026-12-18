"""Independent inference, interleaved once more under a separate slot permutation."""

import sys
from hashlib import sha256
from time import perf_counter as clock

import numpy as np

from src.guten import check
from src.lobelia import HOME, panel
from src.myrtle import SEED, choice
from src.sumac_data import table
from src.tulip import digest, save
from src.velocity_store import check_seals

from .common import write

ARMS = ("ordinary", "grouped", "exchange", "localized", "moved")


def key(arm):
    check(arm in ARMS)
    return "lobelia_read_" + arm


def read(arm, part):
    check(part in ("dev", "test"))
    check_seals(
        "LOBELIA-" + arm.upper() + "-FIT", "LOBELIA-READ-CODE", "LOBELIA-" + arm.upper() + "-READ"
    )
    r = max(table("lobelia_fit_" + arm), key=choice)
    (s,) = table(key(arm))
    f = HOME / (arm + "_" + part + ".npz")
    if part == "test":
        check(s["sha"] == digest(f) and s["weights"] == r["sha"] and s["epoch"] == r["epoch"])
    with np.load(f) as z:
        a = z["logits"]
    check(sha256(a.tobytes()).hexdigest() == (r if part == "dev" else s)["scores"])
    p = panel(part)
    check(a.shape == (*p.lookup.shape, 3) and np.isfinite(a).all())
    check((np.diff(a, axis=1)[np.diff(p.lookup, axis=1) == 0] == 0).all())
    return a


def execute(arm, act):
    import mlx.core as mx

    from src.lobelia_net import ARMS as schedule
    from src.lobelia_net import infer, start

    from .lobelia_train import reopen, seal, stored

    check(arm in ARMS == schedule and act in ("export", "verify"))
    seal()
    check_seals("LOBELIA-READ-CODE")
    for mode in ARMS:
        stored(mode)
    p = panel("test")
    begin = clock()
    model, _, _ = start()
    r = reopen(arm, model)
    ready = clock()
    out, fee = infer(model, p)
    end = clock()
    again, padded = infer(model, p, SEED + 207)
    verified = clock()
    check(np.array_equal(out, again) and fee == padded)
    groups = {}
    conflicts = 0
    z = np.empty((len(p.length), 3), "f")
    z[p.lookup] = out
    for i, (a, b) in enumerate(zip(p.ptr, p.ptr[1:], strict=False)):
        ids = p.ids[a:b].tobytes()
        conflicts += int(not np.array_equal(groups.setdefault(ids, z[i]), z[i]))
    check(conflicts == 0 and np.array_equal(z[p.lookup], out))
    path = HOME / (arm + "_test.npz")
    check(path.exists() or act == "export")
    sha = save(path, dict(logits=out))
    report = dict(
        arm=arm,
        epoch=r["epoch"],
        weights=r["sha"],
        n=len(out),
        requests=p.lookup.size,
        sequences=len(z),
        patterns=len(groups),
        conflicts=conflicts,
        tokens=p.length.sum(),
        padded=fee,
        duplicate_checks=len(z) - len(groups),
        scores=sha256(out.tobytes()).hexdigest(),
        sha=sha,
        load=ready - begin,
        infer=end - ready,
        permuted=verified - end,
        peak=mx.get_peak_memory(),
    )
    if act == "export":
        write(key(arm), [report])
    (q,) = table(key(arm))
    check(
        all(
            str(t) == q[k]
            for k, t in report.items()
            if k not in ("load", "infer", "permuted", "peak")
        )
    )
    print(
        "verified",
        arm,
        report["sequences"],
        len(groups),
        report["scores"],
        round(end - ready, 3),
        round(verified - end, 3),
        flush=True,
    )


if __name__ == "__main__":
    execute(*sys.argv[1:])
