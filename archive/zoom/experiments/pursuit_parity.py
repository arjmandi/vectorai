"""Compare the released per-head OMP class to the bounded implementation."""

import sys
from time import perf_counter as clock

import numpy as np
import torch

from src.matching import evaluate, tensor
from src.matching_release import check
from src.pursuit import POLICIES, algorithm, prepare, support, values
from src.rays_data import VOLUMES, calibrate, original
from src.tangent import Memory
from src.velocity_store import check_seals

from .matching_parity import preset, save


def measure(q, source, t, dev, seed, policy):
    impl = algorithm(policy)
    start = clock()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        k, b, v, ids = impl.compute_compacted_cache(
            tensor(source.k), tensor(source.v), tensor(q), t
        )
    a = Memory(k.numpy(), b.numpy(), v.numpy())
    finish = clock()
    mat = prepare(q, source)
    active = clock()
    pick, beta, detail = support(mat, policy, t, seed)
    selected = clock()
    ours = values(q, mat.target, source.k[pick], beta)
    forced = values(q, mat.target, source.k[ids], a.b)
    end = clock()
    ref = evaluate(dev, a)
    other = evaluate(dev, ours)
    control = evaluate(dev, forced)

    def drift(item):
        return float(np.linalg.norm(item.y - ref.y) / np.linalg.norm(ref.y))

    return dict(
        policy=policy,
        rows=len(q),
        positions=len(source.k),
        size=t,
        changed=len(set(ids) - set(pick)),
        permuted=int(np.sum(np.array(ids) != pick)),
        beta=float(np.max(abs(a.b - beta))),
        weight_control=float(np.max(abs(a.v - forced.v))),
        held_drift=drift(other),
        forced_drift=drift(control),
        max_log_mass=float(np.max(abs(other.z - ref.z))),
        **detail,
    ), dict(
        released=finish - start,
        prepare=active - finish,
        select=selected - active,
        values=end - selected,
    )


def run(mode, policy):
    check_seals("PURSUIT-PLAN", "PURSUIT-CORE", "MATCHING-CORE", "MATCHING-READY")
    check(policy in POLICIES and mode in ("export", "verify", "pilot"))
    torch.set_num_threads(1)
    records = []
    times = []
    for b in VOLUMES:
        for h in (0, 7):
            source = original(b, h)
            dev = calibrate(h, False, 512)
            q = preset(h, "balanced")
            a = Memory(source.k[:4096], source.b[:4096], source.v[:4096])
            seed = 330100 + 100 * b + h
            for t, mat, test in ((256, a, q), (256, source, np.r_[q[:128], q[2048:2176]])):
                rec, cost = measure(test, mat, t, dev, seed, policy)
                records.append(dict(book=b, head=h, **rec))
                times.append(dict(book=b, head=h, policy=policy, positions=len(mat.k), **cost))
                print(
                    mode,
                    policy,
                    b,
                    h,
                    len(mat.k),
                    rec["changed"],
                    rec["permuted"],
                    rec["held_drift"],
                    rec["under"],
                    round(cost["released"], 3),
                    round(cost["select"], 3),
                    flush=True,
                )
            if mode == "pilot":
                return
    save("omp_" + policy + "_parity", records, mode)
    save("omp_" + policy + "_" + mode + "_time", times, "export")


if __name__ == "__main__":
    run(*sys.argv[1:])
