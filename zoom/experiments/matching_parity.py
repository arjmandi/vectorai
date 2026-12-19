"""Run the pinned published class directly, then audit the tiled port without a QA claim."""

import csv
import io
import sys

import numpy as np
import torch

from src.data import RESULTS
from src.matching import compact, evaluate, select, survey, tensor
from src.matching_release import check, released
from src.rays_data import VOLUMES, calibrate, original
from src.tangent import Memory


def save(name, rows, mode):
    check(mode in ("export", "verify") and len(rows))
    file = RESULTS / f"matching_{name}.csv"
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for r in rows:
        check(list(r) == list(rows[0]))
        writer.writerow(r)
    data = buf.getvalue().encode()
    if mode == "export" and not file.exists():
        with file.open("xb") as f:
            f.write(data)
    check(file.read_bytes() == data, file)


def preset(h, which):
    if which == "balanced":
        q = calibrate(h, True, 2048)
        return np.concatenate([q, 2 * q])
    check(which == "ordinary")
    return calibrate(h, True, 4096)


def measure(q, source, t, dev, seed):
    cls, _ = released()
    impl = cls(
        score_method="rms",
        nnls_iters=2,
        nnls_lower_bound=0.05,
        nnls_upper_bound=20.0,
        c2_method="lsq",
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        k, b, v, ids = impl.compute_compacted_cache(
            tensor(source.k), tensor(source.v), tensor(q), t
        )
    a = Memory(k.numpy(), b.numpy(), v.numpy())
    data = survey(q, source)
    pick = select(data, source, "rms", t)
    ours = compact(data, source, pick, "rms", seed)
    # Isolate scheduling drift by supplying their exact order for this one numerical diagnostic.
    forced = compact(data, source, np.array(ids), "rms", seed)
    ref = evaluate(dev, a)
    other = evaluate(dev, ours)
    control = evaluate(dev, forced)

    def drift(item):
        return float(np.linalg.norm(item.y - ref.y) / np.linalg.norm(ref.y))

    return dict(
        rows=len(q),
        positions=len(source.k),
        size=t,
        changed=len(set(ids) - set(pick)),
        permuted=int(np.sum(np.array(ids) != pick)),
        beta=f"{np.max(abs(a.b - forced.b)):.10g}",
        values=f"{np.max(abs(a.v - forced.v)):.10g}",
        held_drift=f"{drift(other):.10g}",
        forced_drift=f"{drift(control):.10g}",
        max_log_mass=f"{np.max(abs(other.z - ref.z)):.10g}",
    )


def run(mode):
    torch.set_num_threads(1)
    records = []
    for b in VOLUMES:
        for h in (0, 7):
            source = original(b, h)
            dev = calibrate(h, False, 512)
            q = preset(h, "balanced")
            a = Memory(source.k[:4096], source.b[:4096], source.v[:4096])
            seed = 330100 + 100 * b + h
            for t, mat, test in (
                (128, a, q),
                (256, a, q),
                (128, source, np.r_[q[:128], q[2048:2176]]),
            ):
                rec = dict(book=b, head=h, **measure(test, mat, t, dev, seed))
                print(rec, flush=True)
                records.append(rec)
        if mode == "pilot":
            return
    save("parity", records, mode)


if __name__ == "__main__":
    run(sys.argv[1])
