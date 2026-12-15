"""One million input probabilities per query. No background language-model costs are included."""

import sys
import time

import numpy as np

from src.moments import bound
from src.tails import Batch, library

from .common import write


def reference_table(n):
    # For 1/s, integrate exp(-s t) with t=exp(u) on a uniform grid in u.
    # Error bounds use the actual double-precision nodes, checked for all integer counts.
    h = 0.34
    v = np.exp(np.arange(-131, 9) * h)
    z = bound(n, 8, np.exp(-v), h * v * np.exp(-3.0 * v))
    data = np.concatenate([np.c_[z.x, z.mat].ravel(), z.floor, z.ceil])
    assert np.isfinite(data).all() and np.min(z.floor) > 0.99999999 and np.max(z.ceil) < 1.00000001
    return data, len(v), max(abs(1.0 - z.floor).max(), abs(z.ceil - 1.0).max())


def reference(p, mid, table, q, audit=None):
    if p.ndim != 1 or len(p) < 8 or not 1 <= mid < len(p) or q < 1 or table.shape != (q * 9 + 16,):
        raise ValueError("Invalid reference problem")
    out = np.full(10, -1, "i4")
    if audit is not None and (
        audit.shape != (18, 17)
        or audit.dtype != np.float64
        or not audit.flags.c_contiguous
        or not audit.flags.writeable
    ):
        raise ValueError("Invalid reference audit buffer")
    library().integrate(len(p), mid, p, q, table, out, None if audit is None else audit.ctypes.data)
    return out


def draw(rng, n, kind):
    d = n // 2 if kind == "mirror" else n
    p = rng.uniform(0.25, 1.75, d) * rng.uniform(0.3, 3.0) / d
    j = rng.choice(d, rng.integers(9, 24), replace=False)
    p[j] = rng.uniform(0.09, 0.73, len(j))
    if kind == "mixed":
        chosen = rng.choice(n, rng.integers(42, 121), replace=False)
        p[chosen] = rng.uniform(0.01, 0.78, len(chosen))
    elif kind == "dense":
        p = rng.uniform(0.15, 0.95, n)
    elif kind == "mirror":
        p[0] = 0.975
        other = p.copy()
        p[0] += rng.uniform(0.0, 1.0e-12)
        return p, other
    elif kind != "sparse":
        raise ValueError(kind)
    middle = rng.integers(n // 3, 2 * n // 3)
    return p[:middle], p[middle:]


def run(smoke=False, aligned=False):
    name = "aligned" if aligned else "million"
    rng = np.random.default_rng(942 if smoke else 6109402)
    order = np.random.default_rng(910)
    n = 4096 if smoke else 1_000_000
    blocks, width = (1, 3) if smoke else (8, 8)
    config = [
        ("two_terms", 2),
        ("cascade", 4),
        ("control", 4),
        ("control", 8),
        ("control", 16),
        ("control", 32),
        ("dense", 1),
        ("marginal", 1),
    ]
    library()
    tick = time.perf_counter()
    t, q, err = reference_table(n)
    cold_ref = time.perf_counter() - tick
    print("full", cold_ref, err, flush=True)
    records = []
    details = []
    for group in ["sparse", "mixed", "dense", "mirror"]:
        for block in range(blocks):
            cases = [draw(rng, n, group) for _ in range(width)]
            batch = Batch(cases)
            del cases
            if block == 0 and group == "sparse":
                cold = batch.seconds
                table_bytes = batch.table.nbytes
                print("smaller", cold, table_bytes, flush=True)
            raw = []
            times = []
            for start, mid, length in batch.boundaries:
                p = batch.prob[start : start + length]
                start_time = time.perf_counter()
                w = reference(p, mid, t, q)
                times.append(time.perf_counter() - start_time)
                raw.append(w)
            ref = np.asarray(raw)
            verified = ref[:, 9] == 1
            runners = []
            for mode, k in config:
                make, reader = batch.writer(mode, k, merge=True, align=aligned)
                make()
                w = reader.query().copy()
                runners.append((mode, k, make, reader, w))
            elapsed = np.zeros((5, len(config), 2))
            for r in range(len(elapsed)):
                for j in order.permutation(len(config)):
                    mode, k, make, reader, w = runners[j]
                    tick = time.perf_counter()
                    make()
                    elapsed[r, j, 0] = time.perf_counter() - tick
                    tick = time.perf_counter()
                    for _ in range(32):
                        reader.query()
                    elapsed[r, j, 1] = (time.perf_counter() - tick) / 32
                    assert np.array_equal(w, reader.out)
            for j, (mode, k, _make, reader, w) in enumerate(runners):
                done = w[:, 9] >= 1
                checked = done & verified
                diffs = (w[:, :9] != ref[:, :9]).any(axis=1)
                if mode != "marginal":
                    assert not (diffs & checked).any(), (
                        group,
                        mode,
                        k,
                        np.flatnonzero(diffs & checked),
                    )
                fallback = np.asarray(times) * (~done)
                label = mode + "_" + str(k)
                cost = elapsed[:, j, :]
                is_field = mode in ("cascade", "two_terms")
                open_cost = np.median(cost.sum(1))
                records.append(
                    dict(
                        kind=group,
                        method=label,
                        block=block,
                        n=width,
                        d=n,
                        reference=verified.sum(),
                        reference_s=sum(times),
                        table_bytes=table_bytes if is_field else 0,
                        record_bytes=reader.size,
                        early=(w[:, 9] == 1).sum(),
                        fallback=(~done).sum(),
                        unresolved=((~done) & (~verified)).sum(),
                        approved_without_check=(done & ~verified).sum(),
                        compare=checked.sum(),
                        different=(diffs & checked).sum(),
                        write_s=np.median(cost[:, 0]),
                        read_s=np.median(cost[:, 1]),
                        first_s=open_cost,
                        fallback_s=fallback.sum(),
                        all_s=open_cost + fallback.sum(),
                        setup_s=cold if is_field else 0,
                        reference_setup_s=cold_ref,
                        reference_table_bytes=t.nbytes,
                        relative_error=err,
                    )
                )
                for u, v in enumerate(w):
                    details.append(
                        dict(
                            kind=group,
                            method=label,
                            case=width * block + u,
                            ref_s=times[u],
                            verified=int(verified[u]),
                            outcome=int(v[9]),
                            same=(int(not diffs[u]) if checked[u] else ""),
                            **{
                                f"index_{slot}": (int(v[slot]) if done[u] else -1)
                                for slot in range(9)
                            },
                        )
                    )
            if not smoke:
                write(name + "_blocks", records)
                write(name + "_detail", details)
            print(
                group,
                block,
                "checked",
                int(verified.sum()),
                "early",
                [int((v[:, -1] == 1).sum()) for *_, v in runners],
                "raw",
                round(sum(times), 3),
                flush=True,
            )
        for mode, k in config:
            label = mode + "_" + str(k)
            s = [r for r in records if r["kind"] == group and r["method"] == label]
            print(
                group,
                label,
                "early",
                sum(r["early"] for r in s),
                "first ms",
                round(1000 * sum(r["first_s"] for r in s) / (width * blocks), 3),
                flush=True,
            )
    if not smoke:
        summary(records, name)


def summary(records, name):
    rows = []
    for group in ["sparse", "mixed", "dense", "mirror", "nonmirror", "all"]:
        for mode in dict.fromkeys(r["method"] for r in records):
            a = [
                r
                for r in records
                if r["method"] == mode
                and (
                    r["kind"] == group
                    or group == "all"
                    or (group == "nonmirror" and r["kind"] != "mirror")
                )
            ]
            row = dict(kind=group, method=mode)
            for key in [
                "n",
                "reference",
                "early",
                "fallback",
                "unresolved",
                "approved_without_check",
                "compare",
                "different",
                "write_s",
                "read_s",
                "first_s",
                "fallback_s",
                "all_s",
                "reference_s",
            ]:
                row[key] = sum(r[key] for r in a)
            first = a[0]
            row["row_bytes"] = first["record_bytes"]
            row["shared_bytes"] = first["table_bytes"]
            row["warm_ms"] = row["all_s"] * 1000 / row["n"]
            row["build_s"] = first["setup_s"] + (
                first["reference_setup_s"] if row["fallback"] else 0.0
            )
            row["cold_s"] = row["build_s"] + row["all_s"]
            rows.append(row)
    write(name, rows)


if __name__ == "__main__":
    run("--smoke" in sys.argv, "--aligned" in sys.argv)
