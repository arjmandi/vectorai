"""One causal probability-coded equation record with directed, evolving log priors.

Only the chronological measurements and the public asset bundle are inputs.
Paid signs continually change the contextual prior and the final state lift.
"""

import zlib

import numpy as np
import torch
from angular_wire import inspect, read
from qa_wire import HEADER, MAX_SIGNS
from sign_interval import Interval
from sign_packet import raw
from sign_refresh import PROGRAMS, Filter
from sign_stream import SLOPE, confidence, initialize, mixture, route, update
from text_constraint import best_path
from turn_planes import GRID
from turn_wire import finish, values

MAGIC = b"VAS7"
BLOCK = 256


@torch.inference_mode()
def stream(
    base,
    p,
    public,
    method,
    count,
    width,
    *,
    measured=None,
    index=None,
    steps=2,
    factory=Filter,
    programs=PROGRAMS,
):
    if (measured is None) == (index is None):
        raise ValueError("Supply signs or a coded index")
    f, body = inspect(base)
    if f[10] or method not in programs or count % 8 or not 0 <= count <= MAX_SIGNS * f[5]:
        raise ValueError("Bad filter initialization")
    blank = read(base, p)
    q = values(p, blank["g"], blank["level"], blank["gain"])
    model = factory(blank, p, public)
    if measured is None:
        bits = np.zeros(count, "u1")
    else:
        bits = np.unpackbits(np.frombuffer(measured, "u1"), bitorder="little")
        if len(bits) != count:
            raise ValueError("Wrong number of measurements")
    grid = np.rint(q["expected"] * GRID).astype("i4")
    table = confidence()
    loglike = np.zeros_like(q["valid"], dtype="f8")
    interval = Interval(width)
    # A model prediction at position j depends only on observations strictly before j.
    z = model.start
    weights = None
    checkpoint = (0, 0, float(width), 0)

    def visit(j, i, a, c):
        nonlocal checkpoint, z, weights
        for offset in range(len(i)):
            pos = j + offset
            if pos % BLOCK == 0:
                z, prob = model.forecast(method, z, loglike, steps=steps)
                weights = initialize(prob, q["valid"])
            row = i[offset]
            axis = a[offset]
            cut = c[offset]
            delta = grid[row, :, axis] - cut
            v = table[np.clip(delta, -8192, 8192) + 8192]
            ones = mixture(weights[row], v)
            if measured is None:
                bits[pos] = interval.read(ones, index)
            else:
                interval.observe(ones, int(bits[pos]))
            weights[row] = update(weights[row], v, int(bits[pos]))
            response = q["expected"][row, :, axis].astype("f8") - float(cut) / GRID
            loglike[row] -= np.logaddexp(0.0, -SLOPE * (2 * int(bits[pos]) - 1) * response)
            if (pos + 1) % 8 == 0:
                if not interval.exists():
                    if measured is None:
                        raise ValueError("Path leaves selected dyadic grid")
                    return None
                checkpoint = (pos + 1, interval.first(), interval.spare_bits(), model.count)
        return bits[j : j + len(i)]

    route(q, blank["gain"], count, blank["profile"], blank["shift"], blank["divisor"], visit)
    size, chosen, spare, calls = checkpoint
    out = np.packbits(bits[:size], bitorder="little").tobytes()
    stats = dict(prefix=0, extra=size, interval=width, calls=calls, spare=spare)
    if measured is not None:
        # The diagnostic uses the exact terminal interval only on complete writes.
        return out, chosen, stats, interval if size == count else None
    if size != count or not interval.canonical(index):
        raise ValueError("Noncanonical filtered index")
    # Same transition as intermediate blocks, now assimilating the final partial block.
    _, prob = model.forecast(method, z, loglike, steps=steps)
    stats["endpoint_calls"] = model.count - calls
    return out, chosen, stats, prob


def write(angular, p, public, method, cap):
    f, body = inspect(angular)
    k = f[9]
    if f[2] or f[11] or not 32 + k <= cap <= len(angular) or method not in PROGRAMS:
        raise ValueError("Invalid input stream or cap")
    base = raw(f, body[:k])
    width = 8 * (cap - 32 - k)
    out, index, stats, _ = stream(base, p, public, method, f[10], width, measured=body[k:])
    h = list(f)
    h[0], h[2] = MAGIC, PROGRAMS.index(method)
    h[6], h[7], h[10], h[11] = cap, cap - 32, 8 * len(out), zlib.crc32(out)
    payload = body[:k] + index.to_bytes(width // 8, "big")
    buf = finish(h, payload)
    if len(buf) != cap:
        raise ValueError("Rate accounting mismatch")
    return buf, dict(header=32, regions=k, signs=h[10], padding=0, **stats)


def restore(data, p, public):
    if len(data) < 32:
        raise ValueError("Missing header")
    f = list(HEADER.unpack_from(data))
    k = f[9]
    if (
        f[0] != MAGIC
        or f[2] >= len(PROGRAMS)
        or f[6] != len(data)
        or f[7] != len(data) - 32
        or not 0 < k <= f[7]
        or finish(f, data[32:]) != data
    ):
        raise ValueError("Damaged filtered record")
    base = raw(f, data[32 : 32 + k])
    method = PROGRAMS[f[2]]
    width = 8 * (len(data) - 32 - k)
    out, _, stats, prob = stream(
        base, p, public, method, f[10], width, index=int.from_bytes(data[32 + k :], "big")
    )
    if len(out) * 8 != f[10] or zlib.crc32(out) != f[11]:
        raise ValueError("Corrupt recovered signs")
    return raw(f, data[32 : 32 + k] + out), prob, method, stats


def decode(data, p, public, transitions):
    angular, prob, _, stats = restore(data, p, public)
    groups = p["groups"][read(angular, p)["g"]]
    choice, ok = best_path(prob, groups, transitions)
    return groups[np.arange(len(groups)), choice], angular, dict(**stats, feasible=bool(ok))
