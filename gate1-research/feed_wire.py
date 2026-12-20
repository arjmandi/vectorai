"""One 12-byte envelope covering all residual and restart competitors."""

import zlib

import numpy as np
import torch
from angular_wire import inspect, read
from compact_wire import SIZE, checksum, pack, unpack
from dyadic_price import price
from feed_prior import LAYERS, predict
from prior_equation import PROBES, step
from qa_wire import MAX_SIGNS
from refresh_wire import stream as filtered
from sign_interval import PRECISION
from sign_packet import raw
from sign_refresh import Filter
from text_constraint import best_path

VERSION = 22
PROGRAMS = PROBES + LAYERS
FIELDS = ("field", "force", "restart_field", "restart_force")
DIRECT = tuple(s for s in PROGRAMS if s not in FIELDS)


class Predictor(Filter):
    def forecast(self, program, z, loglike, *, t=1.0, steps=2):
        if program not in PROGRAMS or steps != 2 or t != 1.0:
            raise ValueError("No matching deployment rule")
        obs = self.attach(loglike)
        out = (predict if program in LAYERS else step)(self, program, z, obs)
        q = self.posterior(out, obs)[: self.model.n]
        if not torch.isfinite(q).all() or not torch.isfinite(out).all():
            raise ValueError("Nonfinite forecast")
        return out, q.numpy()


def run(base, p, public, name, count, width, **options):
    return filtered(
        base, p, public, name, count, width, factory=Predictor, programs=PROGRAMS, **options
    )


def fields(f, name, cap, count):
    k = f[9]
    if (
        name not in PROGRAMS
        or not 1 <= k <= cap - SIZE
        or not 2 <= f[5] <= 1024
        or not 0 <= count <= MAX_SIGNS * f[5]
        or count % 8
    ):
        raise ValueError("Unsupported profile")
    hi, lo = divmod(PROGRAMS.index(name), 8)
    return pack((VERSION, hi, lo, f[3], f[4], f[5] - 1, cap - 1, f[8], k - 1, count // 8))


def header(data):
    if len(data) < SIZE:
        raise ValueError("Truncated record")
    v, hi, lo, level, order, n, cap, s, k, c = unpack(data[:8])
    if v != VERSION or cap + 1 != len(data) or hi * 8 + lo >= len(PROGRAMS):
        raise ValueError("Invalid version, method or size")
    name = PROGRAMS[hi * 8 + lo]
    f = [b"", 1, 0, level, order, n + 1, cap + 1, cap + 1 - SIZE, s, k + 1, 8 * c, 0, 0]
    if fields(f, name, len(data), 8 * c) != data[:8]:
        raise ValueError("Noncanonical header")
    return f, name


def assemble(f, name, regions, signs, index, nbytes):
    cap = SIZE + len(regions) + nbytes
    head = fields(f, name, cap, len(signs) * 8)
    payload = regions + index.to_bytes(nbytes, "big")
    record = head + checksum(head, payload, zlib.crc32(signs)) + payload
    if len(record) != cap or f[9] != len(regions):
        raise ValueError("Cost mismatch")
    return record


def write(angular, p, public, name, cap=None):
    """Shortest exact path if cap omitted, longest byte-aligned prefix otherwise."""
    f, body = inspect(angular)
    k, count = f[9:11]
    if f[2] or f[11] or (cap is not None and not SIZE + k <= cap <= 512):
        raise ValueError("Only hard measurements supported at this rate")
    width = PRECISION * count if cap is None else 8 * (cap - SIZE - k)
    base = raw(f, body[:k])
    out, index, info, interval = run(base, p, public, name, count, width, measured=body[k:])
    nbytes = width // 8
    if cap is None:
        if out != body[k:] or interval is None or interval.order != width:
            raise ValueError("Missing complete path")
        nbytes, index = price(interval)
        digits, _ = price(interval, 1)
        if (digits + 7) // 8 != nbytes:
            raise ValueError("Non-nested dyadic grids")
        info.update(
            exact_bits=digits,
            surprise=width - info["spare"],
            interval=8 * nbytes,
            spare=info["spare"] + 8 * nbytes - width,
        )
    data = assemble(f, name, body[:k], out, index, nbytes)
    return data, dict(header=SIZE, regions=k, signs=len(out) * 8, padding=0, **info)


def restore(data, p, public):
    f, name = header(data)
    k, count = f[9:11]
    payload = data[SIZE:]
    base = raw(f, payload[:k])
    out, _, info, q = run(
        base,
        p,
        public,
        name,
        count,
        8 * (len(payload) - k),
        index=int.from_bytes(payload[k:], "big"),
    )
    if 8 * len(out) != count or checksum(data[:8], payload, zlib.crc32(out)) != data[8:SIZE]:
        raise ValueError("Bad decoded path")
    expanded = raw(f, payload[:k] + out)
    return expanded, name, q, info


def decode(data, p, public, transitions):
    expanded, _, q, info = restore(data, p, public)
    groups = p["groups"][read(expanded, p)["g"]]
    choice, ok = best_path(q, groups, transitions)
    return groups[np.arange(len(groups)), choice], expanded, dict(**info, feasible=bool(ok))
