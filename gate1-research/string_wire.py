"""Paid endpoint and UTF-8 path choices over existing public observations."""

import math

import numpy as np
from cavity_wire import MODES, predict
from modifier_wire import MAGIC as BASE
from modifier_wire import header
from modifier_wire import read as decode
from qa_wire import HEADER
from relation_law import DEPTH
from text_constraint import best_path
from turn_wire import finish

MAGIC = b"VAU1"
KEYS = {
    **{k: ("", "", k) for k in ("prior", "nominal", "direct", "exact")},
    **{
        k: ("omit", "full", k)
        for k in ("single", "frozen", "stack", "phase", "time", "long", "field")
    },
}
SETTINGS = ("raw", "average", "valid", "both")
OPTIONS = tuple((key, setting) for key in KEYS for setting in SETTINGS)


def tag(w, method, setting):
    f, b, _, _ = header(w)
    f[0], f[2] = MAGIC, OPTIONS.index((method, setting))
    if f[11] % 2:
        raise ValueError("Hard endpoint required")
    return finish(f, b)


def flat(buf):
    if len(buf) < 32:
        raise ValueError("Short header")
    f = list(HEADER.unpack_from(buf))
    if f[0] != MAGIC or f[2] >= len(OPTIONS) or f[6] != len(buf) or f[11] % 2:
        raise ValueError("Invalid text header")
    body = buf[32 : 32 + f[7]]
    if len(body) != f[7] or finish(f, body) != buf:
        raise ValueError("Corrupt text packet")
    method, setting = OPTIONS[f[2]]
    f[0], f[2] = BASE, 0
    base = finish(f, body)
    header(base)
    return method, setting, base


def retained(method):
    if method == "field":
        n = MODES["field"]
        h = DEPTH / n
        return (1.0 - h + h**2 / 2 - h**3 / 6 + h**4 / 24) ** n
    if method in ("phase", "time", "long", "frozen"):
        return math.exp(-DEPTH)
    if method not in KEYS:
        raise ValueError("Unknown rule")
    return 0.0


def remove(q, start, mass):
    if q.shape != start.shape or not 0 <= mass < 1:
        raise ValueError("Bad shape or retained mass")
    y = (q.astype(float) - mass * start.astype(float)) / (1 - mass)
    if not np.isfinite(y).all() or y.min() < -1e-6 or np.max(np.abs(y.sum(1) - 1)) > 1.0e-5:
        raise ValueError("Invalid normalized mixture")
    y = np.maximum(y, 0.0)
    return y / y.sum(1, keepdims=True)


def decode_choice(q, initial, groups, transitions, method, setting):
    if (method, setting) not in OPTIONS:
        raise ValueError("Unknown endpoint")
    mass = retained(method)
    if setting in ("average", "both") and mass:
        q = remove(q, initial, mass)
    if setting in ("valid", "both"):
        a, feasible = best_path(q, groups, transitions)
    else:
        a, feasible = q.argmax(1), None
    return groups[np.arange(len(groups)), a], feasible


def solve(buf, p, bank, public, transitions):
    method, setting, base = flat(buf)
    pkt, details = decode(base, p, bank)
    prob, meta = predict(KEYS[method], pkt, p, public)
    if retained(method) and setting in ("average", "both"):
        initial, _ = predict(KEYS["prior"], pkt, p, public)
    else:
        initial = None
    ids, ok = decode_choice(prob, initial, p["groups"][pkt["g"]], transitions, method, setting)
    return ids, dict(calls=meta["calls"], feasible=ok, unused=details["unused"])
