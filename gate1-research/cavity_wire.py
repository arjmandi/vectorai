"""One charged mode, profile and recurrence policy over the common sign schedule."""

import numpy as np
from cavity_law import infer
from counter_reader import METHODS, probability
from modifier_wire import MAGIC as BASE
from modifier_wire import header as standard
from modifier_wire import read as unpack
from qa_wire import HEADER
from schedule_law import PROFILES
from turn_wire import finish

MAGIC = b"VAH1"
MODES = {"single": 1, "frozen": 24, "stack": 4, "phase": 8, "time": 16, "long": 32, "field": 8}
POLICIES = ("ordinary", "omit", "hold", "external")
CHOICES = tuple((a, b, c) for a in POLICIES for b in PROFILES for c in MODES)
OPTIONS = tuple(("", "", key) for key in METHODS) + CHOICES


def tag(w, key, soft=False):
    f, b, _, _ = standard(w)
    f[0], f[2], f[11] = MAGIC, OPTIONS.index(key), (f[11] // 2) * 2 + int(bool(soft))
    return finish(f, b)


def flat(buf):
    if len(buf) < 32:
        raise ValueError("Missing header")
    f = list(HEADER.unpack_from(buf))
    if f[0] != MAGIC or f[2] >= len(OPTIONS) or f[6] != len(buf):
        raise ValueError("Unknown combination or length")
    body = buf[32 : 32 + f[7]]
    if len(body) != f[7] or finish(f, body) != buf:
        raise ValueError("Payload error")
    key = OPTIONS[f[2]]
    f[0], f[2] = BASE, 0
    base = finish(f, body)
    standard(base)
    return key, base


def predict(key, pkt, p, public):
    policy, profile, method = key
    if key not in OPTIONS:
        raise ValueError("Unregistered reader")
    if not policy:
        q, calls = probability(pkt, p, public, method)
        return q, dict(
            calls=calls,
            edges=0,
            minimum=float(q.min()),
            sum_error=float(np.abs(q.sum(1) - 1.0).max()),
        )
    return infer(
        pkt,
        p,
        public,
        profile,
        "time" if method == "long" else method,
        MODES[method],
        policy=policy,
    )


def read(buf, p, bank):
    key, base = flat(buf)
    pkt, details = unpack(base, p, bank)
    return key, pkt, details
