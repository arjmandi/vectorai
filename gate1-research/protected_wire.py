"""A separate paid method tag for the four local-protection interventions."""

from protected_map import RULES, VARIANTS
from qa_wire import HEADER
from turn_wire import finish
from zone_wire import inspect, read

MAGIC = b"VAP3"
ARMS = tuple((name, mode) for name in RULES for mode in VARIANTS)


def wrap(packet, rule, operation):
    f, b = inspect(packet)
    if f[11] != 0:
        raise ValueError("First choices require a hard endpoint")
    fields = list(f)
    fields[0], fields[2] = MAGIC, ARMS.index((rule, operation))
    return finish(fields, b)


def flat(w):
    if len(w) < HEADER.size:
        raise ValueError("Short intervention record")
    f = list(HEADER.unpack_from(w))
    if f[0] != MAGIC or f[2] >= len(ARMS) or f[6] != len(w) or f[11] != 0:
        raise ValueError("Bad intervention record")
    b = w[32 : 32 + f[7]]
    if len(b) != f[7] or finish(f, b) != w:
        raise ValueError("Invalid checksum, payload or padding")
    arm = ARMS[f[2]]
    from counter_reader import METHODS
    from zone_wire import MAGIC as BASE

    f[0], f[2] = BASE, METHODS.index("field")
    base = finish(f, b)
    inspect(base)
    return arm, base


def unpack(w, p):
    (rule, operation), base = flat(w)
    return rule, operation, read(base, p)
