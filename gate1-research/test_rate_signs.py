"""Audit the direction and location of a one-sign intervention on a toy packet."""

import numpy as np
import pytest
import turn_wire
from rate_reverse import order
from rate_signs import prefix
from test_surface import sample
from turn_planes import constants, run, table


@pytest.mark.parametrize("gain", [6, 12])
def test_prefix_and_last_bit(gain):
    p, g, x = sample(44)
    p.update(constants(p))
    p[f"cdf{gain}"] = table(gain)

    def write(c):
        return turn_wire.write(p, g, x, c, "field", 1, gain)[0]

    full = write(128)
    assert prefix(full, 118) == write(118)
    with pytest.raises(ValueError):
        prefix(full, 129)
    with pytest.raises(ValueError):
        prefix(full, 32)
    packet = turn_wire.read(full, p)
    f, b = turn_wire.inspect(full)
    q = turn_wire.values(p, g, 1, gain)
    bits = np.unpackbits(np.frombuffer(b[f[9] :], "u1"), bitorder="little")
    preceding, _ = run(q, 1, len(bits) - 1, bits=bits[:-1])
    (pos,) = np.argwhere(packet["signs"] != preceding)
    now, event = order(full, p, *pos)
    assert event["index"] == len(bits) - 1 and event["byte"] == 127 and event["lsb"] == 7
    assert (now[-1] ^ full[-1]) == 128
    after = turn_wire.read(now, p)
    assert after["signs"][tuple(pos)] == -packet["signs"][tuple(pos)]
    j, axis = np.argwhere(packet["signs"] == 0)[0]
    with pytest.raises(ValueError, match="missing"):
        order(full, p, j, axis)
