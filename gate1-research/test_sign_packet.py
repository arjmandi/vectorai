import numpy as np
import pytest
import sign_packet
from angular_wire import inspect, read, write
from qa_wire import HEADER
from sign_law import logcost
from test_pool import break_bytes
from test_relation import inputs
from turn_wire import finish


def ideal(prob, labels, asset, guide):
    active = labels["valid"][asset["g"]]
    return active.astype(float) / active.sum(1, keepdims=True), dict(calls=1)


@pytest.mark.parametrize("setting", [0, 256, 512, -1])
def test_expand(setting, monkeypatch):
    def predict(k, pkt, p, public):
        return ideal(k, p, pkt, public)

    monkeypatch.setattr(sign_packet, "predict", predict)
    p, g, x = inputs(63)
    high, _ = write(
        p, g, x, 265, divisor=8, level=1, gain=12, slope=24.0, profile="active", shift=384
    )
    cap = 210
    buf, receipt = sign_packet.write(high, p, None, "single", setting, cap)
    assert len(buf) == cap
    assert (
        receipt["header"] + receipt["regions"] + (receipt["prefix"] + receipt["interval"]) // 8
        == cap
    )
    out, key, stats = sign_packet.restore(buf, p, None)
    assert key == "single" and stats["spare"] == receipt["spare"]
    assert out[32:] == high[32 : len(out)]
    assert inspect(out)[0][10] == receipt["signs"]
    full = read(high, p)
    low = read(out, p)
    mask = low["signs"] != 0
    np.testing.assert_array_equal(low["center"][mask], full["center"][mask])
    np.testing.assert_array_equal(low["signs"][mask], full["signs"][mask])
    for damaged in break_bytes(buf):
        with pytest.raises(ValueError):
            sign_packet.restore(damaged, p, None)
    f = list(HEADER.unpack_from(buf))
    f[11] ^= 1
    # Replacing the decoded checksum while recomputing the envelope is still detected.
    with pytest.raises(ValueError):
        sign_packet.restore(finish(f, buf[32:]), p, None)


def test_joint_probability():
    p = np.asarray([[0.2, 0.8]])
    v = np.ones_like(p, dtype=bool)
    # Both signs condition on one underlying public candidate.
    rates = np.asarray([[0.9, 0.1], [0.8, 0.2]])
    lp = np.log(rates).sum(0, keepdims=True)
    total = logcost(p, v, lp).item()
    tv = float(np.sum(p * np.prod(rates, axis=0)))
    np.testing.assert_allclose(total, -np.log2(tv))
    assert not np.isclose(total, -np.log2(np.prod(rates @ p[0])))
