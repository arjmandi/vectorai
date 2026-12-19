"""Paired date protocol tests independent of all document and model assets."""

import numpy as np
import pytest
import torch
from angular_wire import read, write
from counter_check import packet, scores, selected
from counter_reader import METHODS, compatible, flat, probability, tag, unique_or_prior
from counter_write import MENU
from relation_attention import WIDTH, Context
from test_pool import break_bytes
from test_relation import inputs


@pytest.mark.parametrize("profile,shift", MENU)
def test_counter_wire(profile, shift):
    p, g, x = inputs(42)
    w, r = write(
        p, g, x, 148, level=1, gain=12, slope=24.0, divisor=128, profile=profile, shift=shift
    )
    charge = dict(rate=r, profile=profile, shift=shift)
    for k in METHODS:
        for soft in (False, True):
            b = tag(w, k, soft)
            name, base = flat(b)
            packet(b, k, dict(charge, soft=soft), len(g), 148)
            assert name == k and base[32:] == b[32:] == w[32:]
            t = read(base, p)
            assert t["soft"] == soft
            np.testing.assert_array_equal(t["g"], g)
            for bad in break_bytes(b):
                with pytest.raises(ValueError):
                    flat(bad)
    with pytest.raises(ValueError):
        flat(w)
    with pytest.raises(ValueError):
        tag(w, "qa", False)


def test_nominal_unambiguous():
    q = np.tile([0.1, 0.2, 0.7], (3, 1))
    match = np.array([[False, True, False], [True, True, False], [False, False, False]])
    out = unique_or_prior(q, match)
    np.testing.assert_array_equal(out[0], [0.0, 1.0, 0.0])
    np.testing.assert_array_equal(out[1:], q[1:])


def test_nominal_and_field():
    torch.manual_seed(24)
    p, g, x = inputs(28)
    g[:4] = 13
    w, _ = write(
        p, g, x, 112, level=1, gain=12, slope=24.0, divisor=128, profile="active", shift=384
    )
    pkt = read(w, p)
    net = Context().eval()
    f = torch.randn(int(p["groups"].max()) + 1, WIDTH)
    f[0] = 0
    public = (net, f, torch.from_numpy(p["prior"]))
    match = compatible(p, pkt)
    assert not match[:4, -1].any()
    got = {}
    for k in METHODS:
        q, calls = probability(pkt, p, public, k)
        np.testing.assert_allclose(q.sum(1), 1.0, atol=1e-6)
        assert np.isfinite(q).all() and (q[:4, -1] == 0).all()
        got[k] = q
    np.testing.assert_array_equal(got["nominal"], unique_or_prior(got["prior"], match))
    assert not np.allclose(got["field"], got["prior"])


def test_fair_selection_and_rate():
    opts = [
        dict(profile=m, shift=s, soft=soft, loss=0.1, mismatch=0, sse=1.0, calls=16)
        for m, s in MENU
        for soft in (False, True)
    ]
    trial = dict(choices=opts, index=0, **opts[0])
    selected("field", trial, 32, 10.0)
    for mutation in (dict(index=1), dict(calls=1), dict(loss=0.0), dict(choices=opts[:-1])):
        with pytest.raises(ValueError):
            selected("field", {**trial, **mutation}, 32, 10.0)


def test_no_missing_intervention_or_windows():
    trace = [
        dict(
            qid="a",
            verified=1,
            exact=1,
            located=1,
            correct_surface=1,
            range=[1, 2],
            levels=[1, 1, 0],
        )
    ]
    ref = dict(
        tokens=9,
        nq=1,
        verified=1,
        edits=[0, 1],
        top1=8,
        trace=trace,
        exact=1,
        located=1,
        raw_48=1,
        raw_112=1,
        raw_224=0,
    )
    item = dict(ref, preserved=1, lost=0, gained=0)
    scores(item, ref, 9, 1, 2)
    for failed in (
        dict(edits=[]),
        dict(edits=[0, 0]),
        dict(trace=[dict(trace[0], levels=[1, 0, 1])]),
        dict(gained=1),
    ):
        with pytest.raises(ValueError):
            scores({**item, **failed}, ref, 9, 1, 2)
