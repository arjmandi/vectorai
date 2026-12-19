"""Small independent checks on the order charge, attention, grouping and mixed-rate frames."""

from itertools import combinations

import numpy as np
import pytest
import torch
from qa_data import Source
from relation_attention import WIDTH, Context, geometry
from relation_blocks import combine, cut
from relation_law import NEW, Flow
from relation_order import EXTRA, compress, expand
from relation_static import SPLIT, fit, layout, solve
from relation_wire import PROFILES, read, tag, write
from test_pool import break_bytes
from test_surface import sample
from turn_planes import constants, table


@pytest.mark.parametrize("sizes", [(5, 7, 10, 5, 12, 9), (16, 4, 13, 16, 6), (4, 7, 3, 13, 5)])
def test_blocks_exact(sizes):
    t = 18
    k = int(np.rint((sum(sizes) + 2 * (len(sizes) - 1)) / t))

    def energy(bounds):
        return sum((sum(sizes[a:b]) + 2 * (b - a - 1) - t) ** 2 for a, b in bounds)

    best = []
    for mid in combinations(range(1, len(sizes)), k - 1):
        best.append(energy(list(zip((0, *mid), (*mid, len(sizes)), strict=True))))
    out = cut(sizes, target=t, bound=50)
    assert out[0][0] == 0 and out[-1][1] == len(sizes)
    assert len(out) == k and energy(out) == min(best)
    with pytest.raises(ValueError):
        cut([90], target=10, bound=45)


def test_offset_and_separator():
    class Fake:
        def encode(self, text, add_special_tokens=False):
            return type("Encoding", (), dict(ids=[ord(c) + 4 for c in text]))

        def decode(self, ids, skip_special_tokens=False):
            return "".join(chr(i - 4) for i in ids)

    def single(s):
        return Source(
            s,
            np.array([]),
            [
                dict(
                    qid=s,
                    question="Which?",
                    answers=[s[1:]],
                    detected_answers=[dict(text=s[1:], char_spans=[[1, len(s) - 1]])],
                )
            ],
            s,
        )

    left = single("one")
    right = single("four")
    result = combine(Fake(), [left, right], 5)
    assert result.text == "one\n\nfour"
    assert result.question_rows[1]["detected_answers"][0]["char_spans"] == [[6, 8]]
    assert right.question_rows[0]["detected_answers"][0]["char_spans"] == [[1, 3]]
    assert result.group == 5


def inputs(n):
    p, g, x = sample(n, width=7)
    p["groups"] += 1
    p["valid"][13, -1] = False
    p["groups"][13, -1] = 0
    p.update(constants(p))
    p["cdf12"] = table(12)
    p["order"] = np.tile(np.arange(1025, dtype="i8"), (1024, 1))
    return p, g, x


@pytest.mark.parametrize("key", EXTRA)
def test_region_order(key):
    p, g, _ = inputs(19)
    for indices in (g, np.array([1023]), np.tile([1, 4, 7, 2], 55), np.arange(0, 1024, 7)):
        w = compress(indices, p, key)
        np.testing.assert_array_equal(expand(w, len(indices), p, key), indices)
        for t in (w[:-1], w + bytes(1)):
            with pytest.raises(ValueError):
                expand(t, len(indices), p, key)


@pytest.mark.parametrize("profile", PROFILES)
def test_relation_wire(profile):
    p, g, x = inputs(1266)
    key = EXTRA[-2]
    region = key, compress(g, p, key)
    w, r = write(p, g, x, 2048, level=1, gain=12, slope=24.0, profile=profile, region=region)
    assert len(w) == 2048
    assert 8 * (r["header"] + r["regions"] + r["padding"]) + r["signs"] + r["rounding"] == 8 * 2048
    t = read(tag(w, "field", True), p)
    assert t["soft"] and t["method"] == "field" and t["profile"] == profile
    assert np.count_nonzero(t["signs"]) == r["signs"]
    np.testing.assert_array_equal(t["g"], g)
    for bad in break_bytes(w):
        with pytest.raises(ValueError):
            read(bad, p)


def test_attention_recipients():
    torch.manual_seed(7)
    net = Context().eval()
    x = torch.randn(1, 9, WIDTH)
    c = torch.randn_like(x)
    setup = geometry(9)
    a, _ = net.weights(x, c, x, setup)
    assert torch.all(a.diagonal(dim1=-1, dim2=-2) == 0)
    torch.testing.assert_close(a.sum(-1), torch.ones_like(a.sum(-1)))
    y = x.clone()
    y[0, 3] *= -1.0
    base = net(x, c, x, setup)
    other = net(x, c, y, setup)
    torch.testing.assert_close(base[0, 3], other[0, 3])
    assert not torch.allclose(base[0, 2], other[0, 2])
    with pytest.raises(ValueError):
        geometry(1)


def test_flow():
    torch.manual_seed(113)
    p, g, x = inputs(13)
    g[:4] = 13
    w, _ = write(p, g, x, 55, level=1, gain=12)
    pkt = read(w, p)
    net = Context().eval()
    f = torch.randn(int(p["groups"].max()) + 1, WIDTH)
    f[0] = 0
    field = Flow(pkt, p, (net, f, torch.from_numpy(p["prior"])))
    uniform = field.valid.float() / field.valid.sum(1, keepdim=True)
    ref = field.rate * field.p0
    for i, group in enumerate(g):
        for j in np.flatnonzero(g == group):
            if i != j:
                ref[i] += uniform[j]
    torch.testing.assert_close(ref, field.prior(uniform))
    for mode in NEW:
        field.calls = 0
        q = field.solve(mode)
        assert torch.all(q >= 0.0) and torch.all(q[~field.valid] == 0.0)
        torch.testing.assert_close(q.sum(1), torch.ones(len(g)))
        if mode == "field":
            assert field.calls == 16
    one = field.solve("single")
    frozen = field.solve("frozen")
    torch.testing.assert_close(frozen, np.exp(-3) * field.local + (1.0 - np.exp(-3)) * one)
    assert not torch.allclose(field.solve("field"), frozen)


@pytest.mark.parametrize("n,cap", [(1261, 1792), (1300, 2048), (1232, 2048), (1376, 1792)])
def test_mixed_allocation(n, cap):
    rows = layout(n, cap)
    assert sum(length for _, _, length in rows) == n
    assert (cap - 32) * 8 - 2 <= sum(width * length for _, width, length in rows) <= (cap - 32) * 8
    assert all(sum(SPLIT[rate]) == rate for _, rate, _ in rows)
    with pytest.raises(ValueError):
        layout(n, 32)


@pytest.mark.parametrize("method", ["rvq", "pca", "svd"])
def test_state_packets(method):
    rng = np.random.default_rng(815)
    d = 768
    x = rng.normal(size=(107, d)).astype("f4")
    p = dict(
        mu=np.zeros(d, "f4"),
        basis=np.eye(d, dtype="f4"),
        axis=np.arange(96),
        levels=np.zeros((96, 5, 16), "f4"),
        coarse=rng.normal(size=(256, d)),
        first10=rng.normal(size=(128, d)),
        first11=rng.normal(size=(256, d)),
        second10=rng.normal(size=(8, d)),
        second11=rng.normal(size=(8, d)),
    )
    cap = 175
    w, r = fit(x, p, {}, method, cap)
    assert len(w) == cap == r["header"] + r["body"] + r["padding"]
    assert r["quantized_bits"] + r["fill_bits"] == r["body"] * 8
    value = solve(w, p, {})
    assert value.shape == x.shape and np.isfinite(value).all()
    for bad in break_bytes(w):
        with pytest.raises(ValueError):
            solve(bad, p, {})
