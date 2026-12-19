from dataclasses import replace

import numpy as np
import pytest
from interpreter import decode
from machine import attributes, criteria, packet, profiles, tree, tree_fit, writer
from machine.equation import SIZES, restore
from machine.reader import read
from machine.words import codes, predict
from machine.words import decode as wording

rng = np.random.default_rng(952)
h = rng.normal(size=(79, 24)) * 0.21
head = rng.normal(size=(25, sum(attributes.WIDTHS)))
word = {
    "w1": rng.normal(size=(24, 4)),
    "b1": np.zeros(4),
    "w2": rng.normal(size=(4, 4)),
    "b2": np.zeros(4),
    "values": np.array([0, 1, 1, 2]),
    "offsets": np.array([0, 2, 4]),
    "vocab": np.array(["", "a", "b"]),
}
inverse = {
    "in": rng.normal(size=(96, 18)),
    "b0": np.zeros(18),
    "out": rng.normal(size=(18, 32)),
    "b1": np.zeros(32),
}
model = {k: rng.normal(size=s) * 0.04 for k, s in SIZES.items()}


def test_infer():
    a, c = attributes.infer(h, head)
    assert attributes.typed(a) == decode(h, head)
    assert np.all(c >= 0)
    assert attributes.histogram(a).sum() == pytest.approx(5.0)
    for n in (1, 19, 79):
        assert np.isfinite(attributes.features(h[:n], 64, head)).all()
    with pytest.raises(ValueError):
        attributes.features(h, 33, head)


def test_keys():
    arr = np.array([[0, 1, 2, -1, -1]] * 44)
    arr[24] = [1, 1, 3, -1, -1]
    src = criteria.indices(arr)
    assert (src[0][:, 1] - src[0][:, 0] == 16).all()
    assert src[1].tolist() == [[23, 24], [24, 25]]
    assert src[2].tolist() == [43]


def test_slot_labels():
    assert codes(["a", "b b", "? a"], word).tolist() == [[1, 0], [2, 2], [-1, 1]]
    assert wording(codes(["a", "b b"], word), word) == ["a", "b b"]
    with pytest.raises(ValueError):
        codes(["a b c"], word)


def test_zero_loss():
    src = criteria.source(h, head, word)
    r = dict(
        fields=src.fields,
        early=src.fields,
        prefix=src.fields,
        confidence=np.zeros(len(h)),
        z=h,
        slots=predict(h, word),
    )
    c = writer.Candidate("ode", 15, 4)
    expected = np.zeros(len(profiles.METRICS))
    expected[-2:] = 1.0
    np.testing.assert_allclose(criteria.costs(src, r, c, 60, 60), expected)
    assert criteria.work(len(h), replace(c, family="direct")) < 1
    assert criteria.work(len(h), replace(c, flags=13)) < 1
    assert criteria.polarity(src.fields, src.fields) == 0.0
    assert criteria.wording(np.array([1, 0, 2, 3]), np.array([1, 1, 0, 3])) == 0.5


@pytest.mark.parametrize("fam", packet.FAMILIES)
@pytest.mark.parametrize("flag", [0, 3, 6, 9, 13, 15])
@pytest.mark.parametrize("rate", [3, 4])
def test_signs(fam, flag, rate):
    c = writer.Candidate(fam, flag, rate)
    a = writer.generate(h, 74, c, profiles.NAMES[1], inverse)
    b = writer.generate(h, 74, c, profiles.NAMES[2], inverse)
    d, p, n, s = packet.read(a)
    assert len(a) == c.budget(74) and p == 1 and n == len(h) and d.code == c.code
    assert a != b and np.array_equal(s, packet.read(b)[3])
    out = read(a, model, head, word)
    assert np.array_equal(out["z"], restore(a, model)[1])
    assert np.array_equal(out["slots"], predict(out["z"], word))
    assert "prefix" in read(packet.prefix(b), model, head, word)


@pytest.mark.parametrize("v", [0, 1])
def test_tree(v):
    table = tree_fit.train(h, attributes.infer(h, head)[0], v)
    for n in (4, 17, 79):
        for size in range(2, n + 1):
            data = tree.write(h[:n], 32 + size, v, 2, table)
            assert len(data) == 32 + size
            p = tree.prefix(data)
            assert len(p) == 28 + size // 2
            a, b = tree.read(data, table)
            assert np.array_equal(a, tree.read(p, table)[1])
            d = tree.split_counts(n, size * 8)
            for i, k in enumerate(d):
                level = table[2**k : 2 ** (k + 1)].astype(float)
                assert np.linalg.norm(h[i] - b[i]) == pytest.approx(
                    np.linalg.norm(h[i] - level, axis=1).min()
                )
            for j in (0, -1, 28):
                bad = bytearray(data)
                bad[j] ^= 1
                with pytest.raises(ValueError):
                    tree.read(bad, table)


def test_estimator():
    x = np.arange(100.0)[:, None]
    outcomes = np.ones((100, 2, len(profiles.METRICS))) * 0.5
    outcomes[:, 0, profiles.METRICS.index("wording")] = x[:, 0] / 100
    outcomes[:, 1, profiles.METRICS.index("work")] = 0
    policy = writer.fit(x, outcomes)
    a, b = "traceable_generation", "repeated_inference"
    assert writer.choose(x[0], policy, a) == 0 and writer.choose(x[-1], policy, a) == 1
    assert writer.choose(x[0], policy, b) == writer.choose(x[-1], policy, b) == 1
    for rule in ("purpose", "fixed"):
        assert writer.choose(x[0], policy, a, rule) == writer.choose(x[-1], policy, a, rule)
    for rule in ("content", "fixed"):
        assert writer.choose(x[0], policy, a, rule) == writer.choose(x[0], policy, b, rule)
    with pytest.raises(ValueError):
        writer.fit(x, -outcomes)
    with pytest.raises(ValueError):
        writer.choose(x[0], policy, a, "bad")
