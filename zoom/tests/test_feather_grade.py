from dataclasses import replace

import numpy as np
import pytest

from src.feather_grade import SAMPLES, Quote, article_rows, checked, summarize


def synthetic(n=13):
    values = np.arange(n)
    group = values % 4
    reference = values % 2
    coords = np.column_stack([np.zeros(n, int), values, values + 2])
    metrics = np.column_stack([reference, reference, reference, reference]).astype(float)
    q = Quote(coords, metrics)
    other = replace(
        q,
        coords=coords + np.array([0, 5, 5]),
        metrics=np.column_stack([1 - reference, 1 - reference, reference, np.zeros(n)]),
    )
    return group, dict(equilibrium=q, main=other, step=q)


def test_article_sums():
    entries = {}
    for name, n in (("x", 13), ("y", 20)):
        group, quotes = synthetic(n)
        for role in SAMPLES:
            keep = group % 2 == 1 if role == "correct" else np.ones(n, bool)
            rows = article_rows(name, group, role, quotes, keep)
            for tag, v in rows.items():
                entries.setdefault(tag, []).extend(v)
    results, paired = summarize(entries, {"both": ("x", "y")}, ndraws=32)
    assert len(results) == 9 and len(paired) == 6
    for v in paired:
        assert v["n"] == (16 if v["role"] == "correct" else 33)
        if v["method"] == "step":
            assert v["same"] == v["tie"] == v["n"]
            assert v["f1_lo"] == v["f1_hi"] == 0.0
        elif v["role"] == "correct":
            assert v["win"] == 16 and v["f1"] == 1.0
        else:
            assert v["win"] == 16 and v["loss"] == 17
            assert v["f1"] == pytest.approx(-1 / 33)
        assert v["f1_lo"] <= v["f1"] <= v["f1_hi"]
    v = entries["opening__main"]
    for change in (dict(article=7), dict(grounded=9), dict(win=0.5), dict(tie=12)):
        with pytest.raises(ValueError):
            checked([dict(v[0], **change)])


def test_address_and_equality():
    group, quotes = synthetic()
    with pytest.raises(ValueError):
        article_rows(
            "x",
            group,
            "opening",
            dict(quotes, step=replace(quotes["step"], coords=quotes["step"].coords + 1)),
            group >= 0,
        )
    with pytest.raises(ValueError):
        article_rows(
            "x",
            group,
            "opening",
            dict(quotes, step=replace(quotes["step"], metrics=quotes["main"].metrics)),
            group >= 0,
        )
    with pytest.raises(ValueError):
        article_rows("x", group, "correct", quotes, group >= 0)


@pytest.mark.parametrize("mode", ["equilibrium", "step"])
def test_padding_and_gradients(mode):
    torch = pytest.importorskip("torch")
    from src.feather_net import Reader

    torch.manual_seed(19723)
    net = Reader(mode).eval()

    def trial(length):
        return (
            torch.randn(2, 7, 384),
            torch.arange(14).view(2, 7),
            torch.arange(7)[None, :] < torch.tensor([[5], [7]]),
            torch.randn(2, 384),
            torch.randn(2, length, 160),
            torch.arange(length * 2).view(2, length),
            torch.arange(length)[None, :] < torch.tensor([[3], [length]]),
            torch.randn(2, 7, 64),
            torch.rand(2, 7),
        )

    args = trial(21)
    a = net(*args)
    assert (a[0, 3:] == -10000.0).all() and (a[0, :3] > -10000.0).all()
    simple = tuple(
        x[:1, :5] if i in (0, 1, 2, 7, 8) else x[:1] if i == 3 else x[:1, :3]
        for i, x in enumerate(args)
    )
    b = net(*simple)
    torch.testing.assert_close(a[:1, :3], b, atol=5e-6, rtol=1e-5)
    b.sum().backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in net.parameters())
    assert net.refine.coefficients.weight.grad.abs().max() > 0
    assert sum(t.numel() for t in net.parameters()) == 192742


def test_point_order():
    ptr = np.array([0, 2, 4, 6])
    slots = np.array([[0, 1], [2, 4], [0, 2], [4, 7], [1, 2], [2, 3]])
    ids = np.array([[0, 2, 1], [2, 1, 0]])
    rank = np.array([1, 1])
    head = np.array([[1.0, 2.0, 1, 1, 1, 1], [0.0, 2.0, 1, 1, 1, 1]])
    from experiments.feather_grade import points

    expected = np.array([[1, 2, 3], [1, 0, 7]])
    for pred in (head, np.repeat(head[:, None, :], 3, axis=1)):
        assert np.array_equal(points(ids, ptr, slots, pred, rank), expected)
