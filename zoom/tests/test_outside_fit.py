from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")


@pytest.fixture(autouse=True)
def cpu():
    prior = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prior)


def tiny(tmp_path, monkeypatch):
    from experiments import outside_fit as fit
    from src import outside_set as data

    root = tmp_path / "aperture"
    root.mkdir()
    checks = tmp_path / "checks"
    checks.mkdir()
    home = tmp_path / "outside"
    home.mkdir()
    monkeypatch.setattr(data, "ROOT", root)
    monkeypatch.setattr(data, "HOME", home)
    monkeypatch.setattr(data, "CACHE", tmp_path)
    monkeypatch.setattr(fit, "CACHE", tmp_path)
    p = np.array([0, 5, 7, 10])
    q = np.array([0, 4, 7])
    pairs = np.array([[0, 1], [2, 1]])
    pos = np.array(
        [[0, 4], [5, 7], [8, 11], [12, 16], [17, 19], [0, 2], [3, 7], [0, 4], [5, 6], [7, 10]]
    )
    for method in ["tune", "fit", "spare"]:
        np.savez(root / f"{method}_doc.npz", ids=np.arange(10) + 201, ptr=p, slots=pos)
        np.savez(root / f"{method}_query.npz", ids=np.arange(7) + 181, ptr=q)
        np.savez(root / f"{method}_labels.npz", labels=[0, 2], bounds=[[[0, 4]], [[0, 6]]])
        head = np.zeros((2, 2, 6))
        head[:, :, 2] = [[1, 0], [1, 1]]
        np.savez(
            home / f"{method}.npz",
            starts=np.zeros((4, 4), "i"),
            code=np.ones((10, 96), "i1"),
            scale=np.ones((10, 1), "f2"),
            head=head,
            logits=np.ones((12, 3), "f2"),
            rows=np.arange(2),
            pairs=pairs,
        )
        if method == "tune":
            np.savez(
                checks / f"{method}-input.npz", rows=np.arange(2), ids=pairs, prior=[[0, 1], [1, 2]]
            )
        else:
            np.savez(
                root / f"{method}_teacher.npz",
                q=[0, 0, 1, 1],
                doc=pairs.ravel(),
                ptr=[0, 6, 9, 13, 16],
                logit=np.zeros((16, 2), "f2"),
            )
    return data, fit, pos


def test_fit(tmp_path, monkeypatch):
    data, fit, pos = tiny(tmp_path, monkeypatch)
    panel = data.Study.load(("fit", "spare"))
    np.testing.assert_array_equal(panel.frame.j, [0, 1, 2, 1, 3, 4, 5, 4])
    np.testing.assert_array_equal(panel.frame.i, [0, 0, 1, 1, 2, 2, 3, 3])
    np.testing.assert_array_equal(
        panel.targets.labels, np.array([[0, 0], [-1, -1], [0, 1], [-1, -1]] * 2)
    )
    t = np.array([1, 4, 0, 6])
    b = panel.pack(t, [1, 0, 2, 3])
    assert np.array_equal(b.size, [2, 5, 5, 3])
    assert panel.bank.hint.shape == (24, 3)
    assert panel.bank.code.shape == (20, 96)
    tune = data.Study.load(("tune",), supervised=False)
    assert tune.targets is None
    take = fit.ranking("tune", tune)
    np.testing.assert_array_equal(take, [0, 3])
    truth = SimpleNamespace(
        docs=["dogs go out very far", "if warm", "cats p out"],
        labels=np.array([0, 2]),
        refs=[["dogs"], ["cats p"]],
    )
    scores = np.zeros((2, 2, 17))
    scores[:, :, 1] = 1
    scores[:, 1, 1] = 2
    z = fit.grade(tune, [(1, scores), (3, scores)], take, truth, pos, tune.starts[take])
    assert len(z) == 4
    for v in z:
        assert v["inside"] == v["source"] == 1
        assert v["em"] == (0.5 if v["depth"] == 7 else 0)
        assert v["location"] == (1 if v["depth"] == 7 else 0)
        assert v["f1"] == (0.5 if v["depth"] == 7 else 1 / 3)


def test_chosen():
    from experiments.outside_fit import chosen

    x = [dict(epoch=k, selection=p) for k, p in [(1, 0.7), (2, 0.75), (3, 0.75)]]
    assert chosen(x) == 2
    with pytest.raises(ValueError):
        chosen(x[:2])
    with pytest.raises(ValueError):
        chosen([*x, dict(epoch=2, selection=np.nan)])
    with pytest.raises(ValueError):
        chosen([*x, dict(epoch=3, selection=0)])
