import numpy as np

from src.caraway_features import addr, bins, features, fold, peak, scans


def sample():
    return dict(
        id="x",
        title="Ann",
        question="When did Ann move to Wales?",
        tokens=[
            None,
            "Ann",
            "moves",
            "to",
            "Wales",
            None,
            None,
            "No",
            "new",
            "sign",
            "in",
            "1992",
            ".",
        ],
        candidates=[[0, 6, 1], [1, 4, 0], [6, 7, 0], [7, 13, 1], [5, 7, 1], [10, 13, 0]],
    )


def test_scans_direct_integral():
    rng = np.random.default_rng(16)
    for n in (0, 1, 7, 105):
        x = rng.random(n)
        pos = np.arange(n)
        sep = pos[:, None] - pos
        for scale in (12, 48):
            a, b = scans(x, scale)
            kernel = np.tril(np.exp(-np.abs(sep) / scale), -1)
            assert np.allclose(a, kernel @ x, rtol=0, atol=2e-13)
            assert np.allclose(b, kernel.T @ x, rtol=0, atol=2e-13)
            assert np.allclose(bins(x, scale), (np.abs(sep) < scale) @ x)


def test_match_and_impulse_order():
    s = sample()
    w, ids, c, a, b = addr(s)
    assert a.tolist() == [0, 0, 4, 4, 4, 7] and b.tolist() == [4, 3, 4, 10, 4, 10]
    keys, ends, x, p, (v, signals) = features(s, True)
    y = dict(zip(keys, x.T, strict=True))
    assert ends[0] < ends[1] < ends[2] == x.shape[1]
    assert len(set(keys)) == len(keys)
    assert y["presence"][0] == 3 and y["literal_presence"][0] == 2
    assert y["years"][3] == 1 and y["negations"][3] == 1
    assert y["next_bm25"][0] == y["bm25"][1]
    assert y["prev_coverage"][2] == y["coverage"][1]
    assert p[2] == -1 and v[4:].sum() == 0
    assert y["left_12"][3] > 0 and y["right_12"][0] == 0
    for scale, (box, lhs, rhs) in signals.items():
        z = "_" + str(scale)
        for i, (lft, end) in enumerate(zip(a, b, strict=True)):
            if end <= lft:
                continue
            u = slice(lft, end)
            assert np.isclose(y["peak_sum" + z][i], (lhs + v + rhs)[u].max())
            assert np.isclose(y["box" + z][i], box[u].max())
    assert len(ids) == len(w)


def test_empty_fallback_and_stable_ties():
    assert fold("Oh! Blue") == fold("oh_blue")
    s = sample()
    s.update(tokens=[None, None], question="?", candidates=[[0, 1, 1], [0, 2, 1]])
    _, _, x, p, _ = features(s)
    assert len(x) == 2 and np.isfinite(x).all() and (p == -1).all()
    s["candidates"] = []
    assert features(s)[2].shape[0] == 0
    a, b = peak(np.asarray([1, 1, 1]), np.array([0, 2, 2]), np.array([3, 3, 2]))
    assert a.tolist() == [1, 1, 0] and b.tolist() == [0, 2, 3]


def test_bm25_check_and_nonlocal():
    s = sample()
    s.update(
        question="Wales",
        tokens="Wales Alpha Wales Bravo Delta".split(),
        candidates=[[0, 3, 1], [2, 5, 0], [3, 5, 1]],
    )
    keys, _, data, _, _ = features(s)
    y = dict(zip(keys, data.T, strict=True))
    freq = np.array([2, 1, 0])
    penalty = 1.2 * (0.25 + 0.75 * np.array([3, 3, 2]) / (8 / 3))
    assert np.allclose(y["bm25"], 2.2 * np.log(4 / 2.5) * freq / (freq + penalty))
    assert y["presence"][-1] == 0 and y["left_12"][-1] > 0
