from itertools import combinations

import numpy as np

from src.pansy_rules import CAT, MAIN, NAMESP, PRIMARY, TOTAL, offers, old, schedule


def test_bundle_matches_every_subset():
    rng = np.random.default_rng(108)
    forecast = rng.uniform(size=(2, 7, 8))
    forecast /= forecast.sum(axis=2, keepdims=True) * 1.3
    chosen = rng.integers(8, size=7)
    order = np.array([rng.permutation(8) for _ in chosen])
    item = dict(forecast=forecast, chosen=chosen, order=order)
    conf = rng.uniform(size=(3, 7))
    package, risk = offers(item, conf, (2, 8))
    for j, c in enumerate(chosen):
        w = np.array([1 + 2 * int(i >= 3) + 8 * int(i in order[j, 3:]) for i in range(8)])
        for k, x in enumerate(conf[:, j]):
            full = []
            bundle = []
            for p in forecast[:, j]:
                full.append(
                    1 - sum(p) + sum(w[i] * p[i] * (1 - x if i == c else 1) for i in range(8))
                )
                for t in range(1, 9):
                    bundle.extend(
                        (sum(w[i] * p[i] for i in a) - w[c] * p[c] * x) / t
                        for a in combinations(range(8), t)
                    )
            np.testing.assert_allclose(package[k, j], max(bundle), atol=1e-14)
            np.testing.assert_allclose(risk[k, j], max(full), atol=1e-14)


def test_control_routes_preserve_terminal_choices():
    assert MAIN == CAT[PRIMARY]
    for i in range(0, TOTAL, 29):
        a, m, _, _, h, s, r = schedule(i)
        assert CAT[i][0] == NAMESP[a]
        for j in (old(i), old(i, True)):
            b, n, _, scale, t, z, y = schedule(j)
            assert (b, n, scale, t, z, y) == (a, m, 1, h, s, r)


def test_source_deficit_counts_once():
    item = dict(
        forecast=np.array([[[0.8, 0.12, 0, 0, 0, 0, 0, 0]]]),
        chosen=np.array([0]),
        order=np.arange(8)[None],
    )
    b, r = offers(item, np.array([[0.5]]), (0, 0))
    np.testing.assert_allclose(b, [[0.4]])
    np.testing.assert_allclose(r, [[0.6]])
