import numpy as np

from experiments.last_read import CASES, CUTS, LAYOUT, RULES, evaluate_routes, prices
from src.last import Route


def test_replay():
    rng = np.random.default_rng(763)
    for tied in (False, True):
        n = 101
        base = rng.normal(size=(n, 51))
        rich = base + rng.normal(scale=0.2, size=(n, 51))
        if tied:
            base = np.rint(base)
            rich = np.rint(rich)
        quant = np.stack([Route(a, b).needs() for a, b in zip(base, rich, strict=True)])
        controls = prices(quant)
        tab = evaluate_routes(base, rich, np.full(51, 7), controls)
        assert len(controls) == 15
        for k, shape in LAYOUT.items():
            assert tab[k].shape == (n, *shape)
        assert np.all(tab["depth"] <= 51)
        assert np.all(np.diff(tab["depth"], axis=2) >= 0)
        np.testing.assert_array_equal(tab["work"], tab["depth"] * 7)
        for j, (alpha, rule) in enumerate(CASES):
            d = tab["depth"][:, j]
            correct = np.all(d >= tab["last"], axis=1)
            assert correct.sum() >= np.ceil((1 - alpha) * n)
            np.testing.assert_array_equal(
                correct, quant[:, RULES.index(rule)].max(axis=1) <= controls[alpha, rule]
            )
            np.testing.assert_array_equal(tab["truth"][correct], tab["kept"][correct, j])
            assert not tab["drop"][correct, j].any()
            assert np.all(d >= CUTS)
