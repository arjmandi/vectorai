import numpy as np
import pytest

from src.alignment_basis import Dictionary, Reader
from src.alignment_graph import Graph


@pytest.mark.parametrize("seed", range(200))
def test_deferred_projection(seed):
    rng = np.random.default_rng(seed)
    n = 10
    k = int(rng.choice([4, 8, 16, 32]))
    b, r = 3, 5
    # The common-shift argument works even for nonmonotone unit responses.
    basis = rng.normal(size=(3, r, k + 1, k + 1))
    basis = np.triu(basis, 1)
    table = Dictionary.from_basis(basis)
    sets = []
    for j in (1, 5, 8):
        s = [
            tuple(np.sort(rng.choice(n, size=rng.integers(0, j + 1), replace=False)))
            for _ in range(14)
        ]
        sets.append(s)
    sets[0][0] = ()
    sets[1][0] = ()
    g = Graph.build(sets, n)
    mix = rng.random((3, b, n, r))
    fields = (mix @ basis.reshape(3, 1, r, -1)).reshape(3, b, n, k + 1, k + 1)
    weights = rng.normal(size=(b, 3, k.bit_length()))
    weights[rng.random(size=weights.shape) < 0.5] = 0
    base = [rng.normal(size=m) * rng.choice([0, 0.001, 100, 1.0e6]) for m in g.paths.size]
    factor = [rng.random(size=m) for m in g.paths.size]
    trial = Reader.prepare(table, g, mix, weights, base, factor)
    exact = [x.copy() for x in base]
    for i in range(b):
        for j in range(k.bit_length()):
            for u, raw in enumerate(g.match(fields[:, i], 2**j)):
                exact[u] += weights[i, u, j] * (factor[u] * raw)
    want = g.paths.best(exact)
    for j in range(k.bit_length()):
        for scalar in (False, True):
            d = trial.run(2**j, scalar, seed % 2 == 1)
            np.testing.assert_allclose(
                g.paths.value(exact, d["path"]), g.paths.value(exact, want), rtol=0, atol=1.0e-9
            )
            assert want == d["path"]


def test_constant_inputs_and_invalid_calls():
    basis = np.zeros((3, 2, 9, 9))
    table = Dictionary.from_basis(basis)
    assert table.bytes > basis.nbytes
    g = Graph.build([[()], [(0, 1), (1, 2)], [(0, 1, 2), (0, 1, 2, 3)]], 4)
    z = [np.zeros(m) for m in g.paths.size]
    mix = np.ones((3, 1, 4, 2))
    t = Reader.prepare(table, g, mix, np.ones((1, 3, 4)), z, [np.ones_like(v) for v in z])
    assert t.run()["path"] == t.run(4)["path"] == (0, 0, 0)
    with pytest.raises(ValueError):
        t.run(3)
    mix[0, 0, 0, 0] = -1
    with pytest.raises(ValueError):
        t.run(2, True)
    with pytest.raises(ValueError):
        Dictionary.from_basis(basis[:, :, :8, :8])
    with pytest.raises(ValueError):
        Dictionary.from_basis(basis, [3])
    with pytest.raises(ValueError):
        Dictionary.from_basis(basis[:2])
