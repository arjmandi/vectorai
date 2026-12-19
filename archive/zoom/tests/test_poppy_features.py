from dataclasses import dataclass

import numpy as np

from src.peony import Graph
from src.poppy_features import BLOCKS, features
from src.poppy_field import agreement


@dataclass
class Fixture:
    graph: Graph
    reply: tuple
    source: tuple
    sizes: tuple
    question: str = "Who took the book?"

    def answers(self):
        return tuple(tuple(tuple(c.lower().split()) for c in r) for r in self.reply)


def example(g):
    text = ["John", "did", "not", "steal", "books", "Mary", "returned", "it"]

    def response(d):
        return "" if not d else ("Mary" if d[-1][1] > 6 else "John")

    answer = tuple(tuple(response(d) for d in row) for row in g.levels)
    source = tuple(tuple(tuple(" ".join(text[a:b]) for a, b in d) for d in row) for row in g.levels)
    sizes = tuple(
        np.array([[len(x), len(t)] for x, t in zip(row, r, strict=True)])
        for row, r in zip(source, answer, strict=True)
    )
    return Fixture(g, answer, source, sizes)


def test_reference_free_candidate_rows_are_order_equivariant():
    a, b, c, d, e = ((0, 1),), ((0, 5),), ((5, 7),), ((0, 8),), ()
    g = Graph.make([(a, b, d), (c, c, d), (e, c, c), (b, b, b)])
    keys = (
        "azalea.direct__middle",
        "azalea.joint__forward",
        "magnolia.direct__backward",
        "magnolia.integral__coupled",
    )
    observed = example(g)
    names, x = features(observed, keys, "Mary")
    assert set(n.split("__")[0] for n in names) == set(BLOCKS)
    assert x.shape == (sum(g.widths), len(names))
    agreement_expected = agreement(observed.answers()[0])[0].mean(1)
    assert np.allclose(x[: g.widths[0], names.index("vote__f1_display")], agreement_expected)
    assert not x[2, names.index("local__answer")] and x[2, names.index("local__blank")]
    # Reverse node ordering at every resolution but preserve proposal identity.
    other = Graph(
        tuple(v[::-1] for v in g.levels),
        tuple(e[::-1, ::-1] for e in g.edges),
        np.array(g.widths) - 1 - g.index,
        np.array(g.widths) - 1 - g.paths,
    )
    labels, y = features(example(other), keys, "Mary")
    assert labels == names
    restore = np.concatenate(
        [v[::-1] for v in np.split(np.arange(len(y)), np.cumsum(g.widths)[:-1])]
    )
    np.testing.assert_allclose(x, y[restore], rtol=1.0e-6, atol=1.0e-6)


def test_no_source_does_not_create_false_support():
    g = Graph.make([((), (), ())])
    names, x = features(example(g), ("azalea.direct__middle",), "")
    assert not x[:, names.index("vote__same_policy")].any()
    assert not x[:, names.index("local__grounded")].any()
    assert x[:, names.index("local__blank")].all()
    assert np.isfinite(x).all()
