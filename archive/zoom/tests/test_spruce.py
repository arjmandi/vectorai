import numpy as np
import pytest
from scipy.stats import rankdata

from src.guten import Shelf
from src.guten_clauses import all_cells, describe, inputs
from src.guten_service import Index
from src.guten_session import blank
from src.native import extension
from src.pool_rank import lexical as prior
from src.spruce import ZERO, compile_forest, effective, floor32
from src.spruce_clauses import describe as fast
from src.spruce_rank import initial, lexical, ranks


@pytest.mark.parametrize("dtype", ["f", "d"])
@pytest.mark.parametrize("n", [1, 62, 256, 2663, 6729])
def test_radix_order(dtype, n):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(6, n)).astype(dtype)
    x[0] = 1
    x[1] = 0.0
    x[1, ::2] = -0.0
    x[2] = np.round(x[2])
    x[3] = np.finfo(dtype).tiny * x[3]
    x[4, 0] = np.finfo(dtype).max
    x[5, -1] = np.finfo(dtype).min
    a, b = ranks(x)
    assert np.array_equal(a, rankdata(-x, axis=1, method="average"))
    assert np.array_equal(b, np.argsort(-x, axis=1, kind="stable"))
    assert a.dtype == x.dtype
    x[0, 0] = np.nan
    with pytest.raises(ValueError):
        ranks(x)


def tree(t, k):
    return dict(
        split_feature=k,
        threshold=float(t),
        missing_type="None",
        decision_type="<=",
        left_child=dict(leaf_value=0.0),
        right_child=dict(leaf_value=1.0),
    )


def forest(t):
    return dict(
        num_tree_per_iteration=1,
        average_output=False,
        max_feature_idx=2,
        tree_info=[
            dict(
                tree_index=0,
                num_cat=0,
                num_leaves=3,
                tree_structure=tree(t, 1) | {"left_child": tree(-t, 2)},
            ),
            dict(tree_index=1, num_cat=0, num_leaves=1, tree_structure=dict(leaf_value=-2.0)),
        ],
    )


@pytest.mark.parametrize(
    "t", [0.0, -0.0, 0.3333333333, -12.00000000001, 1e-36, -1e-37, 1e-35, -1e-35, 1e30]
)
def test_boundary_equivalence(t):
    f = compile_forest(forest(t))
    x = f.edges()
    a = np.where(np.abs(x) <= ZERO, 0.0, x).astype("d")
    y = np.where(a[:, 1] <= t, np.where(a[:, 2] <= -t, 0.0, 1.0), 1.0) - 2.0
    for i in [1, 63, 64, 65, 191, 273]:
        q = np.arange(i) % len(x)
        assert np.array_equal(f.native().predict(x[q]), y[q])
        assert np.array_equal(x[q, 1] <= effective(floor32(t)), a[q, 1] <= t)


def test_invalid_tree():
    z = forest(0)
    z["tree_info"][0]["tree_structure"]["decision_type"] = "=="
    with pytest.raises(ValueError):
        compile_forest(z)
    with pytest.raises(ValueError):
        extension("spruce").Forest(
            1,
            np.array([0], "i4"),
            np.array([0], "f"),
            np.array([[0, 0, -1]], "i4"),
            np.array([0, 1], "i4"),
            np.array([2.0, 3.0]),
        )
    f = compile_forest(forest(0)).native()
    with pytest.raises(ValueError):
        f.predict(np.array([[np.inf, 0, 1]], "f"))


@pytest.mark.parametrize("seed", [17, 31, 42])
def test_requests(seed):
    rng = np.random.default_rng(seed)
    vocabulary = np.array(
        [
            "test?!",
            "the",
            "running",
            "run",
            "Je",
            "–",
            "tea",
            "Tea",
            "a-a",
            "a",
            "a-a-b",
            "blue,",
            "older",
        ]
    )
    s = Shelf.build(
        [" ".join(rng.choice(vocabulary, size=int(rng.integers(1, 418)))) for i in range(75)]
    )
    lib = inputs(s)
    questions = [
        "blue? Tea TEA",
        "a a a",
        "What does running mean?",
        "...",
        "E",
        "a-a-b",
        "RUN!",
        "the older blue tea",
        "unseen",
        "blue? Tea TEA",
    ]
    index = Index(
        s,
        lib,
        dict(
            passage=rng.normal(size=(len(s.ptr) - 1, 384)).astype("f2"),
            child=rng.normal(size=(len(s.lo), 384)).astype("f2"),
        ),
    )
    q = rng.normal(size=(len(questions), 384)).astype("f2")
    old = prior(s, lib[1], questions)
    new = lexical(s, lib[1], questions)
    for k, v in new.terms.items():
        assert np.array_equal(old[k], v)
    for text, part in zip(questions, new.queries, strict=True):
        assert all(np.array_equal(a, b) for a, b in zip(lib[1].inputs(text), part, strict=True))
    a = index.initial(questions, q)
    b = initial(s, new.terms, index.vectors, q)
    assert set(a) == set(b)
    for k, x in a.items():
        assert np.array_equal(x, b[k]) and x.dtype == b[k].dtype, k
    i, j = all_cells((len(q), 4))
    j = rng.integers(0, 32, len(i))
    h = a | blank(a)
    for kind in ("reply", "syntax"):
        x = describe(*lib, questions, h, i, j, kind)
        y = fast(lib[0], new, questions, h, i, j, kind)
        assert np.array_equal(x.x, y.x)
        assert np.array_equal(x.spans, y.spans)
        assert x.names == y.names
