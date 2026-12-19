from itertools import combinations

import numpy as np
import pytest

from src.native import extension
from src.novel_control_data import BGE, batches, edition, segments, tokenizer
from src.novel_control_grade import Targets, champion, contrast, resample
from src.novel_control_place import ListScore, flat_blocks, fused, priorities, unpack


@pytest.mark.parametrize("seed", [17, 53, 1229])
def test_greedy(seed):
    rng = np.random.default_rng(seed)
    n, m, k = 11, 73, 53
    ids = np.stack([rng.choice(m, k, replace=False) for _ in range(n)])
    cost = rng.integers(1, 79, m)
    value = rng.integers(-4, 6, size=ids.shape).astype("d")
    limit = np.tile([48, 112, 224], (n, 1))
    native = extension("novel_control").place
    packed, bill = native(ids, value, cost, limit)
    release = unpack(packed, n, m, 3)
    for i in range(n):
        best = sorted(zip(ids[i], value[i], strict=True), key=lambda p: (-p[1], p[0]))
        found = set()
        for j, s in enumerate(limit[i]):
            for x, _ in best:
                if cost[x] + sum(cost[t] for t in found) <= s:
                    found.add(x)
            seen = {int(a) for a, b in enumerate(release[i]) if 0 < b <= j + 1}
            assert seen == found and bill[i, j] == sum(cost[x] for x in found)
    with pytest.raises(ValueError):
        native(ids, value, cost, limit[:, ::-1])
    ids[3, 1] = ids[3, 0]
    with pytest.raises(ValueError):
        native(ids, value, cost, limit)


def test_multiple_copies_per_source():
    g = dict(aligned=[[0, 2], [2, 4], [1], [], [3]], target=[[0, 1, 2], [0, 3, 4]])
    goal = Targets.load(29, g, 5)
    np.testing.assert_array_equal(goal.eligible, [True, False])
    labels = np.array([1, 1, 3, 2, 1])
    limits = np.tile([1, 3, 5], (2, 1))
    ceiling = goal.ceiling(labels, limits)
    for i, row in enumerate(goal.groups):
        full = [
            (sum(labels[s] for s in sub), sum(bool(set(x) & set(sub)) for x in row))
            for t in range(6)
            for sub in combinations(range(5), t)
        ]
        for j, v in enumerate(limits[i]):
            assert ceiling[i, j] == max(count for price, count in full if price <= v)
    packed = np.array([1, 8 + 3, 16 + 2, 8 * 5 + 1, 8 * 8 + 2, 8 * 9 + 3], dtype="uint32")
    np.testing.assert_array_equal(goal.hits(packed, 3), [[1, 2, 3], [1, 2, 2]])
    other = Targets.load(37, g, 5)
    assert not other.eligible.any()
    with pytest.raises(ValueError):
        goal.hits(packed[::-1], 3)


def test_block_boundary_semantics():
    g = dict(aligned=[[0], [1], [2], [3]], target=[[0, 1, 2, 3], [0, 1, 2, 3]])
    goal = Targets.load(26, g, 4)
    chunks = np.r_[np.arange(0, 2801, 350), 2906]
    spans = np.array([0, 350, 455, 1501, 2906])
    ids = np.array([[0, 1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6, 7]])
    # The second paragraph needs only block 1. The third spans blocks 1 through 4.
    np.testing.assert_array_equal(goal.block_hits(ids, chunks, spans), [[3], [2]])
    flat = np.ones((2, 9))
    flat[1, 8] = 2
    chosen, price, ties = flat_blocks(flat, chunks)
    np.testing.assert_array_equal(chosen, [[0, 1, 2, 3, 4, 5, 6], [0, 1, 2, 3, 4, 5, 8]])
    assert ties == 2
    np.testing.assert_array_equal(price.ravel(), [2450, 2206])


def test_standard_and_fusion():
    ids = np.array([[1, 2, 0], [0, 2, 1]])
    x = np.array([[0.2, 0.7, 0.1], [0.3, 0.3, 0.3]])
    cost = np.array([2, 4, 20])
    menus = dict(priorities(ListScore("mass", "direct", ids, x, True), cost))
    np.testing.assert_allclose(menus["mass_cost"], x / cost[ids])
    np.testing.assert_allclose(menus["mass_a1"][1], -np.log(cost[ids][1]))
    f = fused([x, x])
    np.testing.assert_allclose(f[0], [2 / 62, 2 / 61, 2 / 63])
    np.testing.assert_allclose(f[1], [2 / 61, 2 / 62, 2 / 63])


def test_counts_and_placement():
    end, cut = segments(np.array([0, 3, 4, 10]), 3)
    np.testing.assert_array_equal(end, [0, 3, 4, 7, 10])
    np.testing.assert_array_equal(cut, [0, 1, 2, 4])
    labels = [np.ones(11, dtype="i"), np.ones(5, dtype="i"), np.ones(21, dtype="i")]
    batch = list(batches(labels, 2))
    assert batch[0][1].shape == (2, 16)
    np.testing.assert_array_equal(batch[0][2].sum(axis=1), [5, 11])


def test_reselection():
    x = np.array([[0.5, 0.9, 0.3], [0.5, 0.2, 0.9]])
    w = resample(2)
    assert w.shape == (10001, 2)
    v = w @ x
    labels = ["one", "two", "three"]
    z = contrast(champion(v, np.array([0]), labels), champion(v, np.array([1, 2]), labels), 4)
    assert z["first"] == "one" and z["second"] == "three"
    assert z["gain_pp"] == pytest.approx(-10)
    assert z["lo_pp"] == pytest.approx(-40)
    assert z["positive"] == 0


@pytest.mark.skipif(not (BGE / "tokenizer.json").exists(), reason="Separate tokenizer download")
def test_real_tokens_rejoin():
    doc = edition(34, tokenizer(), ["The town, after rain.", "A small workshop."], ["Who?"])
    assert len(doc.queries) == 2
    for name in ("blocks", "paragraphs"):
        np.testing.assert_array_equal(
            np.concatenate([row[1:-1] for row in doc.rows(name)]), doc.tokens
        )
    assert doc.queries[0].size > doc.queries[1].size


def test_extension_holds_every_32_above_remaining():
    from src.novel_control_tail import CROSS, FIGURES, WINNER, display, priorities_tail

    rng = np.random.default_rng(108)
    ids = np.stack([rng.permutation(65), rng.permutation(65)]).astype("i")
    words = rng.integers(1, 151, size=65, dtype="i")
    tree = rng.uniform(size=ids.shape)
    data = dict(ids=ids, tree=tree)
    for k in FIGURES:
        data[k] = rng.normal(size=ids.shape)
    for k in CROSS:
        data["review_" + k] = rng.normal(size=(2, 32))
    menus = {k: v for k, _, v in priorities_tail(data, words)}
    assert len(menus) == 238
    for name, value in menus.items():
        if name.startswith("extend_"):
            assert (value[:, :32].min(axis=1) > value[:, 32:].max(axis=1)).all()
    result = display(data, words)
    assert WINNER in result["long"].labels
    mask = unpack(result["independent"].choices[0], 2, 65, 1)
    for i in range(2):
        remained = 1024
        expected = []
        for j in np.argsort(-menus[WINNER][i], kind="stable"):
            p = ids[i, j]
            if words[p] <= remained:
                expected.append(p)
                remained -= words[p]
        assert list(np.flatnonzero(mask[i])) == sorted(expected)


def test_tied_addresses_cannot_duplicate_credit():
    t = Targets.load(39, dict(aligned=[[1, 3], [2]], target=[[0, 1]]), 4)
    packed = np.array([9, 27], dtype=np.uint32)
    np.testing.assert_array_equal(t.hits(packed, 3), [[1, 1, 1]])
    with pytest.raises(ValueError):
        t.hits(np.array([9, 10], dtype=np.uint32), 3)
