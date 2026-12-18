from itertools import product

import numpy as np
import pytest

from src.guten_audit import CUTS, evaluate, locate, paired


def test_only_single_passage_lowercase_containment_counts():
    text = ["Red red room.\n\nOne", "Green tree.", "A \ufb01ne line.", "Room."]
    q = [
        dict(zip(("Chunk ID", "Chunk Must Contain"), r, strict=True))
        for r in [(3, "rOOm."), (0, "room. One"), (2, "fine"), (0, "One Green"), (2, "Blue")]
    ]
    match, totals = locate(text, q)
    assert match[0].tolist() == [True, False, False, True]
    assert not match[1:].any()
    assert totals == dict(
        literal=1,
        space_only=1,
        compatibility=1,
        still_absent=2,
        annotated=1,
        duplicate=1,
        adjacent_space=1,
    )


def test_refuse_empty_or_out_of_range_mark():
    for ref, target in [(0, " "), (1, "x"), (-1, "xy")]:
        with pytest.raises(ValueError):
            locate(["xyz"], [{"Chunk ID": ref, "Chunk Must Contain": target}])


def test_candidate_sets_preserve_first_hit_and_retrieved_words():
    rng = np.random.default_rng(8156)
    ids = np.array([[rng.choice(26, size=20, replace=False) for _ in range(5)] for _ in range(11)])
    truth = rng.random((11, 26)) < 0.1
    truth[0] = False
    src = rng.integers(26, size=11)
    lens = rng.integers(1, 200, size=26)
    need = rng.integers(3, 10, size=11)
    rank, source, first, metrics = evaluate(ids, truth, src, lens, need)
    for i, j in product(range(11), range(5)):
        assert rank[i, j] == next((r + 1 for r, k in enumerate(ids[i, j]) if truth[i, k]), 0)
        assert source[i, j] == next((r + 1 for r, k in enumerate(ids[i, j]) if src[i] == k), 0)
        assert first[i, j] == lens[ids[i, j, 0]]
    for k, row in zip(CUTS, metrics, strict=True):
        for j in range(5):
            n = sum(any(truth[i, z] for z in ids[i, j, :k]) for i in range(11))
            assert row["hits"][j] == n
            assert row["words"][j] == sum(sum(lens[z] for z in ids[i, j, :k]) for i in range(11))
    ids[1, 0, 0] = ids[1, 0, 1]
    with pytest.raises(ValueError, match="Repeated"):
        evaluate(ids, truth, src, lens, need)


def test_reselection_across_books_excludes_missing_hits():
    rank = np.array([[[1, 1, 0]], [[0, 0, 1]]])
    result = paired(["trial", "a", "b"], rank, [("trial", "pool", ["a", "b"])])
    assert len(result) == len(CUTS)
    for row in result:
        assert row["mine"] == row["other"] == 1
        assert row["hi"] == 0 and row["lo"] == -100
