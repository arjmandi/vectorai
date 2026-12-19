from src.tamarind_residual import HEADS, NAMES, SCORES, key
from src.tamarind_routes import blocks


def test_precommitted_rank_order():
    assert tuple(h for _, group in blocks() for h in group) == HEADS
    assert tuple(key(*h) + "_" + s for _, group in blocks() for h in group for s in SCORES) == NAMES
    assert [(k, len(z)) for k, z in blocks()] == [
        ("idf", 1),
        ("both", 1),
        ("idf", 18),
        ("both", 18),
    ]
