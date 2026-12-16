from experiments.rapid_cost import models, sources
from src.rapid_service import BM, DIRECT, FULL, LEXICAL, PRIMARY, VARIABLE


def test_system_boundaries():
    row = dict(
        tokenize=2,
        simple=3,
        simple_bytes=7,
        lexical=6,
        lexical_bytes=10,
        original_create=4,
        original_expand=1,
        original_bytes=30,
        original_active=60,
        faces_create=5,
        faces_expand=1,
        faces_bytes=30,
        faces_active=60,
    )
    assert sources(row, BM, 15) == (3, 0, 7, 7)
    assert sources(row, FULL, 15) == (15, 5, 30, 60)
    assert sources(row, DIRECT, 15) == (18, 5, 37, 67)
    assert sources(row, LEXICAL, 15) == (8, 0, 10, 10)
    assert sources(row, PRIMARY, 15) == (13, 1, 40, 70)


def test_weights():
    h = dict(
        tokenizer=3,
        encoder=50,
        teacher_s=8,
        tokenize_s=0.1,
        trees_s=1,
        table=10,
        faces_bytes=2,
        faces_s=1,
    )
    trees = {("lex", "lex"): 1, ("faces", "relative"): 4}
    assert models(h, BM, trees) == (0, 0)
    assert models(h, DIRECT, trees) == (53, 8.1)
    assert models(h, PRIMARY, trees) == (19, 2.1)
    assert models(h, VARIABLE[-1], trees) == (20, 2.1)
