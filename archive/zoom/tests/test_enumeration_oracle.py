import numpy as np
import pytest


@pytest.mark.parametrize("seed", range(31))
def test_privileged(seed):
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from experiments.enumeration_grade import privileged
    from src.enumeration import Request
    from src.enumeration_addresses import Surface
    from src.enumeration_price import Parameters
    from src.membership import endpoints, solve, vocabulary

    rng = np.random.default_rng(seed)
    x = Request(("Where",), ("Mary", "is", "a", "cat", "the", "Mary!"))
    p = Parameters("any", 0.75, -1.0, 0.25)
    logits = rng.normal(size=(len(x.words), 2)) * (seed % 4 + 0.5)
    if seed % 3 == 0:
        logits -= 15
    s = endpoints(logits, p.temperature, p.fee)
    atoms = vocabulary(x.words)
    full = solve(s, atoms, 0.0, p.null)
    order = full.plan(p.method, p.null).order
    k = seed % 7
    article = Surface.from_request(x)
    given = article.convert(((0, 1),)) if seed % 2 == 0 else ()
    reply, binary, steps = privileged(logits, x, p, k, given)
    assert reply == tuple(sorted(article.convert(full.spans[order[:k]])))
    assert binary == ((given or article.convert(full.spans[order[:1]])) if k else ())
    assert 0 <= steps <= 5


def test_main_comparisons():
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from experiments.enumeration_grade import contrasts
    from experiments.enumeration_replies import grid

    assert len(grid()) == 18
    paired = contrasts({"bio": "bio_test", "chain": "tag_test"}, "tag_test")
    assert len(paired) == 10 and len(set(paired)) == 10
    assert paired[0] == ("path", "ends_path", "expanded")
    assert paired[-1] == ("public_multi", "paper", "multi")
    assert sum(k == "tag_test" for _, k, _ in paired) == 2
