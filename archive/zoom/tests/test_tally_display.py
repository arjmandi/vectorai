import numpy as np
import pytest

from src.enumeration import Request
from src.enumeration_addresses import Surface
from src.tally_choice import Decision
from src.tally_display import checked
from src.tally_grade import count_metrics, expansion, forecasts, levels, log_probs


@pytest.mark.parametrize("seed", range(48))
def test_calibrated_replay(seed):
    rng = np.random.default_rng(seed)
    n = 1 + seed % 25
    x = Request(
        ("q",), tuple(rng.choice(["a", "the", "name", "of", "an", "?", "he", "the", "her"], n))
    )
    field = rng.normal(size=(3, n, 2)) * [0.0, 0.1, 1.0, 3.0, 15.0][seed % 5]
    head = rng.normal(size=(3, 4))
    z = seed % 3
    d = Decision(
        4 * (z + 1),
        1,
        trust=(0.25, 0.5, 0.75, 1.0)[seed % 4],
        head=(1.0, 0.75, 1.5)[z],
        temperature=(1.0, 1.5, 0.75)[z],
        fee=(-1.0, 0.0, 1.0)[z],
        price=0.25,
        null=(1.0, 0.5, 4.0)[z],
    )
    out, (table, w) = checked(d, x, (field, head))
    assert d.decide(x, (field, head)) == out
    logp = forecasts(d, table.logz[None], head[z : z + 1])
    assert np.allclose(np.exp(logp["mixture"][0]), w, atol=1.0e-12)
    assert np.allclose(np.exp(logp["ablate"][0]), table.mixture(null=d.null), atol=1.0e-12)
    a = Decision(4, 1, path=True)
    assert checked(a, x, (field, head))[1] is None


def test_metrics():
    p = log_probs(np.zeros((4, 4)))
    res = count_metrics(p, np.arange(4))
    assert res["nll"] == pytest.approx(np.log(4.0))
    assert res["brier"] == 0.75 and res["correct"] == 1 and res["accuracy"] == 0.25
    with pytest.raises(ValueError):
        count_metrics(p, np.arange(1, 5))
    with pytest.raises(ValueError):
        count_metrics(p * 2, np.arange(4))
    with pytest.raises(ValueError):
        log_probs(np.full((4, 4), np.inf))
    with pytest.raises(ArithmeticError):
        count_metrics(np.array([[-np.inf, 0, -np.inf, -np.inf]]), np.array([2]))


def test_growth():
    x = Surface.from_request(Request(("hello",), ("hi", "everyone", "hi")))
    g = [{"hi", "everyone"}]
    a = [x.convert([(0, 1)])]
    b = [x.convert([(1, 2), (2, 3)])]
    c = expansion([x], g, a, b)
    assert c["moved"] == c["new"] == c["new_hits"] == c["fixed"] == 1
    assert c["new_wrong"] == c["dropped"] == 0
    assert levels("a", dict(a_strict=a, a_center=a, a_wide=b))["wide"] == b
    with pytest.raises(ValueError):
        levels("a", dict(a_strict=a, a_center=[], a_wide=b))
