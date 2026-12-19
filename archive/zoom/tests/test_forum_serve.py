from types import SimpleNamespace

import numpy as np
import pytest

from src.access_rank import Policy, rank_data
from src.brush import Drawing
from src.forum_serve import ALL, FIXED, PEER, Checks, Rules, decide
from src.forum_zoom import menu
from src.peer_spend import Rule


class MockTitle:
    def predict(self, s):
        d = s.title.shape[1]
        return np.broadcast_to(
            np.array([a.count + a.scale for a in menu(d)]), (len(s.title), len(menu(d)))
        )


class MockRates:
    def draw(self, p):
        return Drawing(p[:, :-1, None] * 0.1)


def sample(seed):
    g = np.random.default_rng(seed)
    n = 1 + int(g.integers(50))
    ids = np.stack([g.permutation(110)[:32] for _ in range(n)])
    rank = g.integers(1, 514, size=(n, 32, 4))
    body = g.integers(2, 385, (n, 32))
    title = g.integers(2, 51, (n, 32))
    replies = {k: g.normal(6, 2, (n, 32)) for k in ("body", "title")}
    size = rank_data(rank, body).shape[-1]
    model = SimpleNamespace(
        beta=g.normal(0, 0.01, size=size),
        off=g.dirichlet(np.ones(16), 5),
        on=g.dirichlet(np.ones(16), 5),
    )
    peer = {
        k: Rule(start=2 if k == "one" else 4, step=2 if k == "one" else 4, update=k == "adaptive")
        for k in PEER
    }
    choices = {
        "gradient": Policy("gauss2", "pooled", 0.5, 1, "center16"),
        "area": Policy("area", "pooled", 0.5, 1, "center16"),
        "direct": Policy("prior", "conditional", 1.0, 4, "paid"),
        "primary_prior": Policy("prior", "pooled", 0.5, 1, "center16"),
    }
    config = Rules(
        peer,
        {4: MockTitle(), 8: MockTitle()},
        model,
        choices,
        dict(field=MockRates(), integral=MockRates()),
    )
    return config, ids, rank, body, title, replies


@pytest.mark.parametrize("key", ALL)
@pytest.mark.parametrize("seed", range(3))
def test_no_free_reply(key, seed):
    config, ids, rank, body, title, answers = sample(seed)
    log = Checks(body, title, lambda v, m: answers[v][m])
    a = decide(ids, rank, log, key, config)
    np.testing.assert_array_equal(np.sort(a, axis=1), np.broadcast_to(np.arange(32), a.shape))
    touched = {k: np.isfinite(x) for k, x in log.scores.items()}
    for k in answers:
        answers[k][~touched[k]] = np.nan
    second = Checks(body, title, lambda v, m: answers[v][m])
    b = decide(ids, rank, second, key, config)
    assert np.array_equal(a, b) and log.bill == second.bill
    assert sum((log.fee[k] * z).sum() for k, z in touched.items()) == log.bill
    if key in PEER:
        assert log.shown == 8 * len(ids)
    elif key in FIXED:
        assert log.shown == int(key.split("_")[1]) * len(ids)
    elif key == "first_10":
        assert log.shown == 10 * len(ids)
    else:
        assert log.bill <= int(0.5 * body[:, :16].sum())


def test_double_payment():
    config, ids, rank, body, title, answers = sample(777)
    log = Checks(body, None, lambda v, m: answers[v][m])
    yes = np.ones(ids.shape, bool)
    with pytest.raises(ValueError):
        log.pay("title", yes)
    with pytest.raises(ValueError):
        log.pay("body", yes, body.sum() - 1)
    log.pay("body", yes)
    with pytest.raises(ValueError):
        log.pay("body", yes)
    with pytest.raises(ValueError):
        decide(ids, rank, log, "fake", config)
