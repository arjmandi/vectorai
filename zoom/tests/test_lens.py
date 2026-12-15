import numpy as np
import pytest

pytest.importorskip("mlx.core")
from src import lens
from src.aperture import Source
from src.flow import penalty, replay


def bank(lengths):
    ptr = np.r_[0, np.cumsum(lengths)]
    tokens = np.arange(ptr[-1])
    spans = np.column_stack([tokens, tokens + 1])
    for a, b in zip(ptr, ptr[1:], strict=False):
        spans[a:b] -= a
    return Source(ptr, tokens, spans, None, np.zeros((len(lengths), 384)))


@pytest.mark.parametrize("seed", range(19))
def test_exact_direct_reuse(monkeypatch, seed):
    rng = np.random.default_rng(seed)
    n = 21
    m = lens.Reader.__new__(lens.Reader)
    m.docs = bank([20] * 8)
    m.pages = ["abcdefghijklmnopqrst"] * 8
    m.model = None
    m.head = None
    params = dict(kind="two", scale=1.5, center=13.0, null=0.5, limit=15.0)
    m.direct = {"model": params}
    q = bank([1] * n)
    prior = np.sort(rng.normal(size=(n, 8)), axis=1)[:, ::-1]
    obs = rng.normal(size=(n, 8, 8))
    obs[:, :, 2] = 13 + obs[:, :, 2] * 5
    m.retrieve = lambda text, use: (q, np.broadcast_to(np.arange(8), prior.shape), prior)

    def forward(net, work, batch):
        out = []
        for x, _, info in work:
            j = info[0][2]
            row = obs[x[1], j]
            out.append([j, j, j + 1, row[2], row[3], 1.0])
        return np.asarray(out)

    monkeypatch.setattr(lens, "answer", forward)
    w, depth = replay(prior, np.maximum(-15.0, penalty(obs, 1.5, 13.0, 0.5)))
    for schedule in [[1, 2, 3, 4, 5, 6, 7, 8], [1, 2, 4, 8], [8]]:
        response = m.read(["Q"] * n, dict(defer="model", schedule=schedule))
        assert np.array_equal([a.passage for a in response], w)
        assert np.array_equal(
            [a.visits for a in response], np.array(schedule)[np.searchsorted(schedule, depth)]
        )
        assert all(r.answer == m.pages[r.passage][r.passage] for r in response)
    for k in [1, 2, 8]:
        response = m.read(["Q"] * n, dict(defer=f"fixed{k}"))
        full = prior + 1.5 * (obs[:, :, 2] - 0.5 * obs[:, :, 3])
        assert np.array_equal([a.passage for a in response], full[:, :k].argmax(1))


def test_address_guard():
    with pytest.raises(ValueError):
        bank([4]).coordinates(0, -1, 3)
    with pytest.raises(ValueError):
        bank([4]).coordinates(0, 1, 6)


@pytest.mark.parametrize("seed", range(19))
def test_exact_competition_and_fixed(monkeypatch, seed):
    from dataclasses import asdict

    from src.competition import Competition
    from src.competition import replay as simulate

    rng = np.random.default_rng(seed)
    n = 48
    m = lens.Reader.__new__(lens.Reader)
    m.docs = bank([20] * 8)
    m.docs.code = True
    m.pages = ["abcdefghijklmnopqrst"] * 8
    m.model = None
    m.head = True
    c = Competition(2.0, 0.5, 0.4, 1.5, 13.0, 0.5, 16.0, 8.0)
    q = bank([1] * n)
    prior = np.sort(rng.normal(size=(n, 8)), axis=1)[:, ::-1]
    obs = rng.normal(size=(n, 8, 2))
    obs[:, :, 0] = 13 + obs[:, :, 0] * 7
    raw = rng.normal(size=(n, 8, 6))
    raw[:, :, 3] = -np.abs(raw[:, :, 3])
    raw[:, :, 0] = np.arange(8) + 8
    raw[:, :, 1] = np.arange(8) + 9
    m.retrieve = lambda text, use: (q, np.broadcast_to(np.arange(8), prior.shape), prior)

    def forward(net, work, batch):
        out = []
        for x, _, info in work:
            j = info[0][2]
            row = obs[x[1], j]
            out.append([j, j, j + 1, row[0], row[1], 1.0])
        return np.asarray(out)

    monkeypatch.setattr(lens, "answer", forward)
    monkeypatch.setattr(lens.aperture, "predict", lambda head, q, d, ids, full=False: (raw, None))
    b, k = c.proposals(prior, raw[:, :, 2], raw[:, :, 3])
    loss = c.loss(obs[:, :, 0], obs[:, :, 1])
    w, cheap, depth = simulate(b, k, loss)
    for schedule in [[1, 2, 3, 4, 5, 6, 7, 8], [1, 2, 4, 8], [8]]:
        response = m.read(["Q"] * n, dict(competition=asdict(c), schedule=schedule))
        assert np.array_equal([a.passage for a in response], w)
        spent = np.where(depth == 0, 0, np.array(schedule)[np.searchsorted(schedule, depth)])
        assert np.array_equal([a.visits for a in response], spent)
        assert np.array_equal([a.level == "pointer" for a in response], cheap)
        assert np.array_equal([a.left for a in response], w + 8 * cheap)
    for num in [1, 2, 4, 8]:
        result = m.read(["Q"] * n, dict(competition=asdict(c), fixed_verify=num))
        order = np.argsort(-b, axis=1, kind="stable")
        exp = np.column_stack([k, np.take_along_axis(b + loss, order[:, :num], axis=1)]).argmax(1)
        expected = np.where(exp < 8, exp, order[np.arange(n), exp - 8])
        assert np.all([a.visits == num for a in result])
        assert np.array_equal([a.passage for a in result], expected)
        assert np.array_equal([a.level == "pointer" for a in result], exp < 8)
