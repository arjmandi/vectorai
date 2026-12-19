from types import SimpleNamespace as Node

import pytest

torch = pytest.importorskip("torch")

from src.diagonal_quotes import LEVELS, Menu, direct, offsets, serialize  # noqa: E402
from src.diagonal_thin import decode, square  # noqa: E402


@pytest.mark.parametrize("seed", range(31))
def test_menu(seed):
    pytest.importorskip("safetensors")
    from experiments.diagonal_reader import decode as original

    torch.manual_seed(seed)
    n = seed + 1
    w = min(9, n)
    text = "を " * n
    req = Node(n=n, offsets=[(2 * k, 2 * k + 1) for k in range(n)])
    x = torch.randn(n, w)
    i = torch.arange(n)[:, None] + torch.arange(w)
    x[i >= n] = -torch.inf
    q = torch.tensor(0.123456, dtype=x.dtype)
    if seed % 2:
        x[0, 0] = q + 0.125
    for thin in (True, False):
        fn = Node(thin=thin, decode=decode if thin else original)
        z = (None, None, x if thin else square(x), q)
        plan = Menu.from_scores(text, req, fn, z)
        last = set()
        for delta in LEVELS:
            edges = plan.get(delta)
            assert last <= set(edges)
            assert serialize(text, edges) == direct(text, req, fn, z, delta)
            last = set(edges)
        with pytest.raises(ValueError):
            plan.get(-1.1)


def test_offsets():
    text = "   🐏  αβ δ"
    assert offsets(text, [(0, 0), (0, 1), (2, 2)], [(0, 3), (3, 5), (5, 8)]) == (
        (3, 3),
        (3, 4),
        (6, 8),
    )
    with pytest.raises(ValueError):
        offsets(text, [(1, 0)], [(0, 3), (3, 5)])
    with pytest.raises(ValueError):
        offsets(text, [(0, 0)], [(0, 20)])


def test_selection():
    pytest.importorskip("safetensors")
    from experiments.diagonal_modes import CANDIDATES, CONFIGS, choose

    rows = []
    for key in CONFIGS:
        for i in [3, 5]:
            for rep in range(3):
                for name in CANDIDATES:
                    times = {
                        "thin_window": [1.0, 1.0, 90.0],
                        "thin_factor": [0.2, 0.1, 0.5],
                        "factor": [0.1, 0.09, 0.12],
                    }
                    t = times.get(name, [2.0] * 3)
                    changed = int(name == "factor" and key == "paper" and rep == 0)
                    rows.append(
                        dict(config=key, case=i, rep=rep, method=name, head=t[rep], changed=changed)
                    )
    best, detail = choose(rows, size=2)
    assert best["paper"] == {"direct": "thin_window", "factor": "thin_factor"}
    assert best["card"] == {"direct": "thin_window", "factor": "factor"}
    assert sum(r["chosen"] for r in detail) == 4
    with pytest.raises(ValueError):
        choose(rows[1:], size=2)


def test_transaction(tmp_path):
    pytest.importorskip("safetensors")
    from experiments.diagonal_validate import check, store

    trial = tmp_path / "pilot"
    stamp = dict(order="1", files=["a"])
    assert not check(trial, stamp)
    store(trial, stamp, [dict(a=3)], {"demo": [((0, 2),)]})
    assert check(trial, stamp)
    with pytest.raises(OSError):
        check(trial, dict(order="different"))
    (trial / "rows.csv").write_text("truncated")
    with pytest.raises(OSError):
        check(trial, stamp)


def test_clock_groups():
    import numpy as np

    from experiments.diagonal_times import blocks

    a, b = [2, 4, 7], [1, 2, 1]
    result = blocks(a, b, ["a", "a", "b"], 1.5, 1.0, samples=113)
    assert result[0] == 14.5 / 5 and result[3] == 2
    gen = np.random.default_rng(1937)
    simulated = []
    for _ in range(113):
        drawn = gen.choice(2, 2)
        top = sum([6, 7][k] for k in drawn)
        bottom = sum([3, 1][k] for k in drawn)
        simulated.append((top + 1.5) / (bottom + 1))
    np.testing.assert_allclose(result[1:3], np.quantile(simulated, [0.0125, 0.9875]))
    with pytest.raises(ValueError):
        blocks([1], [], ["a"])


def test_service_orders():
    pytest.importorskip("safetensors")
    from experiments.diagonal_clock import REPS, ROLES, N, label, order, pick_cases
    from src.enumeration import Request

    requests = [Request((str(j),), ("Sample", "book")) for j in range(2 * N + 1)]
    first = pick_cases(requests, 0)
    assert len(set(first)) == N
    for rep in range(REPS):
        ids = pick_cases(requests, rep)
        assert sorted(ids) == sorted(first)
        assert ids[0] == first[N // REPS * rep]
        assert [order(r)[rep] for r in range(REPS)] == list(order(rep))
        for role in ROLES:
            assert f"_{role}_{rep}" in label("valid", "paper", role, rep)
    with pytest.raises(ValueError):
        pick_cases(requests[:12], 0)
    with pytest.raises(ValueError):
        label("valid", "public", "dense", 1)
