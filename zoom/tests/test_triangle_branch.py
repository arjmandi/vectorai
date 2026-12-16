import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")


@pytest.fixture(autouse=True)
def cpu():
    prior = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prior)


def test_branch_matches_new_full_input_and_keeps_source():
    from mlx_lm.models.cache import make_prompt_cache

    from experiments.folio_validate import synthetic
    from src.folio_reader import tokens
    from src.triangle import trace
    from src.triangle_branch import branch, confirm, rule, trim

    net = synthetic(128)
    old = type(net).__call__
    cache = make_prompt_cache(net)
    ids = np.random.default_rng(122).integers(0, 255, 190).tolist()
    mx.eval(net(tokens(ids[:171]), cache=cache))
    trim(cache, 97)
    held = [np.asarray(b.state[0]).copy() for b in cache]
    a, b = branch(net, cache), branch(net, cache)
    ev = list(trace([(171, 0), (160, 97)]))[1]
    with rule(net, False) as observations:
        out = net(tokens(ids[97:160]), cache=a)
        mx.eval(out)
    confirm(observations, ev)
    assert observations == [(97, 63, 14)]
    assert type(net).__call__ is old
    alt = ids[97:160][::-1]
    with rule(net, True) as observations:
        got = net(tokens(alt), cache=b)
        mx.eval(got)
    confirm(observations, ev)
    truth = net(tokens(ids[:97] + alt))
    np.testing.assert_allclose(np.asarray(got), np.asarray(truth[:, 97:]), atol=1.0e-4)
    for v, z, q in zip(cache, held, a, strict=True):
        np.testing.assert_array_equal(np.asarray(v.state[0]), z)
        assert v.offset == 97 and q.offset == 160
    with pytest.raises(ValueError):
        trim(cache, 100)
    with pytest.raises(ArithmeticError):
        confirm([(97, 63, 0)], ev)


def test_invalid_history_and_mask():
    from mlx_lm.models.cache import make_prompt_cache

    from experiments.folio_validate import synthetic
    from src.folio_reader import tokens
    from src.triangle_branch import branch, rule, trim

    net = synthetic(64)
    cache = make_prompt_cache(net)
    with pytest.raises(ValueError):
        branch(net, cache)
    with pytest.raises(ValueError):
        trim([], 1)
    old = type(net).__call__
    with pytest.raises(ValueError), rule(net, True):
        net(tokens([1, 2]))
    assert type(net).__call__ is old
