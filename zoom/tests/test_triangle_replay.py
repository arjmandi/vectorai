from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")


@pytest.fixture(autouse=True)
def cpu():
    prior = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prior)


def story():
    from experiments.triangle_cases import Chain

    p = list(range(128))
    second = p[:97] + list(range(32, 95))
    third = second[:119] + [1, 2, 3]
    c = Chain(
        "book",
        "story",
        2,
        3,
        "brief",
        ("a", "b", "c"),
        (3, 3, 3),
        (dict(text="old", generated=1),) * 3,
        ((128, 0), (160, 97), (122, 119)),
    )
    return c, [p, second, third]


def test_fork_and_shape_checks(monkeypatch):
    from experiments import triangle_replay as runner
    from experiments.folio_validate import synthetic
    from src.folio_reader import tokens

    calls = []

    def stream(net, tok, prompt, prompt_cache, **kw):
        calls.append((len(prompt), prompt_cache[0].offset))
        q = net(tokens(prompt), cache=prompt_cache)
        mx.eval(q)
        yield SimpleNamespace(text="old", generation_tokens=1)

    monkeypatch.setattr(runner, "stream_generate", stream)
    c, ps = story()
    runner.verify_prompts(c, ps)
    steps = runner.paired(synthetic(128), None, c, ps)
    data = dict(
        name=c.name,
        data=runner.fingerprint(asdict(c)),
        steps=steps,
        checksum=runner.fingerprint(steps),
    )
    assert calls == [(128, 0), (63, 97), (63, 97), (3, 119), (3, 119)]
    result = runner.compare(c, data)
    assert [r["affected"] for r in result] == [False, True, True]
    assert not sum(v["changed"] for v in result)
    steps[1]["legacy"]["text"] = "replaced"
    with pytest.raises(ArithmeticError):
        runner.compare(c, data)


def test_checks_inputs():
    from experiments.triangle_replay import verify_prompts

    c, p = story()
    with pytest.raises(ArithmeticError):
        verify_prompts(c, [p[0], p[1], p[2][1:]])
    q = [p[0], p[1], p[1][:118] + [2, 3, 4, 5]]
    with pytest.raises(ArithmeticError):
        verify_prompts(c, q)
    with pytest.raises(ValueError):
        replace(c, limits=(1,))
    p2 = [p[0], p[1], p[1][:97] + [5]]
    a = replace(c, study="qa", sizes=((128, 0), (160, 97), (98, 97)))
    verify_prompts(a, p2)
