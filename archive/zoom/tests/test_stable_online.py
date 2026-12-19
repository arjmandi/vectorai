from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")


@pytest.fixture(autouse=True)
def cpu():
    prior = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prior)


def fake():
    return SimpleNamespace(
        decode=lambda ids: "".join(chr(65 + n % 26) for n in ids),
        eos_token_id=1000,
        get_vocab=lambda: {},
        chat_template=None,
        clean_up_tokenization_spaces=False,
    )


@pytest.mark.parametrize("prior", (471, 512, 518, 780, 879, 1024, 1520, 1542))
def test_reference_schedule(prior):
    pytest.importorskip("mlx_lm")
    from experiments.stable_online import schedule
    from src.stable_read import plan

    p = tuple([1] * prior)
    for n in (465, 512, 518, 623, 1024, 1542, 2263):
        q = tuple([1] * n)
        for tag in ("fresh", "existing", "uniform"):
            original = plan([p, q], "existing" if tag == "fresh" else tag, tag == "fresh")
            assert original[0] == schedule((), p, tag)
            assert original[1] == schedule(p, q, tag)
        online = schedule(p, q, "online")
        assert online.keep <= min(prior, n - 1)
        if n == 1542:
            assert online.ends[-2:] == (1536, 1542) or online.keep == 1536


@pytest.mark.parametrize("backwards", (False, True))
def test_end_to_end(backwards):
    pytest.importorskip("mlx_lm")
    from experiments.folio_validate import synthetic
    from experiments.stable_online import METHODS, check, session, summary

    mx.random.seed(66)
    net = synthetic(128)
    prompts = [tuple([1] * n + [3, 4, 0]) for n in (69, 120, 168, 190)]
    tags = list(METHODS)
    if backwards:
        tags.reverse()
    out = session(net, fake(), prompts, 3, "original", tags, limit=1)
    check(out, prompts, 3, "original", tags, 1)
    full = list(summary(out))
    assert len(full) == 8
    for row in full:
        assert row["n"] == 4 and row["positions"] == 559
        assert row[row["method"] + "_ratio"] == 1.0
        assert row[row["method"] + "_wins"] == 0
        if row["method"] in ("fresh", "uniform"):
            assert row["discrepancy"] == 0
    out[0]["tokens"] -= 1
    with pytest.raises(ValueError):
        check(out, prompts, 3, "original", tags, 1)


def test_same_draw():
    pytest.importorskip("mlx_lm")
    from unittest.mock import patch

    from experiments import stable_online

    inputs = [(i, None) for i in range(18)]
    with patch.object(stable_online, "roster", return_value=inputs):
        left, right = list(stable_online.order()), list(stable_online.order())
    assert left == right
    assert [i for i, _ in left] == list(range(18))
    assert all(sorted(z) == sorted(stable_online.METHODS) for _, z in left)
