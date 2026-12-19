from dataclasses import replace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm.models.qwen3")


@pytest.fixture(autouse=True)
def cpu():
    prior = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prior)


def small(quantized):
    import mlx.nn as nn
    from mlx_lm.models.qwen3 import Model, ModelArgs

    mx.random.seed(134)
    net = Model(
        ModelArgs(
            model_type="qwen3",
            hidden_size=64,
            num_hidden_layers=36,
            intermediate_size=128,
            num_attention_heads=2,
            num_key_value_heads=1,
            rms_norm_eps=1e-6,
            vocab_size=128,
            max_position_embeddings=2048,
            rope_theta=5e6,
            head_dim=64,
            tie_word_embeddings=True,
        )
    )
    net.eval()
    if quantized:
        nn.quantize(net, group_size=64, bits=4)
    mx.eval(net.parameters())
    return net


def layers(method):
    from src.velocity_fit import DEPTHS, Gate
    from src.velocity_law import Probe

    rng = np.random.default_rng(62540)

    def model():
        if method == "raw":
            return None
        w = tuple(rng.normal(size=(64, 4)) * 0.01 for _ in range(2))
        return Probe("pair", True, w, rng.normal(size=4))

    return [Gate(method, v, 0.1, 0.5, model()) for v in DEPTHS]


@pytest.mark.parametrize("quantized", [True, False])
@pytest.mark.parametrize("method", ["raw", "change"])
@pytest.mark.parametrize("threshold", [0.07, 0.8, 100, -1.0])
def test_execution(method, quantized, threshold):
    from src.folio_reader import prefill
    from src.velocity_fit import Path
    from src.velocity_live import answer, tile
    from src.velocity_risk import Tail
    from src.velocity_trace import arrays, trajectory
    from src.velocity_window import LIVE, Service, compare_row, individual, replay

    net = small(quantized)
    rng = np.random.default_rng(372)
    banks = prefill(net, list(range(24)), 11)
    tails = [rng.integers(128, size=h).tolist() for h in (1, 7, 11, 17, 5)]
    values = arrays([trajectory(net, banks, t) for t in tails])
    paths = Path(1, 24, np.array(list(map(len, tails))), **values)
    table = Tail.from_stories([[threshold]] * 59, 0.01)
    spec = next(s for s in LIVE if s.method == method)
    gates = layers(method)
    expected, debit = replay(paths, spec, gates, table)
    offers = individual(paths, gates)
    active = Service(spec, gates, table, len(tails))
    for j, t in enumerate(tails):
        y, all_data = answer(net, banks, t, active, inspect=True)
        assert j == active.index
        np.testing.assert_allclose(y, paths.final[j], atol=2e-6)
        np.testing.assert_allclose(all_data["forecasts"], offers.logits[j], atol=3e-6)
        np.testing.assert_allclose(all_data["scores"], offers.scores[j], atol=5e-6)
        np.testing.assert_allclose(np.asarray(tile(net, banks, t)), paths.small[j, -1], atol=2e-6)
        z, data = answer(net, banks, t, active)
        changed, gap, err = compare_row(dict(data, logits=z), expected[j])
        assert changed == 0 and max(gap, err) < 5e-6
    assert active.check() == debit
    with pytest.raises(ValueError):
        answer(net, banks[:-1], t, active)
    with pytest.raises(ValueError):
        tile(net, banks[:-1], t)
    active.spec = replace(spec, method="state")
    with pytest.raises(ValueError):
        answer(net, banks, t, active)
