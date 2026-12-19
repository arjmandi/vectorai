from dataclasses import replace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm.models.qwen3")


def test_mock_launch():
    from mlx_lm.models.qwen3 import Model, ModelArgs

    from experiments.velocity_check import test_run, verify
    from experiments.velocity_one import quantiles
    from src.folio_reader import prefill
    from src.velocity_fit import DEPTHS, PLANS, RISKS, Gate, Path
    from src.velocity_law import Probe
    from src.velocity_trace import arrays, trajectory
    from src.velocity_window import key

    prior = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        mx.random.seed(3180)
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
        mx.eval(net.parameters())
        banks = prefill(net, list(range(24)), 11)
        tails = [[1, 4, 0], [6], [11, 7, 3, 14, 9, 15]]
        v = arrays([trajectory(net, banks, t) for t in tails])
        q = Path(0, 24, np.array(list(map(len, tails))), **v)
        rng = np.random.default_rng(108)
        pack = {"sizes": np.ones(59, int)}
        events = {m: [[-np.inf]] * 59 for m in PLANS}
        for m in PLANS:
            for a in RISKS:
                for kind in ("any", "first", "prefix"):
                    pack[key(m, kind, a)] = np.full(59, -np.inf)
        assert len(quantiles(events, pack)) == len(PLANS) * len(RISKS) * 3 * 20
        model = Probe(
            "pair", True, (rng.normal(size=(64, 4)), rng.normal(size=(64, 4))), np.zeros(4)
        )
        gates = {
            m: [Gate(m, d, 0.1, 1, model if m == "change" else None) for d in DEPTHS]
            for m in ("change", "raw")
        }
        rows, ctrl = test_run(net, banks, tails, q, gates, pack)
        verify(rows, ctrl)
        assert [x["skipped"] for x in rows] == [2, 2, 2, 0]
        bad = rows.copy()
        bad[0] = dict(rows[0], forecast=1)
        with pytest.raises(ArithmeticError):
            verify(bad, ctrl)
        with pytest.raises(ArithmeticError):
            verify(rows, dict(ctrl, changed=1))
        with pytest.raises(ValueError):
            test_run(net, banks, tails, replace(q, number=1), gates, pack)
    finally:
        mx.set_default_device(prior)
