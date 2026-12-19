import numpy as np
import pytest


def test_binding(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from experiments import enumeration_select as s
    from src.enumeration import Example, Request

    p = tmp_path / "input.npz"
    model = tmp_path / "weights"
    model.write_bytes(b"coefficients")
    monkeypatch.setattr(s, "weights", lambda *args: model)
    monkeypatch.setattr(s, "predictions", lambda *args: p)
    data = [
        Example("K", Request(("Who?",), ("B", "C")), ()),
        Example("R", Request(("Where?",), ("X",)), ()),
    ]
    args = dict(
        scores=np.arange(6, dtype="f").reshape(3, 2),
        ptr=[0, 2, 3],
        inventory=s.hash_order(data),
        source=s.digest(model),
    )
    np.savez(p, **args)
    assert [z.shape for z in s.read_scores("reserve", "ends", 1, data)] == [(2, 2), (1, 2)]
    with pytest.raises(ValueError):
        s.read_scores("reserve", "ends", 1, data[::-1])
    with pytest.raises(ValueError):
        s.read_scores("reserve", "chain", 1, data)
    for k, v in [
        ("source", "bad"),
        ("ptr", [0, 1, 3]),
        ("ptr", [1, 3, 4]),
        ("ptr", [0.0, 2.0, 3.0]),
        ("scores", np.full((3, 2), np.nan)),
    ]:
        np.savez(p, **{**args, k: v})
        with pytest.raises(ValueError):
            s.read_scores("reserve", "ends", 1, data)


def test_select_independent(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from experiments import common
    from experiments import enumeration_select as s

    monkeypatch.setattr(s, "RESULTS", tmp_path)
    monkeypatch.setattr(common, "RESULTS", tmp_path)
    monkeypatch.setattr(s, "CHOICES", tmp_path / "pick.json")
    monkeypatch.setattr(s, "EPOCHS", 2)
    monkeypatch.setattr(s, "weights", lambda arm, i: tmp_path / f"{arm}-{i}.w")
    monkeypatch.setattr(s, "predictions", lambda split, arm, i: tmp_path / f"{split}-{arm}-{i}.npz")
    for arm in s.MODELS:
        for i in [1, 2]:
            state = s.Sweep()
            state.n = state.true = 1574
            state.use_tags = arm != "ends"
            state.tags[:] = [50 if arm != "bio" else 115, 1574, 10]
            state.paths[:] = [102 if arm == "ends" else 100, 1574, 10]
            for t in state.tables.values():
                t[:] = [100, 1574, 20]
                if arm == "ends" and i == 2:
                    t[0, 2, 1] = [130, 1574, 10]
                    t[1, 3, 2] = [112, 1574, 10]
                if arm == "chain":
                    t[2, 3, 2] = [110, 1574, 10]
            s.write(s.gridname(arm, i), [z.row() for z in s.options(arm, i, state)])
            s.weights(arm, i).write_bytes(b"test")
            s.predictions("reserve", arm, i).write_bytes(b"test")
    s.finalize()
    choices, by_arm, best = s.frozen()
    assert by_arm == {"ends": "ends_core", "chain": "chain_span", "bio": "bio_argmax"}
    assert best == "bio_argmax"
    assert choices["ends_any"].hits == 130
    assert choices["ends_any"].epoch == 2
    assert choices["ends_any_original"].epoch == 2
    assert choices["ends_any_fixed"].epoch == 1
    assert choices["same_core"].hits == 100
    assert choices["reprice_core"].hits == 112
    s.weights("bio", 1).write_bytes(b"changed")
    with pytest.raises(ArithmeticError):
        s.frozen()
