from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")


def test_separated_resume(tmp_path):
    from experiments.horizon_trial import visit
    from src.horizon_run import identify
    from src.horizon_store import label, paths

    refs = [SimpleNamespace(split="dev", article=i) for i in range(4)]
    group = [(r, False) for r in refs]

    def loader():
        return "device", 0.234

    made = []

    def execute(net, ref, models, short, opening, launch):
        assert net == "device" and not short
        made.append(ref.article)
        return dict(
            n=4,
            prefix=30,
            ask=40,
            opening=opening,
            launch=launch,
            seconds=12.4,
            split=ref.split,
            article=ref.article,
            short=short,
        ), {k: np.array([ref.article]) for k in ("final", "state", "small")}

    def check(x, arrays, ref, models):
        assert x["article"] == ref.article == arrays["small"][0]
        return [], None, dict(done=1), [dict(checked=True)], []

    kwargs = dict(home=tmp_path, loader=loader, executor=execute, verifier=check)
    p, _, _ = visit(group[:2], "dev", {}, 0.3, **kwargs)
    assert made == [0, 1] and [v["launch"] for v in p] == [0.3, 0]
    with pytest.raises(ValueError):
        visit(group, "verify", {}, 0.4, **kwargs)
    ledger, cks, steps = visit(group, "dev", {}, 0.5, **kwargs)
    assert made == [0, 1, 2, 3] and [v["launch"] for v in ledger] == [0.3, 0, 0.5, 0]
    assert [v["opening"] for v in ledger] == [0.234, 0, 0.234, 0]
    assert visit(group, "verify", {}, 3.0, **kwargs) == (ledger, cks, steps)
    assert made == [0, 1, 2, 3]
    assert identify(refs[-1], False) == 840530
    with pytest.raises(ValueError):
        label(refs[0], True)
    with pytest.raises(ValueError):
        label(SimpleNamespace(split="train", article=1))
    first = paths(refs[0], False, tmp_path)[0]
    first.write_bytes(first.read_bytes() + b" ")
    with pytest.raises(ArithmeticError):
        visit(group, "verify", {}, 1.0, **kwargs)


def test_no_labels(monkeypatch):
    from experiments import horizon_trial
    from src.horizon_menu import ALIASES, DIRECT, roster
    from src.match_menu import chart

    def references(split):
        return [
            SimpleNamespace(article=i, split=split) for i in range({"train": 118, "dev": 86}[split])
        ]

    monkeypatch.setattr(horizon_trial, "references", references)
    assert len(horizon_trial.sequence("dev", 0)) == 86
    assert len(horizon_trial.sequence("dev", 6)) == 6
    assert all(r.split == "train" and r.article == 0 for r, _ in horizon_trial.sequence("pilot", 0))
    assert all(r.split == "dev" and not v for r, v in horizon_trial.sequence("verify", 0))
    for stage, n in (("dev", -1), ("pilot", 3), ("verify", 3), ("debug", 0)):
        with pytest.raises(ValueError):
            horizon_trial.sequence(stage, n)
    for short in (False, True):
        names = chart(roster(short))
        assert set(DIRECT) <= set(names)
        assert tuple(names[-len(ALIASES) :]) == ALIASES
