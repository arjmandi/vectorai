from dataclasses import replace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm.models.qwen3")


def roster(models):
    from src.velocity_fit import DEPTHS, PLANS, RISKS, Gate
    from src.velocity_law import Probe
    from src.velocity_window import key

    gates = {v[0].method: v[1] for v in models.values()}
    rng = np.random.default_rng(591)
    for k, (mode, shift) in PLANS.items():
        if k not in gates:
            gates[k] = []
            for d in DEPTHS:
                typ = "pair" if mode == "change" else mode
                w = tuple(
                    rng.normal(size=((4 * d if typ == "logits" else 64), 4)) * 0.02
                    for _ in range(2 if typ == "pair" else 1)
                )
                probe = Probe(typ, shift, w, np.zeros(4))
                gates[k].append(Gate(k, d, 0.1, 1, probe))
    data = {"sizes": np.ones(59, int)}
    for m in PLANS:
        for a in RISKS:
            for k in ("any", "first", "prefix"):
                data[key(m, k, a)] = np.full(59, -np.inf)
    return gates, data, {k: [[-np.inf]] * 59 for k in PLANS}


def test_complete_grading(monkeypatch, tmp_path):
    import csv
    import gzip

    from test_horizon_trial import fake

    from experiments.horizon_grade import compressed, grade, setup_summary, verify_table
    from src import horizon_check, horizon_run
    from src.horizon_policies import COUNT, ordered, profile
    from src.horizon_stats import primary
    from src.velocity_apply import QWEN, budgets

    prior = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        net, ref, models = fake()
        monkeypatch.setattr("src.match_writer.public_budget", lambda k: np.full((36, 8), k))
        monkeypatch.setattr(horizon_check, "QWEN", replace(QWEN, hidden=64))
        x, states = horizon_run.run(net, ref, models, short=True, show=False)
        calls, q, checks, live, local = horizon_check.check(x, states, ref, models)
        links = ["k", "m"]
        truth = {"k": (0, 0), "m": (2, 1)}
        panel = [(dict(x, short=False), calls, q, live, local, links)]
        gates, data, cutoff = roster(models)
        plans, rows = grade(panel, truth, gates, budgets(cutoff), ordered(data), True)
        assert len(rows) == len(plans["policy"]) == COUNT == 646
        assert len(plans["levels"]) == 12
        assert len(plans["prices"]) == 192
        assert len(plans["competition"]) == 768
        assert len(plans["heads"]) == len(local)
        assert len(plans["frames"]) == 32
        assert all(t["hard_n"] == 1 for t in plans["frames"])
        assert len(plans["static"]) == 4
        assert [x["n"] for x in profile([q], "train")] == [1, 2, 2]
        assert len(setup_summary(models, data)) == 4
        for items in plans.values():
            assert all(set(v) == set(items[0]) for v in items)
        out = tmp_path / "replay.gz"
        archive = compressed(rows, out)
        with gzip.open(out, "rt") as f:
            assert len(list(csv.DictReader(f))) == archive["rows"] == 646
        fixed = [r for r in rows if r["kind"] == "stop"]
        c, _, _ = primary(plans["frames"], fixed, 1, 9)
        assert len(c) == 5
        row = next(z for z in plans["static"] if z["name"] == "v_change")
        assert np.isclose(c[4]["estimate"], 100 * row["agreement_gain"])
        path = tmp_path / "folio_horizon_checks.csv"
        with path.open("w") as file:
            w = csv.DictWriter(file, fieldnames=checks)
            w.writeheader()
            w.writerow(checks)
        verify_table("checks", [checks], tmp_path)
        with pytest.raises(ArithmeticError):
            verify_table("checks", [dict(checks, article=3)], tmp_path)
    finally:
        mx.set_default_device(prior)
