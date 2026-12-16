import numpy as np
import pytest

from experiments import trail_test
from experiments.beacon_test import aggregate
from src.beacon_field import SIZE
from src.trail_grade import (
    diagnostics,
    extra,
    fixed,
    jobs,
    precommit,
    queue,
    receipt,
    totals,
)
from src.trail_policy import FAMILIES, Setting
from tests.test_trail_policy import data


def setting():
    return jobs(
        [
            (q, Setting(k, late=8, hard=2, step=36))
            for k in FAMILIES
            for q in ("target", "half", "strict", "at050", "at090", "at100")
        ]
    )


@pytest.mark.parametrize("seed", [16, 57, 88])
def test_study(seed, tmp_path, monkeypatch):
    y, z, est, models, ledger, outcomes = data(seed)
    setup = setting()
    work = precommit(y, est, models, z, setup)
    assert len(work) == 138
    assert all(receipt(k, v)["privileged"] == 0 for k, v in work.items())
    truth = {k: outcomes[k] for k in ("winner", "source")}
    all_ = diagnostics(y, est, models, z, setup, truth, work)
    assert len(all_) == 151 and sum(x.ideal for x in all_.values()) == 13
    selected = list(fixed("check", ledger, est, truth["winner"].argmax(1), setup, all_))
    assert len(selected) == 7
    assert not any(
        v["gain"] is not None and v["gain"] < -1e-10
        for v in selected
        if v["method"] in ("two", "exact", "oracle")
    )
    with pytest.raises(ValueError):
        diagnostics(y, est, models, z, setup, truth, all_)
    assert len(set(queue())) == len(queue())
    if seed == 16:
        entries = {k: totals("check", k, ledger, v) for k, v in all_.items()}
        monkeypatch.setattr(trail_test, "RESULTS", tmp_path)
        output = trail_test.record(entries)
        counts = {(k, "check"): np.bincount(SIZE[v.mask], minlength=9) for k, v in all_.items()}
        results = list(extra(aggregate(output, counts, ["check"]), output, setup))
        for row in results:
            f = all_[row["method"]]
            assert row["privileged"] == int(f.ideal)
            assert np.isclose(row["rounds"], f.rounds.mean())
            assert np.isclose(row["f1"], ledger.choose(f.mask)["f1"].mean())
            assert np.isclose(row["visits"], f.visits.mean())
