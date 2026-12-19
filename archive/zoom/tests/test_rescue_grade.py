import json
from dataclasses import replace

import numpy as np
import pytest

from experiments.yardstick_grade import controls, public
from src.data import OUT
from src.overtake_trial import SAME, plan
from src.rescue_bench import Voting
from src.rescue_grade import stages
from src.scout_bench import Extended
from src.yardstick_grade import Panel


@pytest.fixture(scope="module")
def panels():
    order = plan(json.loads((OUT / "overtake-settings.json").read_text()))[SAME][0]
    data, _, _ = controls()
    proof = [
        json.loads((OUT / (k + "-fixed.json")).read_text()) for k in ("overtake", "scout", "rescue")
    ]
    store = []
    for k in ("scout", "rescue"):
        with np.load(OUT / (k + "-totals.npz")) as f:
            store.append(dict(f))
    return order, data, proof, public(), store


@pytest.mark.parametrize("i", range(6))
def test_certificates(panels, i):
    order, data, (prior, old, new), stored, (middle, extra) = panels
    k = old[i]["panel"]
    b = Panel.from_store(k, stored, prior, data)
    pair = Extended.from_store(b, middle)
    a = pair.extend(b.task(order))
    last = Voting.from_store(pair, extra)
    z = last.extend(a)
    totals, shares = last.audit(a, old[i], z, new[i])
    assert len(z.blocks[0]) == 5508 and abs(sum(r["share"] for r in shares) - 1) < 1e-8
    assert totals["reads"] <= totals["earlier"]
    with pytest.raises(ValueError):
        last.audit(a, old[i], z, dict(new[i], panel="another"))
    (_, keys, after, before), diagnostics = last.scores(17)
    assert len(diagnostics) == len(keys) == 9 and np.all(after >= before)
    with pytest.raises(ValueError):
        Voting.from_store(replace(pair, base=replace(b, counts=b.counts[::-1])), extra)
    if i == 0:
        wrong = dict(extra)
        table = extra[k + "_table"].copy()
        wrong[k + "_table"] = table
        table[0, -37, 2] += 1
        with pytest.raises(ValueError):
            Voting.from_store(pair, wrong)


def test_decomposition():
    row = dict(
        panel="a",
        group="hard",
        method="first",
        n=9,
        opened=8,
        bought=7,
        retained=6,
        correct=6,
        reference=5,
        missing=-1.0,
        accepted=2.0,
        rejected=0.25,
        reference_sum=4.5,
        f1_sum=5.75,
    )
    record = {("a", "first"): {"hard_delta": 1.25 / 9}}
    assert list(stages([row], "a", ("a",), record)) == [row]
    for k, v in (("opened", 6), ("accepted", 1.0), ("bought", 9), ("f1_sum", 4.0)):
        with pytest.raises(ValueError):
            list(stages([{**row, k: v}], "a", ("a",), record))
