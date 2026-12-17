import numpy as np
import pytest

from experiments.elm_grade import compare
from experiments.elm_report import crossover, evaluate, interval, pairs, passes, summary, unpack
from src.elm import RANK, board, reached


@pytest.mark.parametrize("gain", [-3, 0, 4])
@pytest.mark.parametrize("debt", [-7, 0, 12])
def test_time_regions(gain, debt):
    area, cut = interval(debt, gain)
    for n in range(1, 33):
        match = (area == "from" and n >= cut) or (area == "through" and n <= cut)
        assert bool(match) == (n * gain >= debt)


def data():
    chosen = [f"{r}_12_12_omit" for r in RANK]
    names, matched = board(chosen)
    all_rows = []
    for i in range(1, 4):
        gold = np.arange(20) % 4
        hard = np.arange(20) >= 10
        answers = {k: gold.copy() for k in names}
        answers["raw28"][11:] = 1
        answers["vote24"][:6] = 2
        for k in names:
            d = reached(k)
            w = d * 3.0
            u = 0.2 if k == "raw28" else 1.0 if k == chosen[0] else 3.0
            out = dict(
                article=i,
                source="abc" if i < 3 else "def",
                method=k,
                n=20,
                difficult=10,
                correct=int((answers[k] == gold).sum()),
                hard=int((answers[k][hard] == gold[hard]).sum()),
                calls=3,
                length=18,
                tokens=200,
                blocks=5200,
                extra_kv=200,
                pairs=50,
                probes=0,
                head=120,
                macs=1550,
                storage=d * 4096 * 18,
                writer=w,
                reader=u,
                total=w + u,
            )
            for tag, index in pairs(names, chosen).items():
                for a, b in compare(answers[k], gold, hard, answers[names[index]]).items():
                    out[f"{tag}_{a}"] = b
            all_rows.append(out)
    return all_rows, names, chosen


def test_pricing():
    rows, names, chosen = data()
    x, s = unpack(rows[::-1], names, chosen)
    good = passes(x, pairs(names, chosen))["sample_joint"]
    assert good.shape == (3, len(names))
    assert good.sum() == (len(names) - 2) * 3
    assert len(list(summary(x, s, names, chosen))) == 3 * len(names)
    assert len(list(crossover(x, names, chosen))) == 2 * (len(names) - 1)
    challenges = [
        r
        for k, r in evaluate(x, names, chosen, 50)
        if k == "challenge" and r["primary"] and r["goal"] == "sample_joint"
    ]
    reader, total, macs = challenges
    assert reader["ratio"] == 3 and reader["other"] != "raw28" and reader["supported"]
    assert not total["supported"] and total["ratio"] < 1 and total["other"] == "vote20"
    assert not macs["supported"] and macs["ratio"] == 1
    for extra in (
        dict(full_same=1),
        dict(reader=0),
        dict(calls=1),
        dict(length=1),
        dict(method="zz"),
    ):
        with pytest.raises(ValueError):
            unpack([{**rows[0], **extra}, *rows[1:]], names, chosen)


def test_no_eligible_alternative():
    rows, names, chosen = data()
    x, _ = unpack(rows, names, chosen)
    x["hard"][:] = 0
    x["hard"][:, names.index("vote28")] = 10
    gaps = [
        v
        for k, v in evaluate(x, names, chosen, 20)
        if k == "challenge" and v["method"] == "vote28" and v["goal"] == "sample_joint"
    ]
    assert gaps and all(
        v["ratio"] is None and v["valid_ratio"] == 0 and v["other"] is None for v in gaps
    )
