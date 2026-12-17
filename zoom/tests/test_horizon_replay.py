import pytest

from experiments.horizon_replay import check, numbers, sum_reader


def test_retain_exact_integers_and_unequal_sample_totals():
    assert numbers(dict(ops=str(2**54 + 1)))["ops"] == 2**54 + 1
    with pytest.raises(ArithmeticError):
        check({"mac": str(2**54)}, dict(mac=2**54 + 1))
    v = [
        dict(
            article=i,
            n=18 + int(i < 4),
            hard_n=10 + int(i < 13),
            hard_correct=1,
            correct=3,
            same=4,
            bill=1.0,
            serve=2.0,
            mac=6,
            bytes=100,
            depth=12,
            exits=2,
            decisions=5,
            skipped=7,
            fixed=1,
            lost=1,
            tv=0.0,
            nll=0.0,
            kl=0.0,
            regret=0.0,
        )
        for i in range(86)
    ]
    a = sum_reader(v)
    assert a["wall"] == 258 and a["mac"] == 516
    assert a["accuracy"] != a["story_accuracy"]
    with pytest.raises(ArithmeticError):
        sum_reader(v[:-1] + v[:1])
    with pytest.raises(ArithmeticError):
        sum_reader(v[:-1] + [dict(v[-1], correct=0)])
