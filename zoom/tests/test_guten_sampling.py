import pytest

from experiments.guten_sampling import ROUNDS, STRIDES, recount


def example():
    meta = dict(book="9", split="test", questions="2", input="abc", words="200")
    cost = dict(**meta, layout=1, dictionary=1, prepare=0.25, parts=4, hits=2, asked=2, empty=0)
    runs = [
        dict(
            book="9",
            split="test",
            stride=h,
            rep=r,
            samples=(400 if h == 1 else 16),
            asked=2,
            parts=8,
            different=0,
            moved=0,
            top=0,
            alt_value=0,
            alt_moved=0,
            loss=0.0,
            seconds=4.0 if h == 1 else 0.25,
        )
        for h in STRIDES
        for r in range(ROUNDS)
    ]
    return [meta], [cost], runs


def test_recount():
    m, z, a = example()
    y = next(r for r in recount(m, z, a) if not r["stride"])
    assert y["fraction"] == 0.04 and y["ratio"] == 16 and y["full_ratio"] == 2.5


@pytest.mark.parametrize(
    "key,bad",
    [
        ("samples", 50),
        ("top", 1),
        ("moved", 100),
        ("loss", 0.002),
        ("alt_value", 1),
        ("seconds", 0),
    ],
)
def test_bad_row(key, bad):
    m, z, a = example()
    for r in a:
        if not r["stride"]:
            r[key] = bad
    with pytest.raises(ValueError):
        recount(m, z, a)
