import pytest

from experiments.turn_vote import choices


@pytest.mark.parametrize("old", ["", "Unknown", "**Unknown**", "Insufficient evidence."])
def test_unknown_does_not_vote(old):
    got = choices([old, "The Hatter", old, "Tea"])
    assert got == dict(consensus=1, last=3, first=1, shortest=3, longest=1)
    assert set(choices([old, old]).values()) == {0}
    assert set(choices([old, "The hat"]).values()) == {1}


def test_consensus_and_duplicate_answers():
    assert choices(["a cat", "Alice", "Alice"])["consensus"] == 1
    assert choices(["girl", "the young girl", "young"])["consensus"] == 1
    assert choices(["one", "two", "three", "four"])["consensus"] == 0
    assert choices(["one", "two", "three", "two"])["consensus"] == 1
    assert choices(["one", "two", "two", "one"])["consensus"] == 0
    with pytest.raises(ValueError):
        choices([])
