import numpy as np

from experiments.guten_data import Book
from experiments.guten_field import ROUNDS, measure


def test_measure():
    t = " ".join("here" if i % 7 else "castle" for i in range(600))
    book = Book([t, "copper gate", "castle walls", "last"], ["the gate?", "who", "the castle?"])
    z, times, info = measure(book, 17)
    assert info["empty"] == 1 and info["words"] == 605 and info["asked"] == 3
    assert len(times) == ROUNDS * 5
    assert z["peak"].shape == (3, 10) and z["grid4"].shape == (3, 4)
    for r in times:
        if r["stride"] == 0:
            assert r["samples"] < 3 * 605 and r["moved"] == r["different"] == 0
        if r["stride"] == 1:
            assert r["samples"] == 3 * 605 and r["alt_moved"] == r["alt_value"] == 0
    assert z["peak"][0, 7] == 601
    assert np.all(z["word"][1] == 0)
