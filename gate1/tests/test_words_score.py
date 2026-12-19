from pathlib import Path

import numpy as np
from lexical_isolate import run
from lexical_score import bootstrap, chapter_data, grade
from record import Spec, half, seal
from word_prefix import encode


def test_isolated(tmp_path):
    classifier = np.zeros((25, 11))
    classifier[0, 4], classifier[0, 6] = 2.0, -3.0
    decoder = tmp_path / "weights.npy"
    np.save(decoder, classifier)
    wire = seal(Spec("mean", 16, 1, 24, 24, 1, 100), [half(np.ones(24))], 84)
    z, pred, inputs = run(wire, decoder)
    assert z.shape == (100, 24)
    assert set(pred) == {4}
    assert sorted(x for x in inputs if Path(x).suffix != ".py") == ["decoder.npy", "record.bin"]
    bank = np.ones((32, 24))
    bank[7] *= -1
    prior = tmp_path / "table.npy"
    np.save(prior, bank)
    code = np.arange(32)
    z, pred, files = run(encode(code, 112), decoder, prior)
    np.testing.assert_array_equal(z, bank)
    assert pred[7] == 6 and int((pred == 4).sum()) == 31
    assert "public.npy" in files


def test_counts():
    ids = np.array([3, 5, 9, 3, 7, 9, 3])
    pred = np.array([3, 5, 7, 9, 7, 3, 6])
    x = np.arange(7)[:, None].astype(float)
    r = grade("x", "trial", x, x, ids, pred, np.array([3, 9]), ids > 3, np.array([0, 2, 7]))
    assert r["matches"] == 3 and r["exact_passages"] == 1
    assert r["negatives"] == 5 and r["negative_correct"] == 1
    assert r["negative_substituted"] == 2 and r["negative_missed"] == 2
    assert r["negative_added"] == 0 and r["unseen"] == 3


def test_reselect_on_draw():
    x = np.array([[1.0], [1.0]])
    ids = np.array([2, 2])
    groups = np.array([0, 1])
    table = {
        m: chapter_data(x, np.array(guess)[:, None] - 1, ids, np.array(guess), groups)
        for m, guess in {
            "A": [2, 2],
            "B": [2, 1],
            "C": [1, 2],
        }.items()
    }
    # Each extreme draw has a perfect rival reselected in it.
    weights = np.array([[2, 0], [0, 2]])
    for metric in ("rrse", "top1"):
        r = bootstrap(table, "A", metric, ("B", "C"), weights)
        assert r["gain_pp"] > 0 and r["lower"] == r["upper"] == 0
