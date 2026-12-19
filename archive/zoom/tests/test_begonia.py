import numpy as np

from src.begonia import FAMILIES, contrast, describe, features
from src.lilac import Input


def test_prompts_are_compared_within_a_question():
    d = Input(
        "The answer is never in the garden. There is only a pear tree there.",
        "Is this always true?",
    )
    words, language = describe(d)
    assert words[0] == 0 and 0 < words[1] == words[2] == words[3]
    assert len(language[0]) == 63 and language[0] != language[1]
    assert language[1] == language[2] == language[3]
    z = np.array([[5, 8, 7], [9, 9, 10], [3, 4, 4]])
    assert contrast(z).tolist() == [[-3, -1, 0, 0], [0, 1, 1, 1], [-1, 0, 0, 0]]


def test_repeated_history_and_no_future_context():
    rng = np.random.default_rng(42)
    a = dict(
        words=np.array([[0, 0, 111, 203], [0, 47, 47, 153]]),
        language=rng.normal(size=(2, 4, 63)).astype("f"),
        small=rng.normal(size=(2, 4, 7, 3, 2)).astype("f"),
        large=rng.normal(size=(2, 4, 36, 3)).astype("f"),
    )
    for v in a.values():
        v[0, 1] = v[0, 0]
        v[1, 2] = v[1, 1]
    a["small"][:, :, 4:, 2, :] = np.nan
    pred = {k: features(a, k) for k in FAMILIES}
    a["large"][:, -1] *= -3
    a["small"][:, -1] *= -2
    for k in FAMILIES:
        z = features(a, k)
        assert np.isfinite(z).all() and np.array_equal(pred[k][:, :3], z[:, :3])
        assert (z[0, 1] == z[0, 0]).all() and (z[1, 1] == z[1, 2]).all()
        assert (z[:, -1] != pred[k][:, -1]).any()
    # Six prompt scores contain a supported versus unsupported comparison
    # for each of the three named labels, for full and first-token logp.
    x = pred["full"]
    s = a["small"][:, :3, 4:, 0, :] - a["small"][:, :3, 4:, 1, :]
    check = contrast(s.swapaxes(-1, -2))
    assert np.array_equal(x[:, :3, 535:543], check.reshape(2, 3, -1))
