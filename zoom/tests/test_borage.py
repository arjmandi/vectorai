import numpy as np

from experiments.borage_fit import fingerprint
from src.borage import choice_path, model_path, score_path


def test_separated_artifacts():
    paths = set()
    for model in ("borage", "comparison"):
        for family in ("direct", "field"):
            paths.add(model_path(family, "long", model))
        for k in ("val", "eval"):
            paths.add(score_path(k, "shard", model))
            paths.add(choice_path(k, model))
    assert len(paths) == 12
    assert all(f.name.startswith(("borage", "comparison")) for f in paths)


def test_include_shape_type_and_order():
    x = np.arange(20, dtype="i4")
    assert fingerprint(x) == fingerprint(x.copy())
    assert (
        len(
            set(
                (
                    fingerprint(x),
                    fingerprint(x.reshape(2, -1)),
                    fingerprint(x.view("f4")),
                    fingerprint(x[::-1]),
                )
            )
        )
        == 4
    )
