"""Check the decomposition on a public synthetic fixture."""

import numpy as np
import pytest
import torch

pytest.importorskip("mlx.core")
from counter_messages import MAPS, MODES, count, margins, terms


class Toy:
    p0 = torch.tensor([[0.3, 0.7], [0.6, 0.4]], dtype=torch.float64)
    like = torch.tensor([[1.0, -2.0], [-2.0, 4.0]], dtype=torch.float64)
    weight = 0.7

    @classmethod
    def prior(cls, q):
        return 4 * cls.p0 + q.flip(0)

    @classmethod
    def message(cls, q):
        return 3 * q.flip(0).flip(1)


def test_log_ratios():
    q = Toy.p0
    z = terms(Toy, q)
    correction = (Toy.like + Toy.prior(q).log() + Toy.weight * Toy.message(q)).softmax(-1)
    for i in range(len(q)):
        v = margins(z, i, 0, 1)
        np.testing.assert_allclose(v["full"], np.log(float(correction[i, 0] / correction[i, 1])))


def test_signed_switch_counts():
    xs = []
    for w in MODES:
        for reader in MAPS:
            for side in ("before", "after"):
                xs.append(
                    dict(
                        i=0,
                        site=2,
                        target=1,
                        plan=w,
                        reader=reader,
                        side=side,
                        correct=int(reader != "field" or side == "before"),
                    )
                )
    summary = count(xs)
    for row in summary:
        assert row["both"] == row["target_both"] == int(row["reader"] != "field")
        assert row["gained"] == row["repaired"] == row["both"] and not row["lost"]
    with pytest.raises(ValueError):
        count(xs[:-1])
