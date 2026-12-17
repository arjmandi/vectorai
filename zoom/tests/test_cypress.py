from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from experiments.cypress_check import compare
from src.cypress import MODES, Buffer, choose
from src.gather import Map


class Shape:
    """Expose any accidental change to row position or input grouping."""

    def forward(self, x, q):
        assert q and len(x) <= 4096
        return x[:, :64].astype("f"), (len(x) + np.arange(len(x))).astype("f")


def fake():
    rng = np.random.default_rng(7731)
    obj = Map.__new__(Map)
    obj.w = {
        "question.weight": rng.normal(size=(64, 384)).astype("f") * 0.02,
        "question.bias": np.zeros(64, "f"),
        "gate.weight": rng.normal(size=(1, 384)).astype("f") * 0.01,
        "gate.bias": np.zeros(1, "f"),
    }
    return obj


@pytest.mark.parametrize("n", (1, 62, 384, 1462, 4095, 4096, 4097, 8201))
@pytest.mark.parametrize("width", (83, 512, 1535, 4096))
def test_projection(n, width):
    row = compare(fake(), 1971 + n, n, width)
    assert row["gates"] == row["end"] + row["inside"] and row["stream_gates"] == 0


@pytest.mark.parametrize("seed", range(16))
def test_splice(seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(8902, 384)).astype("f2")
    with ThreadPoolExecutor(2) as pool:
        b = Buffer(Shape(), pool)
        for part in np.array_split(x, 1 + seed):
            b.offer(part)
        b.finish()
        rows = []
        while b.available():
            rows.append(b.take(min(b.available(), rng.integers(1, 1827))))
        b.complete()
    states, gates = [np.concatenate(v) for v in zip(*rows, strict=True)]
    assert np.array_equal(states, x[:, :64])
    assert np.array_equal(
        gates, np.r_[4096 + np.arange(4096), 4096 + np.arange(4096), 710 + np.arange(710)]
    )


def test_pilot_participates():
    entries = [dict(reader=k, equal=int(k != "stream1")) for k in MODES]
    rows = [
        dict(
            reader=k,
            run=i + 1,
            equal=int(k != "two1" or i != 2),
            seconds=0.01 if k.endswith("1") else 1.0,
        )
        for k in MODES
        for i in range(3)
    ]
    result, winner = choose(entries, rows)
    assert winner.mode == "serial"
    assert all(not r["eligible"] for r in result if r["method"].endswith("1"))
