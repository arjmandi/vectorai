import pytest

from experiments.reader_replay import records
from experiments.stride_verify import verify_cardinality, windows


def test_minima():
    assert windows() == 512


def test_changed_cardinality():
    row = records("stride_windows")[-1]
    args = (int(row["position"]), 3, 1e-12, 63)
    verify_cardinality(row, *args)
    for k in (
        "left",
        "right",
        "count",
        "one_less_right",
        "one_less_mass",
        "achieved_mass",
        "prior_visits",
        "binary_pass",
    ):
        with pytest.raises(ValueError):
            verify_cardinality(dict(row, **{k: "0"}), *args)
