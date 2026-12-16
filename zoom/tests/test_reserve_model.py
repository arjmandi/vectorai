import numpy as np
import pytest

from src.reserve_model import fit, recover
from tests.test_snell_model import sample


@pytest.mark.parametrize(
    "name",
    ["raw_protect", "log_protect", "log_teacher", "whole_source", "divide_teacher", "current"],
)
def test_reserve(name, tmp_path):
    try:
        import lightgbm

        assert lightgbm.__version__
    except (ImportError, OSError) as exc:
        pytest.skip(str(exc))
    view, raw, grades, ledger = sample()
    x = view.replay(raw)
    row = fit(name, 1, x, grades, np.arange(len(raw)) % 8, tmp_path, 3)
    model = recover(name, 1, row["sha256"], tmp_path)
    assert np.isclose(model[0](x[0]).mean(), row["first"], rtol=0, atol=1e-14)
    if not name.startswith("raw"):
        assert not row["zero"] and row["minimum"] > 0
    with pytest.raises(ValueError):
        recover(name, 1, "", tmp_path)
