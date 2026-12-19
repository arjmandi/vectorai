import numpy as np
import pytest

from src.hornbeam_pair import Panel, records, strongest


def test_reselect_on_draw_then_take_binding_metric():
    p = Panel(("me", "a", "b"), (), np.array([[10, 10], [11, 12], [12, 16]]), None, None, None)
    y = np.array(
        [
            [[75, 85], [74, 79], [64, 85]],
            [[79, 90], [71, 82], [80, 82]],
            [[72, 85], [72, 87], [60, 86]],
        ]
    )
    z = strongest(y, [1, 2])
    np.testing.assert_array_equal(z, [[74, 85], [80, 82], [72, 87]])
    f, s, b = list(records(p, y, 0, [1, 1, 2], {}))
    assert f["delta"] == 1 and f["methods"] == 2
    assert b["binding"] == "source" and b["delta"] == 0 and b["pass_zero"] == 0
    assert s["best"] == "b" and s["pass_zero"] == 1
    assert b["pass_one"] == 1 and b["low"] < -1.9


def test_denominator_varies_with_cluster_size():
    q = [dict(arm="a", rights="common", mac=6, padded_mac=8, source=0.5, f1=0.5)]
    g = [
        dict(arm="a", article=i, n=n, source=n / 2, f1=n / 2)
        for i, n in enumerate([20] * 32 + [24] * 16)
    ]
    p = Panel.from_rows(q, g)
    y = p.simulate(108)
    assert y.shape == (109, 1, 2)
    np.testing.assert_allclose(y, 50)
    for wrong in (g[:-1], g + [g[-1]], g[:-1] + [dict(g[-1], n=100)]):
        with pytest.raises(ValueError):
            Panel.from_rows(q, wrong)
