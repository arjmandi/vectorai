import numpy as np
import pytest

from src.tulip_signal import SHAPES, TAU, Curve, curves, loss, profile, wave


def test_response_over_intervals_is_exact_even_outside_the_visible_part():
    t = np.array([20, 24, 29, 39, 50, 53])
    a = np.array([1, 10, 19, 21, 28, 47, 51, 60])
    b = a + np.arange(1, len(a) + 1)
    for tag in SHAPES:
        f = wave(t[None, :], a[:, None], b[:, None], tag)
        np.testing.assert_array_equal(
            f, wave(t[None, :] + 54321, a[:, None] + 54321, b[:, None] + 54321, tag)
        )
        assert np.all((f >= 0) & (f <= 1.000000001))
        assert not f[-1].any()
        if tag == "echo":
            for j, (u, v) in enumerate(zip(a, b, strict=True)):
                z = 0.0
                table = [z]
                for x in range(t.max()):
                    z = z * np.exp(-1 / TAU) + (u <= x < v) * TAU * (1 - np.exp(-1 / TAU)) / (v - u)
                    table.append(z)
                np.testing.assert_allclose(f[j], np.asarray(table)[t], atol=1e-12)


@pytest.mark.parametrize("trend", [False, True])
def test_matched_profile_is_dense_regression_with_nuisance_terms(trend):
    rng = np.random.default_rng(57616)
    for _ in range(20):
        t = np.r_[0, np.cumsum(rng.integers(1, 17, size=rng.integers(1, 25)))] + 9385
        a = rng.integers(t[0] - 40, t[-1] + 12, 7)
        b = a + rng.integers(1, 50, 7)
        curves = np.vstack([wave(t[None, :], a[:, None], b[:, None], k) for k in SHAPES])
        x = np.column_stack([np.ones(len(t)), t - t[0]])[:, : 1 + int(trend)]
        s = rng.normal(size=(len(t), 3))
        base = s - x @ np.linalg.lstsq(x, s, rcond=None)[0]
        fit = profile(t, s, curves, trend)
        for j, y in enumerate(curves):
            z = np.column_stack((x, y))
            c = np.linalg.lstsq(z, s, rcond=None)[0]
            direct = (base**2).sum(0) - ((s - z @ c) ** 2).sum(0)
            np.testing.assert_allclose(fit.reduction[j], direct, rtol=1e-8, atol=1e-8)
            if fit.norm[j]:
                np.testing.assert_allclose(fit.slope[j], c[-1], rtol=1e-7, atol=1e-7)
            else:
                assert not fit.slope[j].any()


def test_preserve_negative_evidence_and_singular_linear_observations():
    t = np.arange(0, 100, 2)
    u = wave(t, 17, 29, "integral")
    x = np.column_stack((11 + 0.07 * t - 5 * u, t * 0 + 1, 19 - 0.8 * t))
    fit = profile(t, x, np.stack((u, np.ones(len(t)), t)), True)
    np.testing.assert_allclose(fit.slope[0], [-5, 0, 0], atol=1e-10)
    np.testing.assert_allclose(fit.agreement[0], [-1, 0, 0], atol=1e-10)
    assert np.array_equal(fit.norm[1:], [0, 0])


def test_unsampled_logits_do_not_enter_coarse_design():
    t = np.array([1, 9, 17, 22, 25, 32])
    x = np.zeros((len(t), 28, 2), "f")
    x[:, :, 0] = np.array([-2, 3, -2, -1, -5, 2])[:, None]
    index = np.zeros((len(t), 7), "i")
    index[:, 3:5] = [t[0], t[-1]]
    index[:, 5] = t
    index[:, 6] = [0, 2, 1, 1, 2, 0]
    (coarse,) = curves(index, np.array([0, len(t)]), x, 1)
    (fine,) = curves(index, np.array([0, len(t)]), x, 2)
    diag = loss(coarse, fine, "last")
    assert diag["lost"] == 1 and diag["extra"] == 0 and diag["concealed"] == 18.0
    x[index[:, 6] == 2] = np.nan
    (again,) = curves(index, np.array([0, len(t)]), x, 1)
    np.testing.assert_array_equal(coarse.signal, again.signal)
    np.testing.assert_array_equal(coarse.evaluate(coarse.axis, coarse.signal), coarse.signal)
    assert Curve(t, fine.logits, t[0], t[-1]).verify().size == 31
