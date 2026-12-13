import csv
import json
from decimal import Decimal, localcontext
from fractions import Fraction
from hashlib import sha256

import numpy as np
import pytest

from scripts.dictionary import ROOT, rotors
from vectorai import decode
from vectorai.affine import PICTURED, Affine, decimal_bounds, interval
from vectorai.field import hypothesis, measure, solver_errors
from vectorai.harmonic import ROTATIONS, Q, basis


@pytest.mark.parametrize("x", ["0", "1", "-4", "4", "1/3", "-13/7"])
def test_oracle(x):
    with localcontext() as ctx:
        ctx.prec = 120
        u = Fraction(x)
        t = Decimal(u.numerator) / Decimal(u.denominator)
        v = t + 1 - (t - 1).exp()
        lo, hi = interval(x, 80)
        assert lo <= Fraction(v) <= hi
        assert hi - lo <= Fraction(1, 10**80)
        a, b = map(Decimal, decimal_bounds(x, 70))
        assert a <= v <= b and b - a <= Decimal("1e-70")


def test_measured_plot():
    r = measure(ROOT / "data/field.png")
    assert r["fits"][0]["test"] >= 70
    assert r["fits"][0]["candidate_median_deg"] < 0.2
    assert r["fits"][3]["candidate_median_deg"] > 2.0
    assert r["median_px"] < 1.0
    assert solver_errors()[-1]["rk4"] < 1e-8
    assert solver_errors()[-1]["biased"] > 0.006


def test_dictionary():
    assert rotors() == ROTATIONS.tobytes()
    freq = json.loads((ROOT / "data/noaa/constituents.json").read_text())["degrees_per_hour"]
    t = np.arange(8784)[:, None] * np.deg2rad(list(freq.values()))
    v = basis(8784) / Q
    assert np.max(abs(v[:, ::2] - np.cos(t))) < 0.00002
    assert np.max(abs(v[:, 1::2] - np.sin(t))) < 0.00002


def test_entire_corpus():
    data = ROOT / "data/noaa"
    catalog = json.loads((data / "manifest.json").read_text())
    assert len(catalog) == 48
    for key, meta in catalog.items():
        raw = (data / (key + ".i16")).read_bytes()
        assert sha256(raw).hexdigest() == meta["sha256"]
    with (ROOT / "results/rates.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 47 * 3
    for r in rows:
        key = f"{r['year']}-{r['station']}-{r['product']}"
        archive = (ROOT / "results/archives" / (key + ".vai")).read_bytes()
        assert len(archive) == int(r["archive"])
        x = np.fromfile(data / (key + ".i16"), dtype="<i2")
        result = decode(archive[: int(r["prefix"])], int(r["tolerance"]))
        assert result.consumed == int(r["prefix"])
        assert np.max(abs(x.astype(np.int64) - result.samples)) == int(r["actual"]) <= result.bound
        assert int(r["best_bytes"]) == min(
            int(r[a]) for a in ("raw", "ar", "predictive", "zstd", "zfp", "progressive")
        )
        if not result.bound:
            assert x.tobytes() == result.samples.tobytes()


def test_hypothesis():
    stats = measure(ROOT / "data/field.png")
    blob = hypothesis(stats)
    assert len(blob) == 13
    assert Affine.load(blob) == PICTURED
    assert blob == (ROOT / "results/field.vaf").read_bytes()
    with pytest.raises(ValueError):
        Affine.load(blob[:-1] + bytes([blob[-1] ^ 1]))
    with pytest.raises(ValueError):
        hypothesis({**stats, "p95_px": 5})


def test_affine_general():
    # y' = 2x + 3, y(1)=2 gives y=x^2+3x-2
    assert interval("2", 30, Affine(2, 0, 3, 1, 2)) == (8, 8)
    # y' = -2y, y(0)=3
    with localcontext() as ctx:
        ctx.prec = 100
        expected = 3 * Decimal(-4).exp()
        lo, hi = interval("2", 50, Affine(0, -2, 0, 0, 3))
        assert lo <= expected <= hi
        assert hi - lo <= Fraction(1, 10**50)


def test_long_decimal_output():
    lo, hi = decimal_bounds("1/2", 4400, Affine(0, 0, 1, 0, 0))
    assert lo == hi == "0.5" + "0" * 4400


def test_curve_rendering():
    from scripts.render_study import measure as score
    from vectorai.render import functions, render, segments

    for width in [512, 1360, 4096]:
        stats = score(PICTURED, width, round(width / 54), 0.05)
        assert stats["max_deg"] < 2e-6
        assert stats["max_sampled_px"] <= stats["chord_bound_px"] <= 0.05
    svg = render(Affine.load((ROOT / "results/field.vaf").read_bytes()), 1360, 25, 0.05)
    assert svg == (ROOT / "output/Direction-field.svg").read_text()
    for model in [Affine(1, 0, 2, 1, -1), Affine(-1, 1, 0, 1, 2), Affine(1, -2, 1, 0, 0)]:
        chords = segments(model, 512, 0.1)
        assert len(chords) > 0
        for a, ya, b, yb, bound in chords:
            midpoint = functions(model)((a + b) / 2)[0]
            assert abs((ya + yb) / 2 - midpoint) * 150 * 512 / 1360 <= bound + 1e-10
    for width, err in [(0, 1), (1024, 0), (1024, float("nan"))]:
        with pytest.raises(ValueError):
            segments(PICTURED, width, err)
