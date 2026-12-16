import numpy as np
import pytest

from src.beacon import locate
from src.gather_grade import MODELS, PANELS, article_rows, calibration, comparisons
from src.rank_forecast import opening


def test_relevance_forecasts_only_include_charged_words():
    n = 72
    mask = np.arange(n) % 5 == 0
    data = np.linspace(0.05, 0.95, n)
    observed = calibration(data, data, mask)
    assert np.all(observed["mse"] == 0.0) and np.all(observed["bias"] == 0.0)
    assert np.all(observed["logloss"][mask] > 0.0) and np.all(observed["logloss"][~mask] == 0.0)
    with pytest.raises(ValueError):
        calibration(data * 0.0, data, mask)


def test_pooled_gain_and_missing_source():
    n = 72
    rng = np.random.default_rng(5155)
    y = dict(prior=np.broadcast_to(-np.arange(8), (n, 8)).astype(float), head=np.zeros((n, 8, 6)))
    y["head"][:, 1, 3] = 11.0
    assert (locate(y) == 1).all() and (opening(y)[:, 0] == 0).all()
    src = np.arange(n) % 9
    truth = np.arange(8) == src[:, None]
    scores = np.repeat(truth[:, :, None], 2, axis=2).astype(float)
    maximum = rng.normal(size=truth.shape)
    models = {
        k: dict(source=0.05 + 0.9 * truth, shortfall=np.full(n, 0.05), paid=0.05 + 0.9 * truth)
        for k in MODELS
    }
    models["single"] = dict(models["single"], source=np.full((n, 8), 0.05))
    records = []
    for panel in PANELS:
        records.extend(article_rows(panel, y, maximum, models, truth, scores, np.arange(n) // 9))
    summary, pairs = comparisons(records, 32)
    assert len(summary) == 24
    by = {r["method"]: r for r in summary if r["panel"] == "test"}
    assert np.isclose(by["field"]["source_mse"], 0.0025)
    assert by["field"]["top"] == 8 / 9
    assert by["field"]["rank"] == 17 / 9
    assert by["field"]["hard_first"] == 1.0
    assert by["retrieval"]["late_first"] == 0.0
    assert by["single"]["f1"] == 1 / 9
    rec = next(t for t in pairs if t["reference"] == "single" and t["metric"] == "top")
    assert np.isclose(rec["estimate"], 7 / 9) and rec["estimate"] == rec["lo"] == rec["hi"]
    with pytest.raises(ValueError):
        comparisons(records[1:], 32)
    with pytest.raises(ValueError):
        comparisons(records + [records[0]], 32)
