# Empty bins in a probability distribution

The first price fit on fold zero stopped at the first-stage model. CatBoost rejects a constant output column by default. Some of the outer bins in the [specified distribution](ABSENCE-PRICE.md) receive no observations. A zero column is the correct training target for an empty bin.

Enable `allow_const_label=True` for the same squared-error model. Keep the bins, all weights, parameters, training cases, calibration, folds, thresholds and scoring rules as specified. The [first version](history/absence_gate.py.txt) remains available. A synthetic fit with one variable response and two constant responses returned the correct constant components for every row. This fix precedes any test grade.
