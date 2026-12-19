# Can a more reliable forecast buy a better sequence of quotations?

[Design](ACACIA.md) · [Inventory](ACACIA-INPUTS.md) · [Calibration](ACACIA-FORECAST.md) · [Finite optimization](ACACIA-FLOW.md) · [Acceptance tests](GOALS-UPDATE.md)

**Exploratory plan before new fits.** There are two outcomes. The scientific question asks whether a correction can lower the average squared probability error over the distinct offered views. The practical question asks whether it helps the final displays. A win at one does not excuse a loss at the other.

## Forecast decision

Use the single forecaster chosen by the smallest held-book squared error within the 16 development books. All questions have equal weight. Keep the 12 original forecasts, eight-pass implication repair, unprotected last mixture (a numerical diagnostic using all 1,024 iterations) and the six certified prefixes. Here "unprotected" refers only to the loss check. All menus retain source protection. At each step report the best lower and upper integers, changes, counts and uncertainty without dropping cases with zero improvement. Measure the error of every method before and after the correction. Reproduce the membership vector for the actual unaltered reference at every question. Any outcome outside the enumerated set invalidates the proof application. Report changes versus the chosen original, every raw rival, the best original per resample, and implication repair, using paired book draws.

As a stricter control apply the last certified correction to every original forecaster, without reselecting the primary. A direct decoder using the same projected numbers has access to the same information. There is no claim of an advantage over an exact direct implementation of the same projection. Keep redundant forecasts and ties in the table.

## Text decision

The candidates at each width are **all** distinct offered views with price no more than the displayed width. The same candidate can be reused at larger budgets. All endpoints are physical source positions. Only retain a partial sentence if the registered source guard permits it. The entire previous word set must survive. No lost earlier words can be excused by showing the same text at another position.

Compare three decoders for every forecast. A direct decoder maximizes the displayed probability separately at each width. A forward decoder starts at 48 and optimizes each next step among supersets. The primary decoder maximizes the sum over the three widths. For every middle view enumerate its eligible earlier and later views and maximize separately on the two sides. Break ties by the order of the coordinate tuples, including for whole paths. Report stability by the difference in score from the best other display. For the joint comparison take the top two distinct paths. Count a missing alternative as a forced choice. Verify optimality and claims of unique winners on small examples by exhaustive search. Preserve every nested path and audit containment and protection. Independent choices may lose earlier words. Record these losses and include those methods as full-strength competitors. The primary is the calibrated model and last certified update with the joint decoder.

## Comparisons

Use all 1,800 exact outcomes on the 60 comparison books, with the original 299 unmatched targets included. Use 10,000 paired book draws with the same seed and reselected-control procedure as [the previous comparison](MIMOSA-VIEWS.md). Require a strictly positive adjusted lower bound at each width and the mean for a placement win. Use the strongest of the earlier methods excluding only the five explicitly unprotected diagnostics, all new original forecasts with every decoder, implication and uncorrected final mixture alternatives, and independent decisions with the very same primary scores. Also show the comparison to all other new methods and the previous unprotected diagnostics. A numerical gain on the 16 development books is descriptive.

Validate grades with original character and word addresses. Report the consequences of precision versus word budget separately. No correct source is supplied to the reader. These measurements do not check whether a person can answer correctly from the visible text. They cannot alone establish semantic zoom or competitive wall-clock cost.
