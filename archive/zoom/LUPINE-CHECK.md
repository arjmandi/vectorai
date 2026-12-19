# Can the stopping rule change the conclusion?

[Original fit](LUPINE-FIT.md) · [Decision rules](LUPINE-ANSWER.md)

**Reason for checking.** All three training runs reached the stated cap of 100 iterations. Maximum projected gradients were 1.082, 0.074 and 0.316 for the direct, single and revised fits, above the requested stopping tolerance. This diagnosis uses only fitting data. We have not graded any new prediction. Keep the 100-iteration weights as the primary, including if extra work would reverse the ranking.

**Test.** Use the exact same input and target distribution and objective. Start from the stored parameters of each fit, optimize with larger curvature memory and a tighter tolerance, up to 600 additional iterations. Use the separable bound from strong convexity to measure remaining objective error, with the original box constraints. Check objective and parameter movement, actual changes to the chosen answer and log posterior at every supported question, and whether the same selection thresholds still lead to the same decision. Compare with thresholds recalibrated on selection only. Distinguish reproducibility at a stopping time from stationarity. If a substantial gap remains, inspect conditioning and record it. Treat this as a sensitivity check, keep the same reference convention and paired-title comparisons. Do not select whichever stopping time wins.
