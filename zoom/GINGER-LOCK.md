# Freeze English answers and views

Both source readers have completed all decisions for all 1,031 English requests. Each made 14,851 calls in the same 33 input blocks before the additional scoring. The English answer file was kept separate from prediction. This lock records two prespecified comparisons before opening its grades.

1. [Original English transfer](GINGER-DECIDE.md) uses 41 answer rules and 316 placements per reader. The primary answer is `field_half` on the adapted reader and the primary screen is `three_average_half_mixed_joint`. Retain the independent answer and the screen's own pointer as [specified separately](GINGER-ASSOCIATION.md).
2. [Additional interval transfer](TARRAGON-TRANSFER.md) adds 204 display rules per reader, bringing the two-reader comparison to 1,040 rules. The fixed screen is `trained_full_solve_unit_128_joint`. The single screens chosen on Natural Questions selection are `original_warm_solve_contains_128_joint` and `trained_warm_solve_unit_128_back`. No choice may depend on the English annotations.

Preserve the two readers’ frozen scores, thresholds, positions, UTF-8 bytes and source inputs. Require the per-file hash checks and the second position calculation before reference grading. Report failures under the original decision rules. Public source descriptions are in [GINGER](GINGER.md). The [joint prediction receipt](GINGER-EVAL-PREDICTIONS.sha256) binds the decisions and their selection to the numerical records. Hashes provide change detection. They do not prove independent preregistration or absence of pretraining overlap.
