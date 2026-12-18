# Can the book reader keep earlier words under stronger protection?

**On 120 fitting requests the implementation preserved all earlier words along every nested path.** On the full-sentence paths it cut no sentences under the fixed splitter. This was an engineering rehearsal on four familiar training books with 12 boosting rounds, using the same requests to train and inspect the models. It is not a quality comparison on new books.

[Observation plan](../SYCAMORE-FIT.md) · [Decision plan](../SYCAMORE-DECISION.md) · [Measurement ceilings](SYCAMORE-CHECK.md) · [Results by configuration](../results/sycamore_pilot_summary.csv) · [Integer certificates](../results/sycamore_pilot_certificate.csv)

## How did the input change?

Across these four books the first-token rule observed 42,250 edges. Resolving shared openings used 116,207 edges in total. Extending the four highest conditional starts required 34,513 word-cut measurements. Of those, 372 reached the actual end of an excerpt. The remaining 34,141 are observed comparisons between continuing and stopping. Preserve residual probability when the observed range ends. Two untrained baselines explicitly place it at the last measured horizon. The fitted models receive the uncertainty.

All 24 pilot fits reproduced their model and training-prediction fingerprints in new processes. The 83 conditional training examples contained 20,781 interval hypotheses. The zero-weight screen derivative agreed with the original joint classifier to $3.34\times10^{-16}$ or better. The first, deeper and endpoint treatments retain **identical access** across the five respective interval losses. The policy using only the first token cannot inspect later probabilities.

[First token](../results/sycamore_pilot_first_fit.csv) · [Six tokens](../results/sycamore_pilot_prefix_fit.csv) · [With stops](../results/sycamore_pilot_copy_fit.csv) · [Latest training inputs](../results/sycamore_pilot_copy_sources.csv)

## What do the guarantees cost?

Each question had 144 forecasts including both protections. Five solvers returned three sizes for a total of 259,200 [committed displays](../results/sycamore_pilot_views.csv). The 576 ordered settings produced 69,120 question paths with zero lost words. Of 17,280 independent paths, 9,949 lost words during at least one expansion. The optimizer established optimality for 17,136 of the 17,280 joint placement problems under their own rounded mass. For 144 the certificate left a gap, at most 0.0446 in summed predicted mass across the three allowances. The [paired procedure](../src/sycamore_pair.py) compares literal outcomes regardless of predicted optimality.

| Rule | Views across all allowances | Empty 48 | Empty 112 | Empty 224 | Omitted a wider cue |
|---|---:|---:|---:|---:|---:|
| Full recognized sentence | 129,600 | 418 | 12 | 0 | 0 |
| Original protected cues | 129,600 | 263 | 11 | 0 | 16,554 |

The 418 empty short views include 398 from the untrained controls and 20 from the fitted readers. Empty and impossible requests count as failures. Even with the answer key and unlimited search, full-sentence closure reduces feasible 48-word matches from 59 to 56 of 120. At 112 and 224 the [two feasibility counts](../results/sycamore_pilot_bounds.csv) agree at 80 and 83. These 259,200 views are correlated variants of 120 requests. An intact detected sentence can still lack the context for an exception or an antecedent.

## Cross-checks

The first pilot grade stopped at a shape mismatch in a new feasibility assertion. Selecting a metric and a boolean policy mask together in NumPy had moved the policy axis to the front. Extracting the metric before masking keeps the question axis first. A [regression test](../tests/test_sycamore_grade.py) now verifies that an impossible hit on an adjacent question is rejected. No grades were published before the fix. All display coordinates remained unchanged. The [repeated evaluation](../results/sycamore_pilot_record.csv) compared 24,214 distinct question and source-view combinations after local deduplication.

The historical ledger includes 22,099 settings and 1,731 distinct whole-book count vectors. Excluding four explicitly unprotected diagnostics and adding 480 new direct settings gives 22,575 primary comparisons. A duplicate count vector has the same weighted sum in every paired resample, so keeping its first occurrence preserves the maximum and the stable tie rule. An independent [test](../tests/test_sycamore_pair.py) retains comparisons that are tied in total but differ across books. Full development and evaluation remain separate.
