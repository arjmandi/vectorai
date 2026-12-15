# Fragment experiment, fixed controls

This local choice supplements the [granularity plan](FRAGMENTS.md). The exploratory hypotheses came after earlier complete-novel tests. At the time of writing, the writer was partway through *training* books, with no passage classifier for these inputs yet.

## What changes?

Keep the same 512 addresses in every primary comparison, ordered initially by the earlier mixture. Keep the same split by title. Train on all unambiguous fitting requests even if the answer is partly or entirely outside this list. Omit unaligned training items. Mark *only* reference positions inside the list. Use every positive, all of the first 48 positions, and a simple random sample of 64 from the other 464 slots per request. Inverse inclusion weights on sampled negatives give the full empirical loss in expectation for any fixed predictions. This does not imply equivalence of the trained models. Use 240 depth-six boosted trees with the same seed across controls.

| Arm | Inputs |
|---|---|
| old | Original 126 match and source features refitted under this sampling rule |
| start | Also allow the 19 topic features and 33 simple local statistics of ordered token responses |
| query, doc | Add only one kind of fragment to start |
| parts | Add both plus the interaction of clause and short-passage scores, through means and maxima |
| full | Additionally include the response, variance and integrated response of the finite-temperature field |
| start_small, start_large, start_both | Start with the conventional comparison features of either or both released cross-encoders on exactly the original first 32 |
| full_small, full_large, full_both | Same reviews with the full fragment design |
| parts_both | Both reviews and fragment groups, with the finite-temperature terms removed |

For each reviewer, add indicators of availability and the same six statistics as the existing direct comparison. Record missing values outside the 32. No credit for reusing a test label. The expensive reviewer outputs come from actual earlier runs. This isolates the *quality* of a read. Reusing these outputs cannot establish a speedup. Log proposal recall at 8, 16, 32, 64, 128, 256 and 512 for the previous mixture, the new simple fragment score and blends adding 0.25, 0.5 or 1 standardized fragment score. Changing these proposals requires repricing all later work.

## Decision and uncertainty

Choose separate development winners by complete recovery at eight (tie break by coverage then name) and by mean coverage over 1, 3, 5 and 8 (tie break by complete then name), within each of the no-review and unrestricted groups. Report all declared contrasts including every ablation. Compare with the validation leaders for each metric from the earlier path and review populations using the same evidence definition. Keep separate comparisons with full 400M, both reviewers, their raw scores, and the original ordered-path and direct readers. Differences in single-depth success and multiscale coverage are paired within title and averaged over books. Use 5,000 resampled books. Include a sensitivity resampling related titles together. Report four-source performance and the all-request sensitivity. Candidate recall and per-stage costs remain diagnostics.

Independently of that choice, generate four-way out-of-fold predictions on training books with start, full and full_both for a second, set-valued reader. Use the same book folds as the earlier topic predictors. The training-book topic features were themselves cross-fitted once. A training example's label can influence features of other training folds indirectly. This is stacking, with no outer development or test title involved. Fit controls without added fragment scores to identify which step helps. Lock any additional rules for the set reader before its own final scoring. No claim of external preregistration or family-wise significance.
