# Can attention forecast the effect of hiding a sentence?

[Intervention](OCCLUSION.md) · [Local calculation](THEORY.md#390-what-removing-a-sentence-does-to-attention) · [Purchasing rule](THEORY.md#391-which-changes-deserve-an-exact-re-read) · [Initial article reader](evidence/EDGES.md)

**15 December 2026.** The previous claim grades on these articles are known. Withholding responses on test have not been computed. On the first 100 development articles, out-of-fold predictions with half the eligible interventions re-read reached 89.72 flip F1 for the proposed field versus 89.63 for the final attention control. The plain copy reached 96.30 F1 on the resulting claim set despite zero recall of changes. In a separate diagnostic on 300 development articles, even a perfect allocation of half the exact reads to fix copies could recover only 92.05% of the flips. These grades motivated reporting the attainable limits alongside the observed outcomes. The full development checks and fit are pending. No new model selection after this plan.

## Before the reader sees the altered article

Generate the original margins for all 96 properties of every directed pair of distinct supplied entities. A surviving triple is proposed for estimation only if its original margin exceeds −7. The original decision is positive exactly above −0.5. Always count new positives that would arise outside the proposals. There is no positive contribution to recall for a triple that vanishes simply because an entity loses its last mention. The reference recalculates the entire original network for each eligible omission and reuses the initial absolute position embeddings. Check compacting against full-length masking independently.

The estimators below see the original article and the identity of the omitted sentence. They cannot see its new response. On development, hold out whole articles by the same five title hashes as the first relation study. The final fits use all development articles. Use the same binary loss for a flip with 180 CatBoost trees, depth 6, rate 0.1, L2 regularization 4, seed 41376. There is no fit to test results. No human evidence labels enter the fit.

| Method | Observations beyond the original margin |
|---|---|
| Margin | No fit. Logistic of negative distance from the cutoff. |
| Plain | Competing scores, relation, document and mention positions, supplied types, remaining and lost aliases, co-occurrence and size. |
| Focus | Plain plus the original pair's pooled attention mass on the sentence, including peak and relative values. |
| Mass | Focus plus the mean and largest attention masses by entity in layers 1–4, 5–8, 9–12 and 12. |
| First | Mass plus the size of the first derivative of the affected value mixture. |
| Motion | Mass plus the size of the exact change at each frozen layer, replacing the first derivative. |
| Field | Motion plus the signed projection of that change onto the original value mixture. |
| Depth 0, 1, 3 or 6 | Focus plus the margin after conditioning the last attention or recomputing the last specified layers. An **extra** classifier evaluation on every eligible request is required. |

The first low-cost replay uses the final hidden vectors of the unaltered article. The zero-layer condition applies to the final readout. The all-layer field uses the original layer inputs at every depth. Neither one propagates a correction through the entire model. The two calculations have different costs and can disagree. A replay variant may also retain any newly predicted positive outside the proposal list from its paid head. Record raw replay grades without the estimator. In a separate faster implementation select only proposed pairs and classifier rows. It cannot supply outside predictions. Check its numerical and decision differences and include its actual output quality if timed.

## Purchasing and outcomes

Run all ten fits and the margin rule at **0, 25, 50 and 75%** of eligible full calls, rounding down. Rank by the benefit of a re-read for the ratio of predicted counts. A call replaces the entire response, including surprises outside the proposal range. One comparison copies the original unless purchased and ranks by the sum of predicted flip probabilities. A second chooses calls by expected Hamming errors and predicts a flip at probability above one half. Also price calls by estimated multiply-accumulates, with a fractional upper estimate followed by a whole-call selection. This excludes the common initial write. Layer replays used to forecast a purchase are charged in addition to the purchase and cannot be reused as the start of a full re-read.

Use all 500 test articles. The primary metric is micro F1 of **changes**. Report recall, precision, false changes, missed changes, new and lost claims separately, accuracy of complete responses both overall and conditional on any change, and micro F1 of the resulting claim sets. At a fixed initial prediction, measure what a privileged allocator could fix using exact labels. Give both the attainable recall ceiling and the best micro F1 with that number of full reads. Include a random, query-independent allocation in expectation. Extra comparisons at intermediate prices are descriptive. No advantage is claimed unless compared with the equally informed direct alternative at a comparable cost. Seek at least 95% recall and 95% precision at no more than half the intervention count. Measure aggregate service time separately before making any twofold claim. An estimate of compute does not measure either cost or delay.

### Twelve planned contrasts

Unless specified, compare flip F1 with the ratio rule and half the call count. Report differences in percentage points with two-sided 95% paired article bootstrap intervals and a second set of intervals adjusted for twelve comparisons. Use 20,000 draws and seed 41377. Resample the final decisions of a **fixed** queue. This quantifies variation in the articles scored, conditional on the global thresholds and purchases. Do not refit, retune or reallocate within a resample. The individual resampled workloads therefore vary.

1. Field vs margin.
2. Field vs plain.
3. Field vs focus.
4. Field vs mass.
5. Field vs field choosing calls to fix copies.
6. Field vs field minimizing simple flip errors.
7. Motion vs first, no full calls.
8. Field vs mass, no full calls.
9. Depth zero vs field, including the additional work in interpretation.
10. Field vs focus, each allocated half the estimated multiply-accumulates for intervention calls.
11. Field vs pair attention on the independent human check below.
12. Absolute full margin change vs pair attention on the same human check, as a diagnostic.

### Distinguish model dependence from human support

Start from original positive claims that are true under the supplied test relationship labels and have a nonempty annotated evidence set. Rank only eligible omissions where both entities survive, one scoring decision per triple. Require at least one such annotated sentence and one other eligible sentence. Report how many claims this excludes and why. Give credit at rank one for **any** of the annotated sentences. Break ties in original sentence order. Include original mention and position heuristics, pooled focus, learned probability, predicted replay motion and the actually measured absolute score change. Report top three and reciprocal rank as diagnostics. Omitted annotations can include supporting information, so a miss is a disagreement with this partial reference. No direct comparison with published all-document evidence F1 follows. The causal intervention is on model inputs alone.

## Work and replication

Seal the article-level development fits and this plan before new test interventions. For service measurements, keep fresh question-specific work separate from the common initial read. Reuse an original document's neural states only within that document. Report gross and incremental cost, retained memory, construction, estimation, reading and output. For all methods count the complete surviving claim set. Full calls must be independent of hidden test outputs at decision time. Check exact replay addresses and model outputs, including floating-point differences at decision boundaries.
