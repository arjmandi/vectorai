# Can a denser field recover better summaries?

**Yes in a controlled reading experiment.** On 124 additional papers from 2025, the same learned reader gained **0.89 ROUGE-L points** when given 32 alignment slots in place of one. Its independent embedding score also rose. Most of the gain was already available at eight slots. A stronger competing reader using predetermined partitions essentially tied our strongest full reader. Improving the modeled relation matters much more at this point than adding samples.

[Initial question](../ALIGNMENT.md) · [Inventory amendment before scoring](../ALIGNMENT-INVENTORY.md) · [Training](../ALIGNMENT-FIT.md) · [Candidate graph](../ALIGNMENT-GRAPH.md) · [Selection](../ALIGNMENT-SELECTION.md) · [Solver](../ALIGNMENT-COST.md) · [Deferred projections](../ALIGNMENT-DICTIONARY.md) · [Proofs, §§135–141](../THEORY.md)

## 1. What is the field?

Imagine that the first two selected sentences tell us what a paper did. Do they repeat the same point or supply successive parts of an explanation? On training papers the reference wording is known. A sentence has a response to each interval of that wording, the length of their longest shared ordered sequence of words. A mixed difference measures where a new match becomes possible as the interval moves. Its nonnegativity follows from the crossing of two optimal alignment paths. This uses the semi-local LCS structure studied by [Tiskin](https://arxiv.org/abs/0707.3619).

The model learns these differences on 60,601 source units from 1,263 calibration papers. At test time it uses the source, title and frozen sentence and word models. It must estimate the reference's length, expected number of matches and position distribution. A nonnegative mixture of 32 templates represents each surface. Summing its differences recovers the predicted interval values. Joining two units takes the largest sum over **one shared split**, which prevents both units from claiming the same portion of a reference. A sequence of such joins scores a proposed reading. No reference words are recovered by this operation. The displayed words come from the source.

Three quantities can be varied independently.

| Variable | What it changes | What it leaves fixed |
|---|---|---|
| Number of alignment slots | Locations where adjacent sentences can divide the estimated target | Model, target length estimate, available text and user word limit |
| User word limit | Which source passages can be displayed | Sentence addresses and previously admitted words on a locked reading |
| Number of templates and the training signal | The information that the predicted field can retain | The numerical solver can still use the same grid |

The 48-, 112- and 224-word tasks target a short description, a contribution summary and an abstract. These are three related purposes. Scores are ROUGE-L F1 on a 0–100 scale, then the equal-weight mean. A source-order extract can be awkward in any of these roles. The main whole-unit variants used complete candidate sentences at all three scales. The editor from [the earlier study](LADDER.md) can retain smaller excerpts.

**Separation.** The 384 development papers select candidate and calibration methods. The final calibration uses their targets in four whole-paper folds and is then refitted. We excluded all 34 earlier sets by ID, title and body fingerprint. A screen for remaining bodies produced only 124 primary and 39 transfer papers. A further 2,139 papers from supplementary strata were committed before any score was read. They include earlier years and have a different mix of venues. These are distinct papers in the same research program. Each table reports its own population. Intervals use 5,000 paired paper resamples, without simultaneous adjustment over the [102 reported readers](../results/alignment_test_summary.csv).

## 2. Vary only the resolution

| Slots | Short | Contributions | Abstract | Mean |
|---:|---:|---:|---:|---:|
| 1 | 29.69 | 33.30 | 23.79 | 28.92 |
| 2 | 29.30 | 35.10 | 23.91 | 29.43 |
| 4 | 29.25 | 35.61 | 24.21 | 29.69 |
| 8 | 29.13 | 35.80 | 24.31 | 29.75 |
| 16 | 29.13 | 35.88 | 24.46 | 29.82 |
| 32 | 29.13 | 35.87 | 24.44 | 29.81 |

[Primary and replication scores](../results/alignment_test_summary.csv) · [Paired contrasts](../results/alignment_test_summary_diff.csv) · [Independent embedding contrasts](../results/alignment_cosine_summary_diff.csv)

| Test | 32 minus 1, points [95% interval] | 32 minus 8 | 32 minus 16 | Embedding cosine change at 32 vs 1 |
|---|---:|---:|---:|---:|
| Primary 124 | +0.89 [+0.22, +1.55] | +0.068 | −0.011 | +0.00887 [+0.00368, +0.01424] |
| Transfer 39 | +1.44 [+0.53, +2.50] | −0.088 | −0.200 | +0.01063 [+0.00273, +0.02187] |
| Supplementary 2,139 | +0.80 [+0.67, +0.93] | +0.041 | +0.015 | +0.00498 [+0.00368, +0.00629] |

The short description on the primary set *lost* 0.55 points. The longer contributions view supplied most of the average gain. A finer grid is guaranteed to improve or preserve the *optimized inner score* on a fixed surface, not the actual quality of the winning text. The 32-slot reader also beat the reversed field by 1.51 points [+0.85, +2.17] and a mismatched field by 0.40 [−0.18, +0.92] on the primary set. The reversed comparison on the extra papers favored correct order by 0.96 points for lexical overlap but favored reversal by 0.00192 for cosine. The two measures are sensitive to different things.

## 3. What accounts for the remaining error?

Freeze the candidate graph and use the actual reference text **only in a diagnostic**. Find the best nested path with true integer alignment. Then restrict the reference splits to slots and reevaluate the winner with true integer overlap. This separates imperfect split placement from mistaken predictions about the target.

| Primary, 27,820 proposed views | 1 slot | 8 slots | 32 slots |
|---|---:|---:|---:|
| Mean scoring loss due to restricting true cuts | 10.16 | 1.81 | 0.41 |
| Mean absolute learned-score error against exact overlap | 12.91 | 8.48 | 8.34 |
| Actual score of the best path under the true restricted cuts | 33.87 | 36.27 | 36.53 |
| Loss to exact selection on the same graph | 2.72 | 0.32 | 0.06 |

The best exact path scored 36.59. On the supplementary data the choice loss due to 32 slots was 0.048 points. The independent 32-slot reader still scored 27.69 against a 33.95 menu optimum there. Changing only the numerical resolution of an accurate scorer has little room left. We cannot infer how changing the grid of a biased predictor would change its decisions from this oracle calculation alone. See the [complete grid audit](../results/alignment_test_summary_grid.csv) and [coverage of the candidate set](../results/alignment_test_summary_cases.csv).

**The reader also loses information before this stage.** On the primary papers 48 selected sentences per paper on average covered 44.5% of the abstract's reference tokens under the study's recall diagnostic. Using the full screened inventory would raise that figure to 57.9%. No reordering of the offered items can introduce a word outside them. A reference word that is present may still be unusable in a short complete sentence.

## 4. Give a direct competitor the same opportunity

| Primary reading | Mean | What differs |
|---|---:|---|
| Earlier local reader | 30.28 | Whole sentences |
| Estimator with scalar signals | 31.06 | No interval shape in this final regression |
| Best direct reader | **31.17** | Also sees the same field at fixed splits based on length, estimates or unit count |
| Selected combined reader | 31.15 | Learns weights on several grids, states and fixed cuts |
| Permit independent rewrites | 31.99 | Drops 47.90 earlier words on average over the two changes |
| Earlier protected editor | 32.85 | Uses excerpts, 18.61 partial-sentence observations on average |
| Direct excerpt editor | 33.19 | Stronger competing point estimate |
| Best source-order choice with references | 36.59 | Retrospective restricted-menu bound |
| Best independent choice with references | 38.75 | Permits replacement, same menu |

The combined reader gained **0.87 points** [+0.11, +1.59] on the old whole-sentence baseline. The difference from the best direct reader was **−0.013 points** [−0.339, +0.333] and 90 of 124 paper scores tied. On the 2,139 further papers this difference was −0.013 [−0.069, +0.041]. The combined reader exceeded the scalar regression by +0.108 [+0.019, +0.198] there, but all readers here share candidate generation. The stronger fixed-split control removes the evidence for an additional gain from solving the internal maximization. Scores fell 1.70 points [−2.45, −0.95] versus protected editing. The cosine comparison also favored the editor by 0.02046 [0.01306, 0.02863].

The [builder](../experiments/alignment_graph.py) uses several scoring methods to generate the same choices. An auxiliary direct readout of that same menu can benefit from features and search used earlier by other methods. Only frozen, pooled evaluations support the narrow comparisons here. Absolute attribution would require rebuilding and timing completely separate proposal pipelines.

## 5. Can the field spend less work without changing a choice?

Over the 2,302 test papers, the graph had 110,494 units and 7,377,016 legal paths. Share calculations across choices that begin alike. Next predict bounds on the effect of every unresolved numerical grid. A single random shift of all cuts preserves the order of every valid partition, yielding an interpolation error certificate. Precompute this error for each learned dictionary element and carry it through the positive mixture. Maximize the adverse advantage of any competing path, cancelling shared choices. Spend the remaining fine computations only where this procedure cannot rule out a winner.

The first version computed interpolation residuals for each new paper. [That method](../results/alignment_clock_test_summary.csv) reduced the combined model to 21.3% of final-grid visits but took 4.74 seconds against 3.36 with shared prefixes. Its competitor was faster. Moving those checks into the shared dictionary reversed the result in a new matched run.

| Second run, same decisions | Dense | Shared prefixes | Deferred | Deferred speed vs shared [95% interval] | Including coefficient setup |
|---|---:|---:|---:|---:|---:|
| Standalone 32 slots | 0.993 s | 0.689 s | 0.419 s | 1.64× [1.62, 1.66] | 1.26× |
| Combined reader | 6.236 s | 4.145 s | 2.562 s | **1.62× [1.61, 1.63]** | **1.42×** |

[Measurements and work counts](../results/alignment_defer_test_summary.csv) · [Choice of coarse grid](../output/alignment-defer.json) · [Implementation](../native/alignment_basis.cpp)

The combined reader needed 9.85% of complete fine evaluations and 51.5% of projected cells. All selections matched. The guarantee in the proof is for real arithmetic. The experiments also used a comparison margin and checked the selected addresses. Only this selector is timed. In the [separate inventory run](../results/alignment_graph_test.csv), graph building already took 146.14 seconds, computing state scores another 76.98 seconds and evaluating the large experimental menu of field variants 55.82 seconds. Even **if** just the first two costs carried over unchanged, saving 1.58 seconds on top would reduce the illustrative total by only 0.69%. That is arithmetic on separate measurements, not an observed end-to-end speedup. Candidate generation is the next computational bottleneck. Target estimation and cue preservation are the next quality bottlenecks.
