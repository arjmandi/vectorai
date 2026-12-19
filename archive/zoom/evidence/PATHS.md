# Can the order of the question help reconstruct its sources?

**A result for semantic zoom.** Giving the reader the ordered question responses improved the average fraction of evidence in views of 1, 3, 5 and 8 passages. On 19 complete novels the increase was **0.99 percentage points** versus a model trained with scrambled positions, with a paired 95% interval of +0.67 to +1.30. It also improved that measure by 0.63 points over the strongest validation-selected direct mixture (+0.20 to +1.02). The reader rarely recovered an entire four-source argument. A proof about navigating its scores cannot remove this retrieval failure.

**A result for computation.** Given the predicted responses, we can offer a reader one order that stays within half a point of the best *model utility* at every price of a passage. The measured planning time for 1,953 requests fell from 12.62 to **3.15 seconds** against the fastest equally certified fixed schedule. Checking at successively doubled intervals already achieved 3.36 seconds. These are additional planning times, after finding and representing the candidate passages.

## 1. Find the missing parts of the question

One question in the training books asks about Mrs. Bennet's reaction to Sir William Lucas and the later effect on two relationships. A paragraph answering just one part might rank poorly against the whole question. The proposal is to let different parts of a question point to different paragraphs, with no supplied clause boundaries or predetermined order of the sources.

A first pass over the full edition supplies the same 512 candidates as a simple hybrid search. For each of 32 query channels, store the best similarity to any token of each candidate. The channels come from a [late-interaction model](https://huggingface.co/answerdotai/answerai-colbert-small-v1). They include special tokens and may truncate a long question. They need not be individual concepts. Also provide 126 features such as word matches, dense similarity, passage length and indications that a phrase recurs in other likely sources. No model sees another reader's questions or the source labels at inference.

[Original plan](../PASSAGE_PATHS.md) · [Data contract](../VOLUME_TEST.md) · [Channel preparation](../src/path_inputs.py) · [Book-specific costs](../results/path_design_test.csv)

**Fitting.** Of 1,643 fitting requests, ten lacked alignment and 254 lacked at least one source inside the 512. The 1,379 remaining requests have 392, 388, 309 and 290 examples needing one through four sources. This selection favors recoverable cases. The new models all use the same fitting population. The evaluation retains out-of-pool cases as misses. The reader learns a distribution over how many passages might be needed. It does not get the actual number.

**How a path represents a question.** A segment pays one learned start weight and one positive factor for each channel it explains. The weight of an explanation is the product over its segments. A single explanation partitions the sequence and chooses one address per segment, possibly repeating an address. The model sums all possible explanations. For the training numerator it sums all choices of boundaries and all orders using each marked address once. For four segments there are more than 300 trillion possible paths per question with 512 proposals.

**Why this can run.** Put each candidate's segment weights into a triangular matrix indexed by start and end. Sum these matrices over a set of addresses and raise the sum to the fourth power. Its first-to-last entry includes every four-segment explanation contained in that set, since a matrix product sums over the internal boundaries. Repeat for the other counts, normalize and mix. For a fitted count the derivative of the log sum with respect to a log start weight counts expected appearances. Dividing by the segment count gives each address its expected share. The implementation uses products of vectors and small matrices. [Full derivation, §§94-96](../THEORY.md) · [Training](../src/path_learning.py) · [Native calculation](../native/passages.cpp) · [Exhaustive enumeration, permutation and gradient checks](../tests/test_passage_paths.py).

This is related to [semi-Markov segmentation](https://aclanthology.org/W06-1655/) and to [question decomposition](https://arxiv.org/abs/2603.21024). We evaluate the specified reader on the same book splits as the earlier local experiments. These outside papers are context. They were not timed in this comparison.

## 2. Which signal helps?

Choose the epoch of each neural reader on validation, primarily by complete coverage at 32 passages. All four have 4,487 parameters in the trainable response head. Separate models predict count or rank addresses with trees. The no-segmentation control pools channel evidence into a single score. A different control averages emissions across positions while keeping the segment-count model. The scrambled reader sees the same features with the 32 columns jointly permuted for each question. A separate ablation applies that change after fitting.

| Reader | Complete at 8 | Complete at 32 | All four at 32 | Mean fraction across four views | Complete at 1,024 words |
|---|---:|---:|---:|---:|---:|
| Original hybrid, untrained proposals | 35.17% | 47.80% | 6.95% | 50.97% | See note |
| Earlier topic model | 38.67% | 49.52% | 7.94% | 54.87% | 40.25% |
| Earlier response model, permuted links | 38.41% | 50.65% | **10.27%** | 54.85% | 39.45% |
| Same new features, tree classifier | 38.11% | 49.98% | 9.26% | 54.41% | 39.20% |
| Neural, no segmentation | 38.86% | 49.52% | 7.69% | 54.83% | 39.28% |
| Neural, pooled positions | 37.84% | 50.04% | 8.76% | 54.75% | 39.51% |
| Neural, trained with shuffled positions | 37.58% | 50.27% | 9.18% | 54.75% | 39.14% |
| **Ordered path, expected segment share** | 38.79% | **50.73%** | 9.28% | **55.74%** | **40.44%** |
| Ordered path, inclusion probability | 38.76% | 50.71% | 9.63% | 55.66% | 40.32% |
| Ordered path, adaptive completion field | 38.51% | 50.57% | 9.12% | 55.29% | 39.49% |
| Validation choice, tree plus direct neural | **39.25%** | 50.56% | 8.91% | 55.12% | 39.94% |

[Selection](../output/paths_choice.json) · [Fitting cases](../results/path_training.csv) · [All validation models](../results/path_val.csv) · [All held-out choices](../results/path_test.csv) · [By book](../results/path_test_books.csv) · [Paired uncertainty](../results/path_test_diff.csv)

Each title has equal weight on the [1,861 eligible questions in 19 books](BOOKS.md). Four-source complete uses 480 questions. The word view allows each method to reorder its top 32 by its weight divided by source length. For the original hybrid the implementation uses descending rank as a placeholder positive weight. We omit that uncalibrated word result from the table. The meaningful earlier [word evaluation](../results/volume_limits_test.csv) uses the raw order. These comparisons are exploratory. Each interval describes one contrast resampling titles. It does not adjust for many variants or for using portions of this population to motivate new experiments.

- **Ordered information.** At eight, training with the ordered channels gained 1.21 points against retraining on shuffled channels [+0.21, +2.23]. At 32 the gain was 0.46 points [−0.51, +1.41]. The mean fraction gain persisted against direct neural pooling (+0.91 [+0.51, +1.29]), scrambling at inference only (+0.78 [+0.56, +1.01]) and the earlier permuted feature model (+0.89 [+0.49, +1.28]). Reversing the entire sequence makes exactly the same predictions under this model by reversing each path. The evidence supports *local adjacency*. Reading direction remains invisible to this formulation.
- **Whole arguments.** The ordered share gained 2.93 points [+1.72, +4.16] over the original hybrid at 32 and 1.21 [+0.10, +2.36] over the new single-score neural head. The difference versus the earlier response control was 0.08 [−1.03, +1.24]. Several controls benefited from seeing the same larger shortlist. The field improved on doing just one correction by 0.62 points [+0.18, +1.12], yet it scored 0.16 points *below* reading the initial expected shares [−0.57, +0.23]. The direct tree and neural mixture won validation by 0.05 points over the field. Its test difference from the field was only 0.01 points in the field's favor. A different mixture chosen after looking at the results could reach 51.10%. This is not a new selected result.
- **A missing source.** With the expected-share method, complete recovery at eight was 91.94% on one-source questions, 48.92% on two, 10.76% on three and 2.01% on four. At 32 it was 96.44%, 69.60%, 26.64% and 9.28% respectively. The 512-candidate ceiling for four is 66.76%. This leaves substantial headroom. It is unsafe to call a view complete just because most channels received a high score.
- **Sensitivity to edition.** The ordered share reached 50.73% at 32 in the main analysis, 52.01% with strict text matches, 50.61% with the corrected title, and 47.50% under the original 1,953 denominator counting the incompatible title and missing items as failures. Across passages separated by at least 10,000 words, complete recovery at 32 was 29.16%.

## 3. The value of pooling the passages that belong together

Let a reading price apply to each passage or each word. The difference between the probability of complete coverage and the price of reading the chosen set is one possible utility. Distributing the mass of each explanation among its own locations gives an upper bound on this utility for any displayed set. The model orders passages by allocated credit per unit cost. It moves some of this credit to make the bound tighter. The equilibrium of a convex gradient flow supplies a solution for every price. A direct optimization with a stopping test can reach sufficient accuracy before equilibrium.

**The failure.** The original test compared each prefix with its allocation. A very short-lived intermediate view can have a large apparent deficit. Four equally likely addresses with four independent draws give an example. At two addresses the model credit is half, yet only one in 16 paths is complete. There is a gap of 43.75 points even though a reader choosing by price would optimally open all four or none. After 24 updates the original half-point criterion still left 220 validation requests and 569 held-out requests without a proof at per-passage prices.

**The repair.** At every price, choose the best prefix available in the one proposed order. Some prices now reveal several passages at once. The top boundary of the attainable cost and value points has a descending sequence of slopes. Its vertices are real prefixes. The biggest vertical separation between this boundary and the plot of cumulative credit is exactly the largest difference between the upper and lower bounds over *all* prices. It bounds possible improvement even by a different set, including one outside our order but within our 512 candidates. Each update checks it in linear time after a prefix calculation. [Proof and four-address example, §96](../THEORY.md) · [New protocol](../PATH_PRICES.md) · [Tests against all subsets](../tests/test_path_certificate.py).

**Scope.** The 0.005 tolerance means at most one half of a percentage point of *predicted priced utility*, with floating-point calculations. It cannot certify the true content, a hard limit splitting a block, numerical exactness of all model weights or sources absent from the 512. The language results in §2 use a fixed number of passages and the earlier correction schedule. They do not inherit this price guarantee.

| Policy over 1,953 questions | Seconds, per passage pricing | Uncertified | Seconds, per word pricing | Uncertified |
|---|---:|---:|---:|---:|
| Initial credit, no certificate | 1.04 | 1,953 | 1.04 | 1,953 |
| One update and check | 2.46 | 766 | 2.48 | 881 |
| Fixed check only at last update | 13.36 | 0 | 12.35 | 0 |
| Fixed, retain the best earlier check | 12.62 | 0 | 10.69 | 0 |
| Check after one, then do fixed work if needed | 6.81 | 0 | 7.05 | 0 |
| Check at successively doubled depths | 3.36 | 0 | 3.60 | 0 |
| Check every update, stop when ready | **3.15** | **0** | **3.47** | **0** |

[Residuals by depth](../results/envelope_test_24_fixed.csv) · [Adaptive residuals](../results/envelope_test_24.csv) · [Timings](../results/path_clock_test.csv) · [Independent timed blocks](../results/path_clock_test_blocks.csv) · [Ratios](../results/path_clock_test_diff.csv)

The fixed methods can use the held-out residuals to find the first sufficient maximum number of rounds for each contract. They need respectively 13 and 12 updates for the passage policy, 12 and 10 for word prices. Counts can be smaller if the numerical optimization itself terminates. The adaptive policy used 1.79 and 2.02 on average, with 95th percentiles four and five. There were 1,187 and 1,072 cases certified after just one update. No input was certified at initialization.

With interleaved calls the gain over the faster certified fixed method was **4.01×** [3.91, 4.11] for a price per passage and **3.08×** [2.85, 3.29] for a price per word. Against the simple doubling rule it was **1.07×** [1.05, 1.08] and **1.04×** [0.98, 1.08]. The paired intervals group two overlapping editions. Each call charged construction of the path matrices from the fitted inputs. The earlier mixed retrieval, channel preparation, neural and count prediction, text rendering and system startup are outside this planner timer. On the same held-out panel after full retrieval, [design construction](../results/path_design_test.csv) took 17.66 seconds and produced 384 MB of temporary features. The [path network](../results/path_test_time.csv) added 0.64 seconds. These measurements do not support a fourfold end-to-end speed claim.

### Can the bound be tightened again?

At 0.001 the first 24 rounds left 20 and 16 requests open. Extending to 128 left [one failure in each group](../results/envelope_test_tail.csv). After observing that outcome, we tested a separate [projection repair](../PATH_PROJECT.md) on **every** case that failed at 24. It solves a least-squares problem on the affine hull of the credit allocations, moves toward the optimum until one mixture weight would become negative, deletes that allocation and repeats. Every retained mixture is an admissible upper bound. This uses a [classical minimum-norm method](https://arxiv.org/abs/1411.0095).

The repaired procedure [met the 0.001 criterion on all 1,953 cases for both prices](../results/envelope_test_project.csv). The largest restart took 28 and 27 updates respectively. Restart time totaled 0.10 and 0.09 seconds on these subsets. Two simpler modifications increasing the number of transfers per step also resolved every case. The repair is exploratory. The earlier half-point timings are unchanged. [Code](../src/path_project.py) · [All repaired cases](../results/envelope_test_project_items.csv) · [Small exact comparisons](../tests/test_path_project.py).
