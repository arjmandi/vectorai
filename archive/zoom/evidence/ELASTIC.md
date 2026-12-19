# Can seventeen statements share a word allowance?

**Yes. On 109 contracts, sharing words across statements produced 532 more fully supported views at one fewer displayed word.** The short setting accounted for 368 of the extra successes. The gain belongs to the change in reading contract. We could not distinguish the proposed scoring equation from a different adaptive rule with the same access to the text.

[Question](../ELASTIC.md) · [Frozen choices](../ELASTIC-FIT.md) · [Proof and numerical limits](../THEORY.md#302-a-word-budget-that-belongs-to-a-whole-document) · [Code](../src/elastic.py) · [Timing plan](../ELASTIC-LIVE.md)

## A concrete change

The fixed reader gives each statement up to 48 words. On a given document, perhaps a qualification ends at word 63. Under that limit the statement is impossible to cover in full, even if another answer uses 48 words and has no relevant text. Our planner computes the words actually displayed across the 17 separate answers. It may spend exactly that much in total, assigning up to 192 to one statement. At the two larger stops the old caps are 112 and 224 and the new individual ceilings 448 and 896. There is no transfer across documents. Every earlier quotation stays visible as the document expands. A repeated quote costs its full word count again in every other answer. This distinguishes the experiment from a [single shared page](SHARED.md).

We used the development-selected [second opinion](HINGE.md) with one sixteenth of the specialist windows. The scores of every individual marker are identical across display rules. Changing the word allocation cannot improve their binary evidence F1, which remains 75.57. The primary metric asks if the display contains **every** marked passage in full, given that the statement has evidence. It does not require the reader to believe the right thing. There are 1,047 such statements and 806 without a mark on these 109 documents.

| [Display](../results/elastic_levels.csv) | Short | Middle | Broad | Mean | Total words across three stops |
|---|---:|---:|---:|---:|---:|
| Fixed | 374 | 806 | 966 | 68.32% | 698,792 |
| Perfect locations under fixed caps | 422 | 889 | 1,029 | 74.50% | Ceiling |
| **Shared budget** | **742** | **940** | **996** | **85.26%** | **698,791** |
| Shared, alternate exponent 0.5 | 735 | 942 | 997 | 85.13% | 698,792 |
| Shared, keep one first excerpt | 668 | 936 | 996 | 82.78% | 698,786 |
| Perfect locations under shared caps | 932 | 1,043 | 1,047 | 96.21% | Ceiling |

For each ceiling, references enter after all policies are fixed. The shared ceiling buys the shortest feasible complete requirements in each document until the actual budget is exhausted. It can select each stop independently. These figures are unattainable controls with access to the key. Source order inside a delivered excerpt always matches the input.

## What changed in the short display?

The shared reader spent 80,757 words versus 80,758. It spent 15,821 of them on statements with no marked evidence, down from 36,128. Among mentioned statements, half received at most 60 words, and 90% at most 113. It gained 388 complete answers and lost 20. **371** of the gains were in cases that could not have fit under 48 words. On 104 of the 109 titles there were more complete answers, and one had fewer.

A high success rate can conceal an unfriendly experience. **135 mentioned statements got nothing** at the first stop. The original fixed reader left four blank. At the middle setting the new count fell to ten and at the broadest to zero. A version always keeping one of the first excerpts whenever the reference displayed one left only three true mentions blank at the first level. This cost 78 of the main method's 2,678 complete displays in all. An empty view indicates a deferred search. It does not prove that the document is silent.

Across levels there were 564 gains and 32 losses. Of 801 previously impossible views, 482 now had complete evidence. Coverage of the cases that did fit originally rose from 91.71% to 93.85%. Coverage on the 579 multi-span questions rose from 61.60% to 80.31%. Requiring every marked statement to have all its evidence with the correct local support or contradiction signs took the score from 63.74% to 79.47%. Getting all of the source words still leaves room for mistakes.

## How much is due to the equation?

The planner maximizes an estimate of the number of mentioned answers fully covered. A span's weight is the negative log probability that it can safely be omitted. Increasing the weight acquired in one answer changes that answer's probability of complete coverage nonlinearly. At one hard cap the best set for an individual answer is unchanged by an increasing transformation. When the statements compete for words **the transformation changes who is served**.

| [Budget-matched alternative](../results/elastic_scores.csv) | Mean complete | Difference in points favoring the primary | Paired interval |
|---|---:|---:|---:|
| Fixed caps | 68.32% | +16.94 | +15.31 to +18.63 |
| Assign positions by log weight per word | 84.24% | +1.02 | +0.52 to +1.55 |
| Maximize total expected marks | 84.34% | +0.92 | +0.44 to +1.44 |
| Maximize total log weight | 84.27% | +0.99 | +0.40 to +1.56 |
| Exponent 0.5, selected on development | 85.13% | +0.13 | −0.20 to +0.47 |
| Same model, simple rounding | 85.13% | +0.13 | −0.13 to +0.39 |

The two [primary comparisons](../results/elastic_effects.csv) versus the fixed caps and the [selected challenger](../results/elastic_choice.csv) use 97.5% intervals. Other rows are individual 95% intervals. Each resample preserves a group of up to four contracts that shared a specialist budget. On the full 123-document benchmark the mean rose from 67.85% to 85.02%. The remaining 14 documents rose from 64.30% to 83.22%. All figures are exploratory. We knew the earlier screen results before attempting this design.

**The scientific objective was only partly met.** The main method beats the direct log sum and predicted count. It gains seven short displays versus exponent 0.5, then loses two middle displays and one broad display against it. Its adjusted interval on the average spans zero. Giving each statement its own dynamic list of allowable widths and transferring words is the productive change. There is no established reason to insist on a particular exponent.

## Is the extra planning necessary?

For each statement the [native solver](../native/elastic.cpp) generates the best log-weight choice at every local budget, keeps efficient entries, then applies the transformation. At a linear price per word a fractional solution supplies an upper bound. A feasible integer assignment supplies a lower bound. If a local option loses more than this gap at the common price, it cannot occur even in a tying optimum. Complete the smaller problem by integer dynamic programming. For the returned schedules across all 123 documents this [bound](../results/elastic_work.csv) reduced 2,121,068 options to 81,326. We also verified the calculation by [complete enumeration](../tests/test_elastic.py) on smaller systems.

All three starting directions gave the same human coverage count in the main comparison. The sum of the predicted values of the best independently selected levels exceeded the nested schedule by just 0.00362 across the official set at the rounded precision. That tiny gap measures optimization under the working model. The gap to the true evidence ceiling is much larger. Improving the probability model and making the first displays safe for the people who use them take priority over solving the numerical problem more accurately.

## What did a complete service cost?

**The first reader took 39.19 seconds for all 123 contracts.** It already showed 84.75% of the required evidence sets in full on the less overlapping 109. Reviewing 800 specialist windows improved that coverage by 0.51 points and evidence F1 by 2.76 points. Which extra computation to buy depends on whether the reader needs quotations to inspect, or explicit decisions about the relevance of each quotation.

We [timed 11 readers and five display rules](../ELASTIC-LIVE.md) in randomized order within 31 groups. There were 1,705 group measurements of a complete reader and display combination. The five display timings for one reader share its first pass and its actual specialist charges. Each includes its own calculation of word budgets and JSON serialization of the three views. The supplied span boundaries and 17 statements per document are common inputs. There is no free-response decoder here.

| Same transferable display | CPU seconds, 123 | Evidence F1, 109 | Also require correct sign, 109 | Complete views, 109 | Evidence F1, 123 | Complete views, 123 |
|---|---:|---:|---:|---:|---:|---:|
| First pass | 39.19 | 72.81 | 68.93 | 84.75% | 73.96 | 84.40% |
| Review 393 windows | 88.36 | 74.68 | 70.59 | 84.78% | 75.79 | 84.48% |
| Fixed price, 800 | 135.82 | 75.57 | 71.39 | 85.26% | 76.54 | 85.02% |
| **Mixed objective, 800** | **139.15** | **75.57** | **71.39** | **85.26%** | **76.54** | **85.02%** |
| Mixed objective, 1,611 | 232.44 | 76.18 | 71.94 | 85.35% | 77.11 | 85.10% |
| Review all 13,004 | 1,596.18 | 76.45 | 72.20 | 85.83% | 77.26 | 85.61% |
| Laya Evidence v2, four at a time | 2,405.77 | 74.63 | 71.65 | 82.74% | 75.74 | 81.99% |
| Laya Evidence v2, all 17 together | 729.14 | 73.32 | 70.32 | 81.15% | 74.10 | 80.33% |

[Warm and cold costs](../results/elastic_live_time.csv) · [All 55 combinations and three partitions](../results/elastic_live_scores.csv) · [Stage charges](../results/elastic_live_groups.csv) · [Ratios](../results/elastic_live_ratios.csv) · [Differences](../results/elastic_live_diff.csv) · [Per-level budgets](../results/elastic_live_levels.csv)

The 800-window mixed reader spent 39.08 seconds on the first pass, 96.42 on the specialist, 0.37 allocating work and 1.18 calculating and serializing the views. The remainder went to setup per group and updating decisions. A fixed per-statement limit reduced total cost to 138.16 seconds, losing 532 complete views. The exponent 0.5 alternative took 139.16 seconds. Starting the model once adds 4.44 seconds to the mixed reader and 1.65 to Laya. The specialist used 406,714 real positions, padded to 409,600.

- Against the 17-statement Laya run, the mixed reader finished **5.24×** sooner by throughput [4.91, 5.58], or 5.09× with one start. It gained 2.25 evidence F1 points [1.05, 3.50] and 4.11 complete-view points [2.68, 5.48]. With signs required, the F1 difference of +1.08 points has an interval that includes zero.
- Against the stronger four-statement Laya run, the ratio was 17.29× [16.28, 18.27]. The mixed reader gained 2.52 complete-view points [1.23, 3.74] and 0.94 F1 points [−0.81, 2.61]. With signs required its F1 was 0.25 points lower. On the 14 documents similar to training, Laya's evidence F1 was 82.29 versus 82.14.
- Against the same local update with every specialist input, the ratio was **11.47×** [10.87, 12.04]. Evidence F1 fell 0.88 points [−1.39, −0.37]. Its interval extends beyond a one-point tolerance. Against the constant-price local rule it tied on both principal quality measures, with a time ratio of 0.98 [0.92, 1.03]. A cheaper direct competitor is essential to interpreting the large ratios.

Intervals are paired nominal 95% resamples of the groups, on one CPU under shared load. They do not model execution on another device or uncertainty from changing the trained reader. These are exploratory measurements on known questions and documents. The cheaper local methods also use trained models. Neither the 17-statement batching configuration nor the chosen display is claimed to be a published leaderboard protocol.

### Reliability checks

The [replay check](../results/elastic_live_parity.csv) shows zero changed acceptance decisions for all nine internal policies. The 800-window mixed policy reproduced every elastic view. At 393 windows, two purchase bits and 16 marker permissions changed, with no change in elastic views. Some other readers and renderers had different views near numerical ties. The two public configurations replicated their earlier ordered services exactly. Against the separately released arrays, 15 and 174 acceptance decisions differed. This is why the quality and time columns come from the same fresh requests. A check in the first report script assumed fixed word ceilings and rejected legitimately transferred words. The [correction](../CLARIFICATIONS.md) retains the original service receipts and verifies both the pooled budget and the larger individual ceiling.
