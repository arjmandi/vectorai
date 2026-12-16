# Can we keep one short message and expand it twice?

**Yes for exact quotations. We have no clear win for the differential equation on this task.** Across 1,044 previously unscored scientific papers, the new reader preserved every earlier word address, met all three budgets and improved mean ROUGE-L by 2.76 points over our earlier local method. Giving a direct comparator the same candidates and ideas left a difference of 0.07 points with an interval spanning zero. A second test explicitly varied the detail of supervision [inside the excerpts](SUBVIEW.md).

[Original question](../LADDER.md) · [Word model](../LADDER-WORDS.md) · [Path selection](../LADDER-SEARCH.md) · [Changes of state](../EDITS.md) · [Test rules](../LADDER-READOUT.md) · [Derivations 117–122](../THEORY.md#117-differentiate-an-ordered-comparison-with-a-reference)

## 1. What information became a differential equation?

We treat a writer's job as estimating which exact words would be useful for three different purposes. The manuscript can remain local. The writer makes an index of the sentences, computes word and title features, proposes possible excerpts, then selects a sequence. A request to change a finished view can use the stored word addresses.

**One field describes revealing a word.** Let $p_i$ be the chance of revealing word $i$ independently, and $G(p)$ the expected number of ordered matches to the training reference. Its derivative in coordinate $i$ is the expected difference in best matches when we show or hide that one word. The difference depends on what else is visible. Two copies of a word may replace each other, while two adjacent words can become useful together. Along any differentiable path,

$$
\frac{dG}{dt}=\sum_i \dot p_i\,\partial_i G(p).
$$

We taught a word predictor using these derivatives on training examples. The uniform path gives the attribution of a random order of arrivals, also called the Shapley value. Another path concentrates on the reader's likely choices. The [training calculation](../experiments/ladder_credit.py) makes 16 stratified draws. In a separate [numerical check](../results/ladder_integral.csv), using 1, 16 and 64 strata gave mean word errors 0.0538, 0.0189 and 0.0098 on the uniform path against **another estimate with 256 strata**. This measures a numerical error in assigning match credit. The [selected word method](../output/ladder-words.json) used attention features. These calculations are training labels, unavailable from the article alone at inference. See the [mathematical antecedents and exact local tests](../LADDER-GRADIENT.md).

**A second field describes changing a whole quotation.** Give each candidate a node and connect pairs of candidates that can be compared. A learned model predicts the score difference along each connection. Ideally these differences sum to zero around a loop. With inconsistent predictions a graph gradient flow minimizes the sum of weighted squared errors between predicted changes and differences of fitted node scores. A linear solve gives the equilibrium, up to a shared constant per connected component. Requiring each next view to contain every earlier word selects a path through these scored choices. The [actual choice](../output/edit-selection.json) combines direct scores with the weighted solution. The direct comparator combines the same ensemble with unprojected endpoint estimates. Their development settings differ. The comparison holding the weights fixed is separate.

[Training design](../EDIT-MODELS.md) · [Solver and controls](../EDIT-PATHS.md) · [Whole-state predictions](../results/edit_predict_audit.csv) · [Cycle residuals](../results/ladder_cycles.csv)

## 2. Compare the same articles, targets and budgets

The primary [1,044 records](../results/ladder_sources.csv) come from [SciZoom](https://huggingface.co/datasets/hanjang/SciZoom). There are 360 ICLR, 540 NeurIPS and 144 ICML papers from 2025, held apart from prior panels. Some fitting papers also date from 2025. The 176 additional EMNLP papers from 2023 are a transfer check. We used the title and article body at inference. Settings were chosen on 384 other papers. Both the word and change models had access to supervised training on this collection. The [original benchmark](https://arxiv.org/html/2603.16131v1) uses different settings and generated summaries.

| Reader | TLDR, 48 words | Contributions, 112 | Abstract, 224 | Mean | Earlier words dropped per paper |
|---|---:|---:|---:|---:|---:|
| Earlier local sentence reader | 28.32 | 37.75 | 23.83 | 29.97 | 0 |
| New word model | 29.24 | 41.56 | 25.62 | 32.14 | 0 |
| Keep detected negative sentences whole | 29.19 | 41.50 | 25.58 | 32.09 | 0 |
| Selected direct change model | **30.84** | 41.53 | 25.59 | 32.65 | 0 |
| **Selected projected mixture** | 30.81 | **41.69** | **25.67** | **32.72** | **0** |
| Same settings, can replace text | 30.78 | 42.60 | 26.09 | 33.16 | 44.14 |
| Best nested, with answer key | 40.28 | 43.22 | 26.69 | 36.73 | 0 |
| Best separate, with answer key | 41.21 | 45.25 | 28.25 | 38.24 | 37.60 |

All values except the final column are ROUGE-L F1 on a 0 to 100 scale. The best feasible results are restricted to the same candidate graph. The last column sums lost source word addresses across the two transitions. The 5,000 paired paper resamples give **individual** 95% intervals. They do not account for every exploratory comparison. [Scores](../results/ladder_test.csv) · [Differences](../results/ladder_test_diff.csv) · [Reading order](../results/ladder_order.csv)

- Over the old reader the selected mixture gained **2.76** points [2.49, 3.03] and improved at each level. Relative to the new word method it gained 0.59 [0.36, 0.82]. Reordering the quotes into source order as the display expands gained 1.23 [1.14, 1.33] versus appending new material at the end.
- Against the matched direct comparison the mean gained **0.07** [−0.04, 0.18] and the first level lost 0.03. On the transfer papers the mean difference was −0.17 [−0.51, 0.12]. Both fail the three-level test. With weights held fixed, the field alone beat a single update by 0.22 [0.08, 0.35] but lost 0.06 [−0.16, 0.04] against averaging. An [independent encoder](../results/ladder_independent_diff.csv) also gave essentially identical mean similarity to the two selected readers.
- Reference origin matters. For the middle score alone, the selected mixture reached 76.85 on 359 rule-validated targets and 23.26 on 685 generated targets. Averaging over a different mix can change the headline. With the new [919-paper panel](SUBVIEW.md) compare changes on the same articles.
- The [96-paper generator comparison](../LADDER-GENERATION.md) used Qwen3 4B Instruct 2507, four-bit, up to 16,384 tokens of source and independent generations. With the closer length instruction the [corrected mean](TRIANGLE.md) was 25.60 versus 32.68, a difference of 7.08 [5.07, 9.10]. On the short task alone the [difference was uncertain](../results/triangle_papers.csv). The [archived generation scores](../results/ladder_generator.csv) predate the correction. The generator can paraphrase. The supervised system can learn what the collection's references tend to copy. Word overlap alone cannot decide which answer is more accurate or helpful.

## 3. What the reader pays

The [word input calculation](../results/ladder_inputs_audit.csv) took 99.17 seconds on the primary papers. It selected 50,112 sentences with 1,208,898 words. [Candidate construction](../results/edit_build_audit.csv) recorded 114.28 seconds of setup and 12.10 seconds for features over 86,041 proposals and 617,119 compatible paths. These are separate stage measurements after earlier sentence preparation. They exclude training, some model calls and other processing.

The [cost experiment](../EDIT-COST.md) tests a separate, clipped correction rule. It recomputes only comparisons that are paid. Measured from common features ready through the selected three views on all 1,044 papers, these were the [actual costs](../results/edit_cost_test_summary.csv).

| Calculation | Edge predictions | Same plan as full | Seconds |
|---|---:|---:|---:|
| Center only | 0 | 686 | 5.38 |
| All corrections | 383,225 | 1,044 | **8.99** |
| Buy 32 at a time | 139,936 | 1,044 | 11.90 |
| Buy 128 at a time | 255,407 | 1,044 | 10.16 |
| One elimination pass | 355,360 | 1,044 | 9.21 |

In batches of 32 we saved 63.48% of comparisons and **spent 32% more time**. Selection, input preparation and small separate model calls explain the reversal. [Paired ratios](../results/edit_cost_test_diff.csv)

**Reading a finished plan.** The [three-level records](../src/reading_card.py) used 105,748 bytes across all primary papers plus the 38,705,227 bytes of normalized source. Compressed separately they used 90,934 and 13,280,049 bytes. The [local timing](../results/ladder_cards.csv) for reopening plans was about 85 ms and selecting all 3,132 views from open plans about 9 ms. Reading already materialized replies from memory was faster still. The plan allows cited access and exact recovery of the original spans. It does not reconstruct the source without the source.

**What we actually protect.** The selected plan used on average 15.76, 104.14 and 200.79 words. No marked negative sentence was cut. The broader list of possible cues still counted 1.35 omissions per paper summed over the three screens. Partial sentences and omitted context can change the interpretation. The later [protected intermediate screens](ROUTE.md) and [intact quotations](QUOTES.md) investigate that weakness.
