# Can a small detail bring a whole explanation into view?

**Best supported gain.** At a hard 1,024-word limit, the reviewed fragment reader found every marked paragraph 42.83% of the time, versus 41.64% for the strongest earlier policy on this panel. That is a gain of **1.19 percentage points** [0.45, 1.84]. It improved 15 titles, tied two and lost two. Dropping any one title leaves a gain of 1.07 to 1.41 points. The improvement combines finer source representations, a new ranker over 512 addresses and a word-aware display. Even the best result misses more than half of complete answers.

## 1. Sources at two scales

An investigator asks how two events are related. One phrase may point to a sentence that barely affects the average embedding of its paragraph. The writer now stores short groups at their original word positions. A read compares the whole question and up to eight clauses or windows to the parent paragraph and to the groups. No decomposition prompt is used. A single temperature changes the emphasis on the best matches. At zero, the response is a mean. Its derivative is the variance of the tilted scores. At large temperature it converges to a maximum. The integral measures the average response along this path. All of these functions have [direct evaluations and quantization bounds](../THEORY.md#107-a-local-field-inside-a-source-paragraph).

The returned unit remains a whole, addressable paragraph. The small groups influence *which* paragraphs appear. No generated prose earns a hit. We score recovery of annotated addresses, which is a prerequisite for some grounded answers, with no claim that a person or a generator would give the correct answer.

The [writer](../src/fragments.py) aimed for boundaries near 23 words, keeping the final shorter group. On 20 test volumes it produced 222,546 groups spanning **4,696,379 words in 92,372 paragraphs**, and 9,929 components from 1,953 requests. The extra bank took 88,497,780 bytes on disk. Building it took 900.73 s. Preparing the short query vectors took 37.10 s. No group or question fragment hit the truncation limit. These [stage measurements](../results/fragment_write.csv) omit the parent bank, training, scoring and presentation. They ran with other research jobs on the machine.

[Protocol](../FRAGMENTS.md) · [Ablations](../FRAGMENT-MODELS.md) · [Split and alignment](BOOKS.md) · [Earlier ordered paths](PATHS.md)

## 2. What changes when we keep the proposals fixed?

Use the same 512 proposals, 16 training novels and eight development titles in every primary comparison. Keep the primary 19-title panel with 1,861 requests, including misses outside these proposals. Average within title and weight titles equally. Intervals use 5,000 paired title resamples. The original source alignment issue, corrected 20-title sensitivity and the all-request denominator remain visible. These are repeated analyses of a shared evaluation panel. Intervals are descriptive and unadjusted for the family of experiments.

The original hybrid proposals contain all required evidence for 47.80% of questions at 32 and 84.09% at 512. Replacing them with a simple fragment score gives 36.27% and 76.15%. All three tested blends also lose at both depths. We retained the original proposals. Both the old and new reviewed methods have the actual released reviewers' outputs for the same first 32 paragraphs. Only the new trained readers can promote one of the other 480 into the first 32. Missing judgments are flagged.

| Reader | Complete at 8 | Complete at 32 | Mean fraction across 1, 3, 5, 8 | Words at 8 |
|---|---:|---:|---:|---:|
| Refit with local and topic features | 37.65% | 50.34% | 54.64% | 1,231 |
| Add groups, means and maxima | 38.41% | 51.26% | 55.30% | 1,249 |
| Add intermediate temperatures | 38.63% | 51.29% | 55.40% | 1,239 |
| Earlier ordered path | 38.79% | 50.73% | 55.74% | 1,112 |
| Earlier 400M reviewer with full features | 40.67% | 47.80% | 58.83% | 1,165 |
| Earlier two reviewers | 40.37% | 47.80% | 58.82% | 1,167 |
| Two reviewers and 512-way refit | 40.51% | 50.61% | 59.00% | 1,284 |
| **New complete-at-eight choice, 400M** | **40.74%** | **51.33%** | **59.26%** | **1,268** |
| **New coverage choice, two reviewers, means and maxima** | **40.60%** | **51.55%** | **59.46%** | **1,270** |

The unreviewed full representation gains 0.98 points [0.42, 1.54] at eight and 0.76 [0.50, 1.02] in multiscale coverage over the corresponding whole-paragraph refit. The additional temperature terms contribute 0.11 points [-0.05, 0.28] in coverage over simple means and maxima. Their advantage remains unresolved. Coverage also trails the earlier ordered path by 0.34 points [-0.76, 0.10].

The development choice for completion gains 0.07 points [-0.61, 0.75] at eight over the earlier 400M ranker. The coverage choice gains 3.75 points [2.89, 4.58] in complete recovery at 32 over the old two-reviewer family. Only 0.94 [0.11, 1.78] remains against the 512-way refit with both reviewers. This isolates the value of the fragments more closely. Coverage gains 0.46 [0.28, 0.65] on that same comparison. On 480 four-source requests, completion is still only 2.06% at eight and 9.63% at 32. A larger display at the same paragraph count also makes it important to charge words directly.

[Proposal recall](../results/fragment_test_recall.csv) · [Choices](../output/fragment-choice.json) · [Results](../results/fragment_test.csv) · [Paired contrasts and sensitivities](../results/fragment_test_diff.csv)

## 3. Same reading budget

The [word protocol](../COMPLETION-WORDS.md) was set after the unequal word counts on development titles. Charge each paragraph in full. Resolve a priority list by descending score with a length penalty, skipping paragraphs that no longer fit. Compare this with an exact 0/1 program maximizing the sum of predictions. An optimal additive list may miss a *joint* event. All rows here enforce 1,024 whitespace words and may recompute the display at a different cap. A strictly nested application needs the additional constraints studied in [continuous reveal](REVEAL.md).

| Rule | Complete | Evidence fraction | Mean words | Mean paragraphs |
|---|---:|---:|---:|---:|
| Earlier development choice for completion | 40.66% | 65.47% | 1,010 | 12.32 |
| Earlier choice for fraction, 400M | 41.64% | 66.32% | 1,013 | 11.27 |
| Local refit, no reviews, fill at unit temperature | 39.61% | 64.29% | 1,022 | 15.63 |
| Full fragments, no reviews, same fill | 41.01% | 65.29% | 1,022 | 16.14 |
| Earlier two reviewers, additive optimum | 41.17% | 66.11% | 1,016 | 12.26 |
| New 400M, additive optimum | 42.47% | 67.45% | 1,023 | 15.01 |
| **New 400M, completion choice** | **42.83%** | **67.57%** | **1,022** | **16.78** |
| New 400M, fraction choice | 42.83% | 67.55% | 1,022 | 16.45 |

Relative to the earlier completion choice, the gain is 2.17 points [1.56, 2.78]. The stronger earlier comparator in this panel happened to be the one selected on development evidence fraction. In that further contrast the new completion choice gains 1.19 points in completion and 1.25 [0.66, 1.76] in fraction. It uses 8.94 additional words and 5.50 more paragraphs on average. A reader who pays a switching cost per excerpt could prefer a different trade. A post hoc two-reviewer choice reaches 43.18% and 67.99%, excluded from the headline comparison.

| Word limit | Earlier 400M complete | New complete | Paired gain in points |
|---|---:|---:|---:|
| 512, exploratory | 35.84% | 36.73% | +0.88 [0.09, 1.91] |
| **1,024** | **41.64%** | **42.83%** | **+1.19 [0.45, 1.84]** |
| 1,536, exploratory | 43.96% | 46.05% | +2.09 [0.75, 3.50] |

On four-source questions at 1,024 words, coverage rises from 41.70% to 43.60% (+1.91 [0.75, 3.14]), but completion moves from 3.59% to 3.11% (-0.48 [-3.21, 1.22]). Finding another passage and finishing a chain are distinct targets.

[Chosen rules](../output/completion-words.json) · [All word-limited results](../results/completion_words_test.csv) · [Direct comparisons](../results/completion_words_test_diff.csv) · [Additional contrasts and leave-one-title-out checks](../results/completion_words_extra.csv)

## 4. What can safely be skipped?

For the additive objective, compare each item's distance from the fractional cutoff with the gap between a feasible display and a linear upper bound. An item beyond this gap has the same decision in every optimum. [The proof](../THEORY.md#110-a-fair-comparison-under-a-word-limit) yields a smaller exact program. The mean number of states processed fell from 465,942 to 15,714. For 1,953 direct-score decisions this took **0.102 s instead of 0.591 s**, a 5.79× ratio [5.42, 6.09], with identical selections. For expected share, one selection differed at equal measured objective. This comparison starts after inference. The selected fill rule does not require the exact program. Crediting it with the program's speedup would double count a saving it never incurred.

[Clock](../results/completion_clock_test.csv) · [Joint probabilities](BALANCE.md) · [Purchasing costly judgments](BIDS.md) · [Reproduction, Q to R](../REPRODUCE.md)
