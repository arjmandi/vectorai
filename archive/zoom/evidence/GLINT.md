# Can we save time by recognizing fewer words first?

**For locating a chapter, yes.** Read the description once. Temporarily ignore words common to most chapters. Restore every word for a full calculation if the reader remains uncertain. This procedure used **41.12%** of the input and took **28.25 ms** across 949 requests with the books open. The complete model took **61.01 ms**. The resulting 2.16× ratio clears the local target. The fastest other reader meeting the accuracy test took **32.41 ms**, giving a much smaller **1.15×** advantage. These are familiar descriptions from 15 books.

[Plan](../GLINT.md) · [Earlier profile](GLIDE-FAST.md) · [What the equation remembers](GLIMPSE.md) · [Proof and cost calculation](../THEORY.md#782-the-signed-information-lost-by-an-early-vocabulary-projection) · [Rebuild](../REPRODUCE.md#it-vary-the-vocabulary-while-reading-a-description)

## A concrete rule for new descriptions

The title is known. A description might mention a garden, a letter and a train. The first reader considers only terms that have at least one use outside the stop list and occur in at most three quarters of that book's chapters. It adds the locations of each new clue and computes a signed area that depends on which clues came first. The fitted weights come from the earlier model. The same reader can continue the path as more words arrive.

1. Take the first 48 words. If a chapter leads the next by at least 3 in model score, return it.
2. Otherwise read to 96 words and require a lead of 2. Then read to 192 and require a lead of 1.
3. If the end arrives at or before any check, the complete predictor takes precedence. If no check succeeds, read the rest. In both situations run the full model on every known term in the order it arrived. Previous spellings are already converted to identifiers. Every repeated chapter match is charged.

A skipped common word may belong between two other clues. Appending it to the end would change the signed interactions. A [bound on the change](../THEORY.md#782-the-signed-information-lost-by-an-early-vocabulary-projection) explains why a partial score cannot in general certify the final choice. We measured the errors. We give no per-question guarantee.

We compared five kinds of predictor, six vocabulary choices and 20,736 settings for each combination on 1,312 validation descriptions from 19 books. The reader above was the least expensive predicted option under the quality and input rules. It also won the separate selection restricted to order with a filtered vocabulary. The [first recording](../GLINT-STEMS.md) stopped on the first validation title because source spellings mapping to the same stem need not share a stop-list indicator. We specified how to treat mixed spellings and reran from the beginning before choosing any policy. We had already seen earlier experiments on these test titles.

[Selection](../results/glint_val_menu.csv) · [Frozen choices](../output/glint-choice.json) · [Validation results](../results/glint_val_summary.csv)

## How well did it read?

| Measured service | Words | Correct | Accuracy by book | Warm time, ms |
|---|---:|---:|---:|---:|
| Full previous word index | 243,064 | 833 | 92.86% | 18.88 |
| Full order reader | 243,064 | **861** | 94.18% | 61.01 |
| Previous adaptive order reader | **86,899** | 856 | **94.70%** | 34.90 |
| Ignore only terms in over 95% of chapters first | 95,574 | 855 | 93.94% | 32.41 |
| **New provisional and full reader** | **99,940** | **858** | **94.12%** | **28.25** |

The reader stopped voluntarily on **675 requests**. Of 10 changes to the complete model's choice, six lost a correct answer, three fixed one and one switched between wrong chapters. The book-weighted change was **−0.062 percentage points [−0.586, +0.456]**. The required limits were at least −0.5 in the mean and −1 at the lower end. It passed both. Books have equal weight, chapters have equal weight within a book, and descriptions have equal weight within a chapter. The counts column uses individual first-index decisions.

At the same word allowance the best mixture across 190 fixed settings in hindsight achieved **90.08%**. The gain for choosing when to stop was **+4.05 points [+0.38, +7.82]**, using unrounded scores. The comparison recalculates the fixed competitor and the realized budget inside each of 10,000 paired title resamples. A fixed reader could use the complete model when it already had the whole input. This measures the value of dynamic allocation at equal word cost. It does not equate time per word.

[All 30 readers](../results/glint_test_summary.csv) · [Fixed settings](../results/glint_test_fixed.csv) · [By title](../results/glint_test_books.csv)

## Why it got faster despite reading more words

The previous adaptive model read 13,041 fewer words but checked the score gap 2,253 times and processed 3,049,764 matches between terms and chapters. The new reader made 1,585 checks. It visited 556,554 provisional matches and 1,473,415 during the full calculation on the 274 remaining requests. Together these were **27.29%** of the 7,439,793 full-model matches. The rule that restored all words without first filtering the vocabulary took 41.82 ms. This comparison includes differences in the chosen thresholds.

Seven shuffled rounds compared 35 services on one CPU thread. Ratios of full to new in the individual rounds ranged from 2.030 to 2.269. The book-resampled interval around the **2.160** ratio was **[1.851, 2.827]**. A different book mix may fall short. The lead against the fastest other qualifying reader was **1.147 [1.079, 1.197]**. Eligibility and the identity of that competitor were held fixed for this descriptive interval. The older word index was faster still but missed the accuracy target. Other GPU work was running on the machine.

All 33,215 method and request combinations reproduced the offline decisions, word consumption, stages, both sets of posting counts and number of checks. The largest confidence gap discrepancy was below $2.49\times10^{-14}$. The speed comparison includes parsing and matching a new string. Each service had one warm pass, a dictionary for individual spellings, and the same book already loaded. No complete answer or multi-word query was cached.

## What this still costs

For simplicity the prototype keeps two copies of the reader arrays. Across the 15 titles these arrays and vocabulary masks took 57.92 MB, before language dictionaries, transient state and source text. Constructing the services from open indexes cost 12.08 ms versus 7.05 ms for the full model. Adding those setup measurements to the median service times reduces **2.16× to 1.69×**. Against the previous adaptive reader the resulting times are 40.33 and 40.57 ms. With this fixed book mix and unchanged service rates, [the projected twofold crossover](../THEORY.md#784-when-a-ratio-can-pay-back-the-second-reader) against full order would require 3,597 requests. It excludes preparing the source index and loading the edition. We did not observe that number of distinct requests here.

This demonstrates a narrower type of adaptive resolution. A source-only rule reduces the vocabulary used for provisional matching. Reading more positions along the same numerical path cannot replace missing terms. Identifying a chapter also leaves open how well a reader could summarize or answer a question about it.

[All times](../results/glint_live_clock.csv) · [Setup](../results/glint_live_setup.csv) · [Rounds](../results/glint_live_costs.csv) · [Agreement checks](../results/glint_live_answers.csv) · [Serving code](../native/glint.cpp)
