# Can a reader learn the subject of the next question?

**The online history gained ten complete answers and lost sixteen relative to the original 64-check reader.** The more revealing result came from giving the answer key to an evaluator. Even with perfect knowledge of the subject and a free choice of how to split the budget, the reader could cover at most 32 of 250 feasible four-source questions if it kept the old order within each group. To recover the rest, it must distinguish passages about the **same** subject.

[Question](../SUBJECTS.md) · [Training](../SUBJECTS-FIT.md) · [Online protocol](../SUBJECTS-HISTORY.md) · [Mathematics §§459–464](../THEORY.md#459-what-a-small-history-can-remember) · [Selection](../results/subjects_selected.csv) · [Outcomes](../results/subjects_test_outcomes.csv) · [Uncertainty](../results/subjects_test_paired.csv) · [Oracle](../results/subjects_oracle.csv)

## Why try it?

[Gupta et al., §3](https://aclanthology.org/2025.emnlp-main.1328.pdf#page=3) describe how the source collection was built. In 428 of 428 four-source training questions, the generator's first keyword could be found as a case-insensitive substring in all four supplied passages. A substring can occur inside an unrelated word. A single question may also omit the name that ties the four paragraphs together. Earlier questions from that book could help identify it.

The raw writer forms a 320-term dictionary for each book. For each new query a tree model predicts an initial distribution on that dictionary. One version uses names and simple statistics. Another estimates which terms occur in every relevant passage. The main version estimates the hidden first keyword from names and proposal features. The [training data](../results/subjects_training.csv) contain 1,643 questions from 16 editions. The generators' first terms were in the dictionaries in 1,566 cases. The models share one [sampling frame](../SUBJECTS-SAMPLE.md) that includes the union of positive examples. Training keywords therefore affect which observations are used even for the common-term control.

The online reader posits a set of five active subjects. The numerical state needs only 320 strengths for a family of over **27 billion possible sets**. At eight bytes per strength that is 2,560 bytes per stream. The book dictionary, text, match tables, classifiers, query processing and temporary arrays have separate costs. After making each prediction it updates the distribution of sets from the observed question alone and projects it back onto that small family. The projection preserves next-step inclusion probabilities. It can discard higher-order relationships. [Equations and convergence](../THEORY.md#461-the-gradient-flow-for-a-projection)

We reset before each edition and gave no feedback about the right answer. Our study includes 1,953 requests in their usual question-hash order and three additional orders. These are artificial streams of independently constructed questions. They neither measure an individual's interests nor assume an order chosen by a human. All predictions, including the first five suggested keywords, were [sealed](../SUBJECTS-ORDERS.sha256) before this study read held-out keywords or graded the new displays. The same titles were used in earlier experiments.

## The development gain disappeared

On the eight development titles the 64-check model with history reached 43.01% complete evidence, up from 41.61% for the original reader. The procedure searched **4,695 settings** across methods and budgets. We kept both the independent winners and matched controls. On test the main comparison uses a single display of at most 1,024 words with each paragraph kept intact. Completion requires all marked sources. Coverage averages the fraction retrieved. Rates below average the 19 eligible works equally. Counts pool 1,861 gradeable requests. All methods use the first 64 paid pair scores. Term predictions themselves use only the cheap first stage.

| Use of subject evidence | Subject first | In first five | Complete | Coverage | Count |
|---|---:|---:|---:|---:|---:|
| Original local reader | — | — | **41.72%** | **66.25%** | **751** |
| Names and document statistics | 30.28% | 59.30% | 41.06% | 65.96% | 739 |
| Shared terms | 31.20% | 64.48% | 41.37% | 66.17% | 746 |
| Cold, current question | 29.97% | 68.71% | 41.45% | 65.95% | 746 |
| Mean of previous cold forecasts | 31.00% | 70.11% | 41.39% | 65.99% | 745 |
| Mean of previous updated forecasts | 29.88% | 69.10% | 41.53% | 66.06% | 747 |
| **Set of five, main comparison** | **30.57%** | **67.11%** | **41.39%** | **66.01%** | **745** |
| One projection step | 30.65% | 66.95% | 41.35% | 66.00% | 744 |
| History assigned to wrong terms | 29.23% | 67.65% | 41.42% | 65.96% | 746 |

The dictionary included the true subject for 86.70% of requests by work. Even the best top-five number here fell well short of that. The main model and the simple mean had the same complete count **in every work**. They gained and lost one request against each other. Their difference in coverage was +0.02 percentage points. The adjusted interval was −0.12 to +0.17. Relative to the local reader the complete difference was −0.33 points with a simultaneous interval of −1.19 to +0.54. The 96-check contextual reader remained ahead in coverage by 1.95 points, with the adjusted interval for that lead from 0.58 to 3.40. These are percentile limits from 20,000 paired resamples of works, with simultaneous tails for 24 contrasts. They leave out uncertainty from model training, reuse of titles and the choice of benchmark. [Terms](../results/subjects_test_terms.csv) · [Changed outcomes](../results/subjects_test_changes.csv) · [By work](../results/subjects_test_work.csv)

**How precisely did we solve it?** Over 23,436 updates including three temperatures and four request orders, projection required 22.24 iterations on average and at most 98. Maximum absolute error against the requested inclusion probabilities was below $10^{-10}$. One update could miss by 0.215, yet the extra iterations gained only one complete answer at the primary setting. In the three new orders the full and single updates produced equal counts of 745, 741 and 747 respectively. [Numerical traces](../results/subjects_test_filter.csv) · [Exhaustive small cases and future-question tests](../tests/test_subjects.py)

**What about cheaper requests and semantic zoom?** Without paid checks, history reached 37.39% versus 37.67% without subject inference. At 24 checks the cold variant reached 40.35% compared to 39.82% for the original and 39.69% with history. This smaller-budget result is diagnostic. The nested 64-check history view completed 502, 593, 726 and 801 questions at 256, 512, 1,024 and 1,536 words. Keeping every earlier choice reduced the 1,024-word count from 745 to 726. The single view completed 423 of 459 one-source requests and 11 of 480 four-source requests. Including the alternative edition yielded 766 complete among 1,919 mapped arrivals. Keeping even the unmapped ones yielded 766 among 1,953. No timing target follows from these counts.

## What would perfect knowledge of the subject buy?

After the primary study we ran a [deliberately privileged diagnostic](../SUBJECTS-ORACLE.md). Give the evaluator the generator's first keyword even if the dictionary omitted it. Separate matching paragraphs from the rest by normalized literal substring. Keep both internal orders exactly as they were in the original 64-check reader. A second evaluator is even allowed the actual required passages and can optimize the division of the 1,024 words between the lists, including leaving some words unused.

| Information or privilege available | Complete, all 1,861 | Complete, 480 four-source |
|---|---:|---:|
| Original reader | 751 | 11 |
| Perfect subject, matches first | 824 | 22 |
| Perfect subject, omit all other paragraphs | 815 | 22 |
| Answer key, choose how much to use of the original list | 769 | 16 |
| Answer key, optimal allowances for the two ordered lists | **854** | **32** |
| Answer key, arbitrary subset within the budget | 1,431 | 250 |
| Answer key, all 512 with no budget | 1,467 | 269 |

Perfect subject priority gained 78 and lost five. Giving the groups separate, oracle-chosen allowances provides an **upper bound** on any greedy interleaving respecting the internal orders. To see why, record the exact amount each group spent. Replay each separately with that amount. Each chosen paragraph still fits, and each rejected paragraph faces at most the free space it originally had. The independent replays exactly recover both selected sets. An inverse recurrence over the remaining evidence labels finds the best separate allowances, even when having more space can admit a distraction first. [Proof](../THEORY.md#464-how-far-an-oracle-can-get-with-one-extra-bit-per-passage) · [Exhaustive checks](../tests/test_subjects_oracle.py)

Of 480 four-source questions, 211 could never be completed from the 512 nominees, and another 19 could not fit. Among the 250 remaining, **218 were impossible under this two-group restriction**. This isolates an ordering problem at fixed nominations and cost. It does not bound a multi-term model which can change the order within a group or a reader which introduces new passages.

[Data, models and attribution](../ROLES-SOURCES.md) · [Training design](../SUBJECTS-FIT.md) · [Prior checks](../results/subjects_prior.csv) · [Development menu](../results/subjects_menu.csv) · [Decision hashes](../results/subjects_decisions.csv) · [Reproduction](../REPRODUCE.md)
