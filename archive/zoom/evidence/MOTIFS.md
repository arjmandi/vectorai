# Can we infer what links the missing parts of an answer?

**There is a useful signal in the second shared word. The primary test at 32 paragraphs failed.** The selected method recovered all four sources on **49 of 480** questions. The starting search recovered 46, the earlier conditional method 55. Under a separate 4,096-word allowance the new method recovered 80 instead of 67 for the starting search. It could fit an average of 53 paragraphs on four-source questions. The choice of what the reader pays for changes the result.

[Initial plan](../MOTIFS.md) · [Second signal](../MOTIFS-WALK.md) · [Locked choices](../MOTIFS-CHOICE.md) · [Proofs 281–283](../THEORY.md#281-a-transition-inside-a-possible-shared-theme) · [Commands](../REPRODUCE.md#bg-a-second-clue-inside-a-shared-theme)

## 1. Find the word linking two passages

A question about Tom and a river might have several plausible locations in a novel. Suppose one likely paragraph contains Tom, a river and a ferry. If the character ties the answers together, what other paragraphs mentioning Tom also mention a ferry? If the river is the link instead, the candidate set changes. A short question may never mention the ferry. We test which of these links a reader can infer.

This is a deliberate prior about the construction of [NovelHopQA, §§3.2–3.4](https://aclanthology.org/2025.emnlp-main.1328.pdf#page=3). In 389 of 424 eligible four-source training questions at least one word outside the predetermined stop list appeared in all four marked paragraphs. We do not supply a chosen term, required count, answer, paragraph pool or question history. Each reader sees one complete edition, a question and the earlier [fragment reader's](FRAGMENTS.md) 512 proposals and scores. The earlier [conditional reader](PIVOT.md) worked on 128 of these at a time. Both have access to the prior order over all 512.

1. **Find a theme.** For a single question we propose up to 96 terms. Scores depend on recurrence in the book, concentration among likely paragraphs, capitalization, query match and whether several locations contributed instead of one large match. Predict if a term appears at all or at least two of the required locations given a multi-source question. Separately predict the number of sources from ordinary observations. We hold out each group of training books in turn to construct inputs for the next fit. In the 16 training books, the [proposal list](../results/motif_data_train.csv) included a shared term on 388 of the 389 possible four-source cases.
2. **Follow another clue.** For a possible theme, assign an initial probability to paragraphs using it. Pick a second word from the paragraph, then jump to a different paragraph that contains both. The numerical model has four variants favoring local mentions, words in the question, unmentioned words and names. Follow the strongest theme, a mixture of the top four, and an unconstrained walk. Leaving the 512 positions ends the trajectory. Counting connections in the whole book makes that loss explicit.
3. **Choose resolution.** Let $T$ describe one jump. The vector field $x'=(T-I)x$ evolves a state according to a random number of jumps. Compare one transition, exactly one, two and three transitions, and one transition plus cumulative arrivals at times 1 and 3. Twenty terms beyond the initial state bound the omitted probability at time three by $1.18\cdot10^{-11}$ in real arithmetic. This does not measure error in the learned starting scores. The paired fixed-depth and continuous versions use 142 observations each.
4. **Select addresses.** Fit a ranker to membership, higher weights on larger sets, or a mixture of membership and how often that paragraph would finish a soft display. If a necessary position is outside the list, no position within it can finish the set. All three are trained from the original training support, never from test answers. The [development choice](../output/motifs/choice.json) uses one jump and greater weight on larger sets. The general selector, which puts less emphasis on the four-source cases, chose fixed steps with 25% of the starting score retained.

[Term learner](../src/motifs.py) · [Differential model](../src/motif_walk.py) · [Native calculation](../native/motif_walk.cpp) · [Marginal payoff](../src/motif_rank.py) · [Development results](../results/motif_development.csv)

**Development check.** On [169 four-source questions](../results/motif_diagnostics.csv) in the eight development titles the top term was shared by all sources in 100 cases. The top three terms included one such word in 123. Giving priority to every occurrence of the first guess yielded 24 complete sets instead of 25. Selecting the rarest available true intersection term with access to the labels yielded 37. This last number is an explanatory comparison restricted to the proposed words. It cannot serve real questions.

## 2. At a fixed number of paragraphs

Each percentage gives equal weight to eligible titles. The final column is a raw count. The first two columns use 1,861 requests in 19 novels. The latter columns restrict to their 480 questions with four sources. Comparisons are exploratory because the earlier studies had already used these test books.

| Reader | Complete at 8 | Complete at 32 | All four at 8 | All four at 32 | Four-source successes at 32 |
|---|---:|---:|---:|---:|---:|
| Prior search | 38.63% | 51.29% | 2.21% | 10.35% | 46 |
| Prior plus conditional pivot | 38.13% | 50.91% | 2.82% | 12.29% | **55** |
| Common terms, no jumps | 38.43% | 51.65% | 1.94% | 10.64% | 47 |
| **Chosen, one jump** | **38.64%** | **51.81%** | **2.04%** | **10.90%** | **49** |
| Three fixed steps | 38.69% | 51.57% | 2.04% | 10.67% | 48 |
| Continuous time | 38.91% | 51.47% | 2.38% | 10.47% | 47 |
| Same model, wrong terms | 35.55% | 42.96% | 1.11% | 4.51% | 19 |
| All 512 proposals |  |  |  | 66.76% at 512 | 318 at 512 |

The one-jump choice was ahead of the prior by 4.41 points on development. The test advantage of **0.55 points** had an adjusted interval of −1.75 to +2.95. Relative to the selected conditional reader it lost 1.39 [−3.64, +0.49]. These two contrasts use 8,192 paired resamples of the 19 titles, protecting the pair at a family error rate of 0.05. At 32 paragraphs, 94.60% of one-source, 72.08% of two-source and 28.58% of three-source requests were complete. Strict text matches only gave 53.16% complete overall. Treating every unaligned request and the disputed edition as misses gave 934 of all 1,953 requests. The [book-by-book table](../results/motif_books_test.csv) retains all comparisons.

**What mattered.** Misplacing the term predictions, then rerunning the one-jump computation, cost 8.85 points at 32 on the entire panel. All 19 titles lost. Shifting only the arriving mass cost 1.43 points. This confirms reliance on those features. A retrained term-only control trailed by just 0.16 [−0.77, +1.07], and the matched continuous version trailed by 0.34 [−0.49, +1.14]. Damaging a working reader is an easier test than beating a strong alternative.

## 3. At a fixed number of words

Charge every paragraph in full and let a user keep earlier excerpts when increasing the limit. Sort sigmoid scores divided by length. Let any affordable remaining position enter, then reconsider the others at the next limit. There is no charge for a jump between excerpts here, unlike the [priced screens](GALLERY.md). These are secondary tests. Intervals below are individual and do not adjust for all variants.

| Reader | All at 1,024 words | All at 4,096 | All four at 1,024 | All four at 4,096 | Four-source successes at 4,096 |
|---|---:|---:|---:|---:|---:|
| Prior search | 39.74% | 54.07% | 3.40% | 14.45% | 67 |
| Common terms, no jumps | 40.00% | 54.71% | 3.39% | 14.60% | 68 |
| **Chosen, one jump** | 40.38% | 55.73% | 2.62% | 17.09% | 80 |

[Full scores](../results/motif_results_test.csv) · [Contrasts](../results/motif_effect_test.csv)

At the largest allowance the overall improvement over the prior was **1.66 points** [0.51, 2.87], with 1,017 complete instead of 984. For the four-source questions alone, the gain was **2.64** [0.58, 5.12] versus the prior and 2.49 [1.22, 3.88] versus the matched word-only comparison. The earlier [ordered-question model](SCROLL.md) reached 54.27% overall and 12.06% on four. At 128 words, the new approach lost 0.42 points versus the prior. At the 1,024-word limit the best earlier [reviewed fragment system](FRAGMENTS.md) had higher overall completion under its own planning rule. This is evidence for a particular long-budget use. We cannot generalize it to every step on a slider.

## 4. What was worth computing?

With ordinary mentions and a mixture of the inferred themes, the [mean remaining mass](../results/motif_walk_test.csv) over 20 streams was 79.40% after a first jump and 55.05% after three. Favoring question words gave 90.22% and 73.61%. This is probability inside the candidate set under a specific model. A high retained mass can still revisit the wrong places.

The [interleaved walk measurement](../results/motif_time.csv) took **16.28 seconds** for the selected one-step inputs versus 34.03 seconds calculating twenty steps and retaining only one, including preparation of the related-term counts. Both gave identical first transitions and exactly the same selected ranker outputs for all 1,953 requests. The 2.09× ratio [2.05, 2.12] quantifies unused resolution. A direct computation of one step already enjoys it. No user-facing speed gain follows from that contrast.

Before those jumps, [dictionary and input preparation](../results/motif_data_test.csv) took 2.81 and 11.88 seconds, and [the prediction heads](../results/motif_predict_test.csv) took 0.61 seconds for their calculations. The [separate one-jump run](../results/motif_read_test.csv) also spent 2.62 seconds rebuilding an index, 1.34 combining the features and 1.13 in the last ranker. These figures are additional to the 512-candidate retrieval stage. This is a more expensive forecast on a prepared book. Its most promising use is a larger view requested only after the user has read the first passages.
