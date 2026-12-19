# Can we rescue the attention score by correcting for the book?

[Decision review](../../REVIEW.md) · [Original scores](MATCHING.md) · [Pair test](../TITLE-PAIR.md) · [Follow-up](../TITLE-OFFSET.md) · [Count bound](../THEORY.md#1054-how-many-answers-could-a-fixed-title-preference-repair) · [Exact proof](../THEORY.md#1055-exact-oracle-calibration-of-one-offset-per-title)

**A correction can rescue part of the score. It cannot catch the simplest strong control.** The uncompressed score sent all 406 questions to *This Side of Paradise*. It got the book right for the 77 questions from that title. Give a reader the answer key and let it choose one constant bonus or penalty per title. At ordinary strength the maximum is **182 out of 406**, or 44.83%. At twice the strength the maximum is **193**, or 47.54%. A plain average of contextual vectors already got **360** with no correction.

This is an exploratory attribution test on the four familiar novels. It leaves the original denominator and the ordinary four-way scores intact. The proof concerns one scalar score from attention. Its failure is compatible with useful information in the full response.

## Can the reader detect a swap?

Take one question from *Sense and Sensibility* and one from *The Adventures of Sherlock Holmes*. Tell the reader those are the only two titles and that each is used once. Pick the assignment with the larger total score. Each assignment gets exactly the same total bonus for the two titles. Only the relationship between each question and each book can change the outcome.

The ordinary uncompressed score matched those two titles correctly on 7,706 of 10,680 pairings. *Sherlock Holmes* versus *This Side of Paradise* was harder, with 3,837 of 6,853. Across all six title pairs the mean was **67.27% [62.72, 71.66]**. Chance on balanced assignments is 50%. The hidden-state centroid got **99.35% [98.96, 99.65]**. Its paired advantage over the full score was 32.08 points [27.71, 36.57]. [All six pairs](../results/matching_title_pairs.csv) · [Intervals](../results/matching_title_intervals.csv)

| Ordinary score | Independent title choices correct / 406 | Two-question assignment | Most correct with four ideal offsets / 406 |
|---|---:|---:|---:|
| Uncompressed attention score | 77 | 67.27% | 182 |
| Direct fit trained at ordinary strength | 77 | 66.09% | 176 |
| Derivative fit trained at 1 and 1.5 | 77 | 64.71% | 174 |
| Direct two-strength fit | 77 | 65.09% | 180 |
| Original selected derivative fit with 256 rows | 77 | 64.37% | 176 |
| TF-IDF across entire books | 342 | 97.06% | 352 |
| Mean hidden-state cosine | 360 | 99.35% | 375 |
| Best paragraph by BM25 | 369 | 99.40% | 380 |
| Best paragraph by hidden-state cosine | 390 | 99.94% | 400 |

The paired task supplies information an independent question would never have. These percentages summarize **61,093 combinations of 406 questions**. They average the six title pairs equally, giving half credit on ties. Pooling all combinations instead gives 67.65% for the original score. Resample the 406 questions within their titles 20,000 times, carrying each question's multiplicity to every comparison it affects. The intervals condition on these four titles. They cannot establish generalization to new novels. [Both averages and all policies](../results/matching_title_totals.csv)

## How do we know the best correction?

Divide the sum of the twelve heads' log mean exponential scores by the number of question tokens. This division changes no original title winner. Give each title one offset on the resulting scale. Leave the existing cosine, lexical and other control scores on their own scales.

1. For any two titles there is now only one threshold on the difference of the two scores. If a reader has to get at least $r$ questions right on the first book, that places a ceiling on how many can be right on the second. Even allowing **a different threshold and a different subset of credited questions for each pair** gives a ceiling of 248 for the full score at either strength.
2. Enforce one common set of offsets across the four titles. The interval search works on exact fractions of the recorded numbers. It uses all six constraints and returns offsets that attain its count. At ordinary strength one optimal choice got 84, 5, 45 and 48 correct in title order. At doubled strength it got 74, 5, 44 and 70. This explains why the first bound of 248 is loose.
3. At ordinary strength even the best of all 72 same-size records with its own ideal correction got only **200**. At doubled strength that limit was **199**. Without corrections the corresponding bests were 139 and 152. We are picking after seeing the answers. These are upper limits for this family of scores on this panel, with no validity as estimates of future performance.

[All 308 exact searches and attaining offsets](../results/matching_title_exact.csv) cover 154 score tables, each with two tie rules. The production rule picks the first tied title. Even favoring the correct title in every tie left the optima unchanged for all but the constant control, which can create a four-way tie for every question. The [small independent checks](../tests/test_title_offset.py) enumerate subsets using rational arithmetic. A fresh exact calculation checked the winning counts against the original scores.

## Would more numerical precision help?

Allow a solver to change every normalized title score by at most $\epsilon$ in either direction and to apply arbitrary offsets. It can even choose the errors with access to the labels. Two scores for one question and two for another enter the assignment test. Thus each comparison can move by at most $4\epsilon$. The [necessary thresholds](../results/matching_title_perturb.csv) follow by repeating the relaxed count bound with this slack.

To get **360** correct decisions with those freedoms requires at least one absolute change of **0.0539894** at ordinary strength or **0.1410997** at doubled strength, rounded down. The corresponding median absolute deviations of within-pair differences from their pair medians are 0.07689 and 0.19533. Smaller errors rule out that result. Larger errors provide no guarantee of reaching it. An average relative error on vector outputs cannot be substituted for this scalar bound.

**Decision.** Better numerical agreement with this particular score is the wrong target for recovering the right book. Any future claim for the representation must distinguish loss in the stored coefficients from loss when choosing which part of the response to read. The assessment of exact words, answer evidence and service time remains separate.
