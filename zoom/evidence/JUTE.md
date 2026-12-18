# Can a better count rescue the reader?

**Even perfect choices of the number of parts would leave this reader behind at all three word budgets.** With its existing within-count winners, at most 1,346, 1,419 and 1,503 answers could be correct and fit. The strongest direct policies reached 1,354, 1,430 and 1,514. The gap widens if count choice is limited to one common preference. Choosing among source windows has much more room to help.

[Intervention](../JUTE.md) · [Derivation](../THEORY.md#1014-exact-limits-for-a-preference-for-extra-components) · [Unshifted reader](OREGANO-ANSWER.md) · [Choices](../results/jute_eval_choices.csv) · [All bounds](../results/jute_eval_summary.csv)

## First try it without the answer key

Keep the locations and within-count scores fixed. Allow a common score bonus for a list of any size or one bonus per additional part. The latter lets four-part answers overtake shorter lists. At most six answers per page need be retained, one per count. All possible decisions over the real line can be checked exactly, including ties. Across 7,830 evaluation pages, the structured reader had [15,224 representative offsets](../results/jute_eval_counts.csv) for the first rule and 38,974 for the second. An independent enumerator on small problems tested the exact arithmetic, including a tie where a third option can win at a single point.

Use [887 selection pages](../results/jute_val_choices.csv) to maximize the number of correct text proposals, charging every lost correct answer. The structured reader chose zero for the primary list bonus, which preserves the original 1,448 hits. We did not switch to the extra-part reward after inspecting this result.

| Model and bonus | Evaluation proposals with several parts | Correct singles lost | Correct lists added | Total correct | Of 198 requiring lists |
|---|---:|---:|---:|---:|---:|
| Structured, any list | 7 | 0 | 0 | 1,448 | 2 |
| Structured, per extra part | 20 | 4 | 8 | 1,452 | 2 |
| Direct, any list | 11 | 6 | 8 | 1,433 | 2 |
| Direct, per extra part | 23 | 14 | 13 | 1,430 | 2 |

Some questions admit both single and list answers. Adding a correct list on such a question does not establish that the reader handled a question requiring several components. Even selecting a common bonus using the evaluation references would bring the structured reader to only 1,451 or 1,452 hits. Both optima got two of the required lists.

## What would we have to predict?

Each subsequent row grants the grader more freedom. The two personal bonuses are different restrictions, so neither necessarily contains the other. The first four numeric columns refer to all 7,830 questions, including those without an accepted text alternative. The last column isolates the 198 with lists as their only accepted literal answers. All measures precede any confidence filtering.

| Freedom with knowledge of the answers | Exact | Fit 48 | Fit 112 | Fit 224 | Exact required lists |
|---|---:|---:|---:|---:|---:|
| Actual structured primary | 1,448 | 1,257 | 1,323 | 1,399 | 2 |
| Personal bonus for any list | 1,513 | 1,308 | 1,379 | 1,462 | 31 |
| Personal bonus per extra part | 1,537 | 1,329 | 1,401 | 1,484 | 50 |
| Any count, original winner for that count | 1,556 | 1,346 | 1,419 | 1,503 | 58 |
| Any original window and count | 2,203 | 1,915 | 2,001 | 2,116 | 71 |
| Also supply first and last boundaries | 3,012 | 2,641 | 2,763 | 2,893 | 110 |
| Any supported exact alternative | 3,058 | 2,675 | 2,802 | 2,935 | 144 |

A personal bonus per extra part could reach 50 of the 198. Arbitrary count choice reaches 58, of which 46, 50 and 55 can fit the respective budgets. This is nine more before display than the [earlier two-role model](CHICORY.md). The true incremental room for improving required-list coverage by count alone in this new model is [0.72 points](../results/jute_eval_bounds.csv) [0.52, 0.92] across the entire panel. No count can fix an absent source. Each proposal must fit in one observed window and have all legal boundaries. The last two ceilings grant favorable ties. For a single component the exterior gives the complete answer.

Across all questions, changing the window in addition to the count exposes **647 more correct choices** before the display check. Of these only 13 are additional required lists. The highest-value general problem is choosing the right window and interpreting its score against the others. For lists specifically, 39 more become possible if given the outer boundaries, then 34 more require finding the interior too. The remaining 54 have no legal supported answer in the inputs.

## Statistical decision

The primary remains behind the strongest direct choices by 1.24, 1.37 and 1.47 percentage points. The across-width difference was −1.36 [−1.82, −1.03], using [10,000 paired normalized-title draws](../results/jute_eval_paired.csv) and reselecting the comparator. All three simultaneous intervals were negative. The matched shifted direct reader was also weaker than the strongest policies, with an inconclusive mean difference from the primary of +0.22 [−0.06, +0.51] in favor of the primary. A pointer that could fit is a potential output. Only a separate layout evaluation can verify the actual nested excerpts.
