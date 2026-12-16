# Can a reader add answers without changing earlier quotations?

**Yes. On 1,959 questions the first expansion added 108 names and the second added 130. The reader retained every earlier name and address.** Only 107 of the 238 additions were in the answer keys. Being able to expand a list reliably leaves a separate problem of deciding when to expand it.

[Question](../ENUMERATION.md) · [Training](../ENUMERATION-FIT.md) · [Decisions frozen before grading](../ENUMERATION-PRICE.md) · [Algebra](../THEORY.md#400-a-string-and-its-individual-appearances-have-different-probabilities) · [All scores](../results/enumeration_scores.csv) · [Paired comparisons](../results/enumeration_effects.csv) · [Reproduce](../REPRODUCE.md)

## What is the object being read?

Suppose a witness names an organization twice. Each appearance has a slightly different probability, and an answer might reasonably include or omit an initial article. The question asks **which organizations**. We should pay for each distinct normalized name once. We need a probability that the name occurs anywhere in the answer and one address from which to quote it.

We trained a small question reader to give each source word an opening score and a closing score. A recurrence advances over the document, summing the weights of every possible collection of disjoint answers, even an empty one. We grouped all spans that produce the same name under the evaluator's rules. We computed the mass on which each name occurs at least once, counting its first appearance only. This accounts for a name that appears repeatedly, including situations in which occurrences cannot both be selected. A second calculation assigns each name a critical display price and a fixed address. When the user lowers the price we can expose more names by reading those cutoffs. The probability model is conditional on the question. Asking another question requires a new neural pass.

This is a discrete state equation. Its stages correspond to source positions. Zoom changes an explicit charge per displayed answer. It is not a finer image of the source or a change to the integration step.

## What did a reader see?

We used the [expanded MultiSpanQA](https://multi-span.github.io/) public validation set. It contains 653 questions with no annotated answer, 653 with one and 653 with multiple answers. A name here means any normalized answer string. The 2,564 actual answers require the right words in the right order. The official micro score counts a correctly empty reply as one match and uses a minimum denominator of one on each side per question. Whole-set accuracy requires every answer, no additions and no omissions.

| Frozen view | Charge | Answers shown | Missing | Extra | Exact F1 | Whole sets |
|---|---:|---:|---:|---:|---:|---:|
| Short | 0.675 | 2,102 | 1,085 | 623 | 66.66 | 57.78% |
| **Primary** | **0.550** | **2,210** | **1,032** | **678** | **67.21** | **58.50%** |
| Long | 0.425 | 2,340 | 978 | 754 | 67.54 | 58.35% |

The first expansion included 53 correct names and 55 extras. The second included 54 correct names and 76 extras. The long view improved pooled F1 and lost three fully correct sets relative to the primary view. All primary replies were free of overlapping quotations. Twelve long replies contained overlapping quotations for distinct normalized strings. A separately optimized whole-path reader lost 26 previous names in one transition and 32 in the other, while changing one and four surviving addresses. [Transition counts](../results/enumeration_nesting.csv)

## Which part of the mathematical representation matters?

The first two columns below use different subsets of the same evaluation. We checked the second release against all 653 corresponding examples. Their inputs, tags and answer sets matched. The unseen column uses the 1,691 questions whose exact passage occurred in neither fitting nor selection. All four columns use percentages or points on a 0 to 100 scale.

| Reader | Exact F1, all | Exact F1, multiple | Exact F1, unseen | Whole sets, all |
|---|---:|---:|---:|---:|
| Independent tags, ordinary decoder | 61.28 | 62.39 | 59.91 | 54.06 |
| Best independent-tag rule on reserve | 65.00 | 65.04 | 63.78 | 56.20 |
| Best constrained-tag rule on reserve | 65.85 | 66.42 | 65.18 | 56.87 |
| Endpoint reader, one best path | 66.92 | 66.89 | 66.09 | 58.30 |
| Same settings, strongest single span | 66.44 | 65.31 | 65.99 | 57.53 |
| Same settings, capped expected count | 67.20 | 66.84 | 66.54 | 58.50 |
| **Probability of at least one mention** | **67.21** | **66.84** | **66.55** | **58.50** |
| Released SpanQualifier, training length rule | 55.15 | **74.90** | 52.54 | 39.97 |
| Released SpanQualifier, example length rule | 53.51 | 73.61 | 51.08 | 37.98 |

The primary reader had 71.03 precision, 63.79 recall, 76.66 partial-match F1 and 1,146 completely correct replies. For its ten specified contrasts we resampled 1,941 passage groups 10,000 times and adjusted the intervals together.

* Crediting all the ways a **string** can be written helped relative to its highest-probability single interval. The gain was **0.78 points [0.22, 1.44]**. It changed 66 answer sets. Among these we gained 22 complete sets and lost three.
* Crediting the alternatives around just the strongest **appearance** already reached 67.16. Exact treatment of repeated occurrences changed three sets relative to that control. Relative to the capped count only one changed. Assuming independent appearances reproduced every primary address. The exact law solves a real mathematical ambiguity whose resolution had almost no effect at these prices.
* The advantage over a tuned single best path was 0.29 [−0.42, 0.98]. Relative to the strongest independent and constrained tag controls the gains were 2.22 [0.31, 4.06] and 1.36 [−0.20, 2.99]. Those comparisons also change training and head initialization. The default uncalibrated membership rule achieved 67.47 on this evaluation. We retained the chosen price.

## The biggest remaining error is deciding whether to say anything

The [released SpanQualifier](DIAGONAL.md) produced answers on 443 of the 653 empty cases. The primary method did that on 133. The resulting 12.06-point lead [9.00, 15.31] over the released system on the full panel reversed to **−8.06 [−12.04, −4.27]** on the multi-only task. There the released system completed 54.06% of the sets, versus 39.97% here. Different models, training regimes, clipping and possible selection advantages preclude attributing the difference to the field. These are local validation results, without a hidden test submission.

In a separate diagnostic we told our reader whether each question had any answer. It kept the original response when it could. On a positive blank it took the highest-ranked string. F1 rose from 67.21 to **73.50**. Revealing the exact count and selecting that many names raised it to **73.92**. Both use the answer key. Neither is an obtainable score at present. On the multi-only task even knowing the count achieved just 68.76. In that case the reader still needs a better ranking of possible strings.

For the 369 requests with exactly two answers the primary reader found both with no extras on 41.19%. It completed none of the five sets with at least nine answers. In the largest case it found 18 of 21 and added nothing. This earned 92.31 F1 while still producing an incomplete list. [All sizes](../results/enumeration_sizes.csv)

## Computation and checks

We fitted [independent tags](../results/enumeration_bio_fit.csv), [constrained tags](../results/enumeration_chain_fit.csv) and [endpoints](../results/enumeration_ends_fit.csv) on the same 14,116 examples for four epochs. No resume was needed and all epochs completed. The logged training times were 5.06, 2.30 and 5.17 hours respectively, excluding evaluation. CPU jobs overlapped for parts of training. These are resource logs, unsuitable for speed comparisons. The [reserve of 1,574 examples](../results/enumeration_operating.csv) selected epoch four, temperature 0.75, opening fee zero, null weight one and central charge 0.55 for the primary system.

On validation, the [primary neural scoring pass](../results/enumeration_ends_valid_4.csv) took 95.28 seconds on preprocessed inputs. There were 65,867,172 possible source intervals. Removing words without normalized content gave 40,091,546 nonempty endpoint combinations. The [threshold search](../results/enumeration_work.csv) inspected 362,904 of those combinations, or about **0.91%**. It retained 6,771 names across the questions and needed 742 additional first-hit calculations. Of 2,210 displayed primary names, 1,805 could be written with more than one pair of boundaries. Only 367 had multiple occurrence groups. Avoided comparisons do not translate directly into inference speed. The threshold search still processes every source word and must check occurrences of the candidate strings.

[Our evaluation](../results/enumeration_parity.csv) agreed with the published evaluator to less than 0.000000000001 points on all six metrics for all 121 variants and diagnostics on both releases. We [verified exact overlap](../results/enumeration_overlap.csv) with 238 fitting passages counted by validation question and 30 selection passages. One question-passage pair occurred in fitting. The unseen column removes all 268. A prior public language model may still have encountered the text. [Numerical outcomes](../results/enumeration_counts.npz) · [Panel inventory](../results/enumeration_panels.csv) · [Answers frozen before grading](../ENUMERATION-ANSWERS.sha256)
