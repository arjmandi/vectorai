# Can we tell when an answer is incomplete?

[Previous prices](RATES.md) · [Test design](../PLURAL.md) · [Decision rule](../THEORY.md#389-which-user-needs-a-second-name) · [Unfamiliar properties](ABSENCE.md) · [Study guide](../STATUS.md)

**Often the right answer is already available.** On 1,434 requests with several reference values the learned selector gave a complete answer on 105. At least one choice in the menu was correct on **866**. Even the simple rule of choosing the closest number of quotations, if told the true number of values, reached 829. A more precise calculation of the same scores cannot tell the selector how many people, places or things the question really concerns.

## What was possible?

Use the ten original open-property folds. Their outcomes were already known before this follow-up. The same 120 properties each occur in two test folds. The 120,000 occurrences include 104,022 distinct requests under the original within-fold counting rule. The original decision to return an answer is fixed for the new policies. On each accepted request choose among the best single quote, the previous zero-cost result, the other fixed price choices and the first few attainable quotation counts. The [menus](../results/plural_choices.csv) contained **504,918** distinct interval sets for **63,117** accepted requests. They all came from scores the reader had already produced. There were no new calls to the 12-layer model.

Of the 1,434 multi-value cases, **243** failed the initial decision to answer. **325** more passed, but no offered set contained exactly the required words under the official normalization. That leaves **866** achievable. Of those, the main selector missed **761**. This partitions the errors into those due to refusal, the choices offered and the choice made. It does not say that the other 568 are impossible for a different reader or a different menu.

## How much does a complete list cost?

Fit the choice models separately on 10,752 reserved training examples per fold. Neither property identifiers nor outcomes from other folds enter their choices. The numeric model sees the endpoint scores, positions and gaps. The main model also sees cues such as separators, question form and capitals. For the weighted policies, two further models estimate the probabilities of a correct single-value answer and a correct multiple-value answer separately. Multiply the latter by the user's weight before adding them. Weight one need not duplicate the main model.

| Rule | Mean F1 | Correct positive responses | Complete lists / 1,434 | Wrong replies with several spans |
|---|---:|---:|---:|---:|
| Best single quotation | **66.69** | 41,062 | 56 | 0 |
| Previous multiple-answer rule | 66.06 | 40,673 | 241 | 1,228 |
| Prior common price, also changes refusal | 64.71 | 38,492 | **414** | 3,546 |
| Choose single or previous | 66.59 | 41,003 | 86 | 169 |
| Full menu, numbers only | 66.47 | 40,925 | 88 | 869 |
| Full menu, numbers and language cues | 66.55 | 40,977 | 105 | 1,302 |
| List weight 1 | 66.56 | 40,978 | 97 | 1,461 |
| List weight 2 | 66.46 | 40,918 | 165 | 1,782 |
| List weight 4 | 66.24 | 40,780 | 244 | 2,337 |
| List weight 8 | 65.81 | 40,518 | 328 | 3,168 |
| Told the true count, diagnostic | 67.95 | 41,835 | 829 | 362 |
| Told which options pass, upper bound | 69.41 | 42,741 | 866 | 0 |

**How to read the table.** F1 is the mean of ten fold scores. Correctness requires the normalized word set to match. Order, repetitions and some connectors disappear under this rule. A single interval can contain more than one name. Conversely, several fragments can supply a single name. The last column counts failures among replies that used several spans, including failures on one-value or negative requests. It does not measure the number of wrong names or the errors caused by adding a span. The diagnostic rows have access to reference information. The upper bound applies to positive word-set matches at the fixed answer gate.

At weight four the selector recovered **139** more lists than the main model while losing 336 other correct answers on net. The gain on multi-value cases was 9.69 points [5.60, 14.16]. On a stricter comparison requiring normalized case and spaces but preserving order and connectors, only 219 of its 244 official matches survived. Even the earlier zero-price rule reached 241 official matches at 66.06 F1 with 1,109 fewer wrong multiple-span replies. Those near ties do not establish superiority.

The main model beat the previous multiple-answer rule by **0.49** overall F1 points [0.21, 0.74], but lost **9.48** points [−14.39, −5.11] on lists. Compared with the best single, it gained **3.42** points [0.90, 7.50] on lists and lost **0.14** points [−0.26, −0.01] overall. The [ten adjusted intervals](../results/plural_effects.csv) use 10,000 paired resamples of the 120 properties. The stronger surface features failed to demonstrate a gain over the numerical selector on either adjusted comparison. The lower limit against numbers alone for lists is exactly zero.

## What did we check?

The [official scoring program](https://nlp.cs.washington.edu/zeroshot/evaluate.py) and our scores agreed to **1.12 × 10⁻¹⁶** or better on 70 comparisons of model and fold. All previously graded reference answers matched the earlier arrays. The [first implementation](../history/plural.py.txt) assumed disjoint token intervals always gave disjoint text intervals. A grading error exposed a Unicode source character shared by several wordpieces. We rejected seven overlapping options on three requests before obtaining aggregate grades. No fixed comparison option or training example changed. The [new source check](../tests/test_plural_source.py) enforces disjointness in both coordinates.

**Implication.** Accuracy on a common case can buy a better average at the expense of users asking for everything. The next reader should estimate what remains missing, expose a list setting and distinguish a collection of candidates from a verified enumeration. Publishing all candidate answers would defeat the purpose of the test.

[All results](../results/plural_grade.csv) · [Individual folds](../results/plural_detail.csv) · [Official check](../results/plural_official.csv) · [Source checksums](../PLURAL-SOURCE.sha256) · [Replication](../REPRODUCE.md#cw-identify-missing-answers-in-a-list)
