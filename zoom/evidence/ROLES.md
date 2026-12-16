# Can we tell which piece of an explanation is missing?

**Predicting the right combination got easier. Choosing it remained difficult.** Allowing different sources to address different parts of a question reduced the average log loss on 17 of 19 books. The ordinary ranker found the complete set on 679 requests. Using the full evolving assignment model raised that number to 683. A simpler rule using only the initial probabilities got 685.

[Question](../ROLES.md) · [Inputs](../ROLES-FIT.md) · [Decision rule](../ROLES-MENU.md) · [Derivations §§439–445](../THEORY.md#439-distinct-addresses-and-a-differential-equation-for-competing-explanations) · [Data and models](../ROLES-SOURCES.md)

## 1. What does the equation represent?

For a book question there are 512 possible paragraphs and four overlapping parts of the question. A small contextual encoder estimates how strongly the best words in each paragraph match each of the four parts. The shared input to the mathematical comparison is a **512 by 4 matrix**. Each row has an overall mass supplied by a fitted ranker. Specialization reallocates that mass. The roles here are soft positional groups. A group boundary does not identify a real semantic distinction such as cause or consequence.

The differential equation tracks the weight of the 16 subsets of roles that can be filled by different addresses. Its solution counts all valid alternatives, including uncertainty over how many passages were needed and how many could be found. One derivative gives the probability that a particular address contributes. Another update gives the value of acquiring a new paragraph given all those already on screen. We compare this evolving priority with a fixed one. The field stores the state of this combination problem. The book, its address mapping, the trained readers and the query-dependent scores are still needed.

An analytic integration from 15 signed coefficients and a positive update by address both solve the same equation. On the 31,248 coefficients of the full sets for the primary law, the 99th percentile relative discrepancy was $6.54\times10^{-12}$ or less. The largest was $2.83\times10^{-7}$ or less. Three were above $10^{-8}$. [The arithmetic check](../results/role_test_math.csv) includes the tied and broken alternatives. The code used positive updates for decisions. Numerical step size was never used as a substitute for new source observations.

## 2. A measurable gain in predicting a set

The evidence map uniquely identifies 1,858 requests in the primary panel. Ask how much probability the model assigns to the particular set of gold locations among the 512 candidates, conditional on its observed size. A smaller negative log probability is better. Only the evaluator sees this size. On a single visible source the laws have identical probabilities by construction. The sharper check uses the 1,324 cases with at least two visible.

| Model on the same input | Mean loss, nats | At least two visible |
|---|---:|---:|
| Roles tied to one another | 6.38499 | 8.44299 |
| Roles permuted separately at each address | 6.39648 | 8.45901 |
| **Four aligned roles** | **6.35375** | **8.39913** |

[Development](../results/role_laws.csv) selected temperature 1 in both the exchangeable and specialized laws, and strength 2 for the specialized one. The [test loss](../results/role_test_loss.csv) fell by 0.03124 nats [0.01116, 0.05506] against tied and 0.04273 [0.01891, 0.06541] against broken alignment. The intervals throughout this primary analysis use paired, equally weighted books with 20,000 draws and adjustment over [18 comparisons](../results/role_test_paired.csv). This is an exploratory evaluation on previously studied titles.

## 3. What the reader actually receives

Charge every whole paragraph. Keep the 1,024-word budget fixed across systems. These scores average the 1,861 gradeable requests within their 19 eligible books before giving each book equal weight. The counts in the last column weight every question equally. All the new first-stage methods work without a second neural review.

| Scorer or display rule | All sources | Fraction of sources | Complete requests |
|---|---:|---:|---:|
| Previous static word pairs | 36.17% | 60.80% | 653 |
| Same original inputs, new fit | 36.82% | 60.71% | 669 |
| Static with relative features | 36.64% | 61.19% | 662 |
| Vector-regression student with relative features | 37.60% | 61.69% | 679 |
| Winner-trained student, mean only | 36.40% | 60.59% | 660 |
| Winner-trained student, local | 37.57% | 61.62% | 681 |
| **Winner-trained student, relative, plain order** | **37.67%** | **62.06%** | **679** |
| Original encoder with relative features | 39.50% | 63.64% | 715 |
| Student, tied roles, dynamic | 37.32% | 62.00% | 672 |
| Student, broken alignment, dynamic | 37.71% | 62.37% | 681 |
| **Student, aligned roles, dynamic** | **37.91%** | **62.22%** | **683** |
| Student, aligned roles, fixed marginal | 38.01% | 62.57% | 685 |
| Student, aligned roles, fixed share | 38.01% | 62.58% | 685 |

The new plain ranker improved on the previous static model by 1.50 percentage points [0.11, 2.79]. Compared with the same features on the full encoder it lost 1.83 [−3.57, −0.22 for the signed change]. Its direct comparisons with local features or a student trained only to copy vectors were inconclusive. The improvement over the static method includes the price choice, training procedure and input changes.

The dynamic model gained 0.59 points [−0.22, +1.51] against the tied model and 0.24 [−0.24, +0.78] against plain sorting. Neither clears the required confidence threshold. Its estimate of complete retrieval was 29.43%, well below the observed 37.91%. [The relaxed optimization bound](../results/role_test_upper.csv) leaves 0.2042 reward units of slack. It cannot certify near-optimal decisions. The [separate comparison](../results/role_test_anchors.csv) to the contextual 96-check service leaves gaps of 5.26 and 5.74 points in completion and coverage. That gap rules out the combined quality and speed claim for this first-stage reader.

## 4. Zoom and the four-source boundary

| Dynamic display | All sources | Fraction | Complete four-source requests |
|---|---:|---:|---:|
| Nested, 256 words | 24.29% | 43.89% | 1 of 480 |
| Nested, 512 | 29.85% | 51.34% | 1 |
| Nested, 1,024 | 37.30% | 61.16% | 13 |
| Nested, 1,536 | 40.79% | 64.99% | 20 |
| Fresh, 1,024 | 37.91% | 62.22% | 12 |
| Eight paragraphs, about 1,260 words | 36.36% | 62.13% | 4 |
| Thirty-two paragraphs, about 4,874 words | 48.50% | 73.98% | 38 |

The nested display retains every earlier address. This guarantees monotone evidence counts. It does not imply a better generated summary. For a fresh 1,024-word read the corrected 1,919 mapped requests give 37.60% completion. All 1,953 requests including missed locations give 37.15%. Both use 19 work groups, combining the two editions of the same story.

The [oracle](../results/role_test_possible.csv) distinguishes the four different outcomes below. It uses annotation locations after the displays are sealed.

| What happened on four-source questions? | Requests |
|---|---:|
| One or more sources missing from the 512 proposals | 211 |
| All present, but no complete combination fits | 19 |
| A combination fits and the reader missed it | **238** |
| The reader showed a complete set | **12** |

A better purchase rule can address the 238. The 211 require a different proposal list, and the 19 require a different reading budget or unit. See the [actual grade](../results/role_test_outcomes.csv), [work-level breakdown](../results/role_test_works.csv) and [second-reader experiment](../INFLUENCE.md).
