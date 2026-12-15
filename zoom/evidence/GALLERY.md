# Why use linked excerpts for semantic zoom?

**A single window is too restrictive for a long argument.** A bigger display cannot show two distant sources together until the space between them also fits. In [19 novels](../results/gallery_space.csv), the median number of words needed to show all marked paragraphs was **32,953** in one continuous window. Allow two linked windows and that median drops to **538**. With four it is **274**. The first design decision should be how to link evidence. Choosing the most accurate field solver comes later.

These are minima with the locations supplied. Our learned reader must identify the locations in the full book. That is where it loses most of the attainable gain. The [single-window comparison](SCROLL.md) and this follow-up use the same previously inspected 1,861 eligible questions on 19 held-out novels, with all 1,953 requests in the engineering bills. These are exploratory analyses. A complete answer to this benchmark means that at least one aligned copy of every marked paragraph is visible, in full. An answer to the reader's question may need reasoning beyond those quotations.

[Question and goals](../GALLERY.md) · [Frozen choices](../GALLERY-DETAILS.md) · [Proofs, §§277–280](../THEORY.md#277-the-space-in-a-book-needed-for-a-linked-answer) · [Reproduction](../REPRODUCE.md)

## 1. What could fit if the reader knew the answer?

| Maximum separate excerpts | 128 words | 512 words | 1,024 words | 4,096 words | Median minimum words |
|---:|---:|---:|---:|---:|---:|
| 1 | 16.61% | 26.59% | 28.44% | 33.25% | 32,953 |
| 2 | 20.30% | 50.44% | 55.29% | 63.66% | 538 |
| 3 | 20.35% | 67.69% | 79.09% | 89.03% | 291 |
| 4 | 20.35% | 79.03% | 96.53% | **100%** | 274 |

Coverage is averaged over titles, with equal weight on questions within a title. The median is taken across questions. The numbers are independent upper limits for each column. One linked policy is not assumed to attain all of them. Of 1,861 questions, 1,480 could never fit at 128 words even using several excerpts. The corresponding counts were 379, 60 and zero at the next three limits.

**Four-source questions.** The 480 hardest-by-count requests have median minimum lengths of 77,376.5, 20,802.5, 3,249.5 and 491.5 words as one allows one through four windows. With one continuous window at 512 words, **none** could show all four. With four windows the mean possible rate was 50.48%. At 4,096 the contrast becomes 3.59% versus 100%. The learned 512-candidate reader with [no switching charge](../results/window_evidence.csv) achieved only **12.06%** at 4,096. A 4,096-word display can easily afford four quotations once found. It spends most of its space on distractors until it can identify them.

**Computation.** For a fixed set of identified positions, join the shortest gaps first. When every extra excerpt costs $h$ word equivalents, each gap costs the smaller of its word count and $h$. When one required passage has more than one aligned copy, choose among them. This is feasible for these small requirement sets. We verified the [solver](../src/gallery_bound.py) against exhaustive displays, including repeated addresses and multiple requirements satisfied by the same paragraph. The independent single and free four-excerpt bounds agreed with both earlier implementations.

## 2. When is it worth showing a connecting passage?

Give each of the 512 candidate paragraphs its [predicted share](PATHS.md) of what the question requires. A cheap jump might connect two of them more economically than opening a long stretch of unrelated text. Let one jump cost $h$ words and let $a$ price one unit of predicted credit in words. Increasing $a$ means that the reader values seeing additional evidence more. At each $a$ choose the largest set maximizing

$$
 a\sum_{i\text{ shown}}w_i-\text{words shown}-h\cdot\text{number of runs}.
$$

**An exact expanding view.** The optimal sets are nested. Every scored paragraph has just one release threshold. Filling a gap that costs no more than a jump also has a deterministic threshold. We derived a continuous gradient model whose unique equilibrium is the list of release thresholds, and solved it by tracking two crossing times at each paragraph. This uses a [known method on chains](https://arxiv.org/html/1502.07770v1). The [compiler](../native/gallery.cpp) works with integer inputs and rational thresholds, so it never rounds a numerical tie. Forming a coefficient from a predicted probability is itself an approximation. Each gain was first rounded on a grid with spacing $10^{-12}$.

**An example.** Three paragraphs have lengths 5, 1 and 5. At a jump cost of 2 the outer paragraphs cost 12 with the first opening free. Showing the middle paragraph too costs 11. A reader that charges for every new word separately can wrongly reject an expansion that reduces cost. The payment rule must recognize that two quotations have become one.

**Converting to a hard allowance.** Selection by price can skip a feasible screen. Take the last complete release within the limit. The resulting achievable gain is a lower bound. Between its cost and the next cost, the line joining the two optimal displays bounds the possible gain even for a different selection. A hard reader can spend the residual on a lower-priority item, which may then obstruct a later purchase. We give every hard reader the first excerpt for free by allowing the price schedule an extra $h$ at each limit. All subsequent jumps are charged.

## 3. How much does switching matter?

The table averages over the four limits and then over 19 novels. “Fill” passes over a newly proposed item that cannot yet fit. A direct ratio uses each paragraph's individual share divided by its length plus one opening cost. A direct buyer can also reprice every insertion after each change. Every rule preserves a previously visible paragraph and automatically fills a cheaper gap. The cost of a jump is an assumption, separate from the model's training. We have no human reading-time estimate.

| Assumed word cost per jump | Exact price prefix, complete | Fill, complete | Direct ratio, complete | Fill, excerpts | Best possible, complete |
|---:|---:|---:|---:|---:|---:|
| 0 | 35.64% | 35.52% | 35.52% | 18.91 | 73.98% |
| 8 | 35.06% | 34.89% | 34.86% | 15.49 | 73.30% |
| **32** | **33.62%** | **33.57%** | **33.53%** | **10.92** | **71.37%** |
| 128 | 30.97% | 30.85% | 30.49% | 5.46 | 64.71% |
| 512 | **26.07%** | 23.15% | 22.51% | 2.17 | 48.63% |

[All readers and coverage](../results/gallery_evidence.csv) · [Paired uncertainty](../results/gallery_effect.csv) · [Implementation](../src/gallery_policy.py)

At the specified price of 32, fill gained 11.94 complete points [10.17, 13.78] versus the single learned window. This difference was positive on every title. It gained only 0.04 points [−0.05, +0.13] versus the direct ratio. A greedy repricing including incidental bridge gains scored 33.50%. The largest gain of the pure price prefix over those controls arose at the most punitive 512-word fee. There its completeness advantage over the repriced rule was 3.83 points [3.09, 4.67]. These are individual exploratory paired title intervals. The selected fee of 32 has no such large advantage. A user willing to jump cheaply may prefer more excerpts.

At 4,096 words and a fee of 32, fill used an average 3,194 visible words in 28.93 excerpts. The total measured in word equivalents includes those jumps. Fill reached 51.10% complete compared with 27.83% for the single learned window. The possible improvement in **modeled gain** for an unrestricted hard-budget optimizer averaged at most about 0.11 points of total credit. In contrast, the gap to the best possible *human evidence* display was almost 49 points. These are different objectives. More solver iterations cannot fix the missing evidence forecast.

## 4. Is exact computation expensive?

We rebuilt each price profile using sorted integer inputs, then emitted binary masks at the same rational coordinates with a separate direct dynamic program. The mask timer includes the full compiler. It excludes sorting transitions, because a request for a specific price needs only a comparison at each address. Returning all change events in order is a separate operation. Timing covered two passes in reverse order. A reference price can be requested repeatedly when several events coincide. Counts below refer to all 1,953 requests at a fee of 32.

| Prices per question | Direct seconds | Compile and display, seconds | Speed ratio with 95% title interval |
|---:|---:|---:|---:|
| 1 | 0.0088 | 0.0313 | 0.28 [0.27, 0.29] |
| 4 | 0.0193 | 0.0347 | 0.56 [0.54, 0.56] |
| 16 | 0.0639 | 0.0495 | 1.29 [1.27, 1.31] |
| 64 | 0.2432 | 0.1093 | 2.23 [2.21, 2.24] |
| 256 | 0.9589 | 0.3481 | 2.75 [2.75, 2.76] |
| Every release, 512 | 1.9140 | 0.6663 | 2.87 [2.87, 2.88] |

The compiler took 27.3 ms across all questions. Sorting and constructing the complete frontier added 152.0 ms. A one-time lookup at a few known prices favored direct evaluation. Every decision matched across 4,264,727,040 address comparisons including the other fees, the full release vectors and the overlapping test grids, counted once before reversing the runs. Repeated comparisons are correctness checks, not independent samples. [Times](../results/gallery_calls.csv) · [Masks and counts](../results/gallery_grid_books.csv) · [Costs of making the choices](../results/gallery_prepare.csv).

**Numerical sensitivity.** Starting from an even allocation of the edge discounts, simultaneous odd and then even updates reduce the error of the gradient solution. At 64 sampled release prices there were 1,293,176 differences from the integer calculation before updating, 145,058 after one iteration, 45,941 after four and 23,970 after sixteen, among 63,995,904 decisions. Only 7,659 of the last differences were at the exact transition of the affected item. A [dual bound](../results/gallery_approximation.csv) was conservative. After sixteen iterations it still treated 5.81 million decisions as uncertain. The numerical experiment used an array implementation with a different runtime. The benefits of exact arithmetic concern decisions near boundaries.

**A million positions.** With 1,048,576 positions, unit lengths and an opening charge of 32, identical weights gave just one group. Ascending and descending weights gave 1,040,417 groups each. A seeded draw of integers between 1 and 1,000 produced 1,059 groups. The [compiler](../results/gallery_timer_scale.csv) took between 17.4 and 37.8 ms on these four synthetic examples. The dense price vector is 16 MiB. An additional sort and aggregation took 18.9 to 49.2 ms. The high-water process memory over all eight examples was 377 MB. Generating every mask at 256 prices on the random case took 0.408 seconds including compilation, versus 1.070 for direct evaluation. It is cheaper to keep admission times when a viewer changes only a few items.

The same random field had 29.93 million changed decisions out of 67.11 million when approximated for sixteen iterations. It is a dense chain of interacting discounts, with many thresholds close to one another. Only about sixty thousand changed decisions were exact ties. [Grid checks](../results/gallery_grid_scale.csv) · [Iteration errors](../results/gallery_flow_scale.csv). The million inputs contain no narrative meaning. This tests solver scaling and the distinction between numerical tolerance and the number of useful views.

**Design choice.** Give the user a compact answer with source links and a way to open nearby context. Keep the predicted credit that determines those links open to challenge. Exact arithmetic and a correct viewing rule have moved the question back to learning which passages belong together.
