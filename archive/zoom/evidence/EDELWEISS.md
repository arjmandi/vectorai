# Can a shared preference fix a missed reversal?

[Question](../EDELWEISS.md) · [Proof, §1007](../THEORY.md#1007-when-a-shared-change-of-preference-cannot-repair-an-edit) · [Evaluation pairs](../results/edelweiss_test_edits.csv) · [Groups](../results/edelweiss_test_summary.csv) · [Intervals](../results/edelweiss_test_paired.csv) · [Repeatability](../EDELWEISS-PAD.md)

**A reader can notice an edit and still give exactly the same answer.** On [CondaQA](https://aclanthology.org/2022.emnlp-main.598/), 1,107 human scope edits required a changed answer. With the full 224-word allowance, the [joint reader](JONQUIL.md) gave the same answer 720 times. On 443 of those misses the correct answer gained ground relative to the old answer. On 270 it lost ground. Another seven required at least one answer outside the three choices. A shared shift in preferences among yes, no and unknown cannot correct both versions of those last 277 pairs. Some of the 443 shifts may be too small to use reliably.

## How to read the test

Imagine asking whether a permit is required. The original correct response is yes and the edited one is no. If yes leads no by four points before and one point after, the decision never changed. Adding two points to no in **both** versions makes the responses correct, assuming the third option is below both. If the lead grew from four to five, no shared adjustment works. With three possible targets the constraints can also form a triangle. We checked all such cycles with exact integer arithmetic on the saved scores, constructed every feasible adjustment and independently checked every supported group at one width against all distinct count-preserving reassignments of its labels.

Each oracle adjustment gets the answer key for that group. A working system has a single request. It must learn a preference from training cases without seeing the other versions or any of their answers. This distinction rules out treating the following upper bounds as achieved accuracy.

## Where did the signal go?

Each column uses the full set of 1,107 changes. A reader can flip to a wrong answer or be wrong originally. The last column also includes positive shifts in those cases. Twelve pairs require an unsupported label.

| Scores at 224 words | Both correct | Changed | Misses with right direction | Misses with wrong direction | Misses outside choices | Both possible with ideal preference |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary trained reader | 222 | 312 | 502 | 283 | 10 | 751 |
| Joint trained reader | 236 | 387 | 443 | 270 | 7 | 736 |
| Large reader, raw letters | 110 | 236 | 578 | 283 | 10 | 781 |
| [Direct ensemble](LAVENDER.md) | 284 | 363 | 508 | 216 | 10 | 828 |
| Joint ensemble | 285 | 373 | 508 | 216 | 10 | 831 |

The joint trained reader got **21.32%** [18.77, 23.95] right on both versions. Its theoretical limit under this adjustment is 66.49% [63.63, 69.28]. The 736 feasible pairs consist of 236 already right, 443 misses without a flip and 57 other errors. The joint ensemble got 25.75% [22.94, 28.60]. Its ceiling exceeds the trained reader's by 8.58 points [5.88, 11.25]. The direct ensemble is just one actual pair behind the joint ensemble. This gives no evidence that the grouped objective by itself solved the problem.

## The same preference must also work as the display expands

For each of 2,057 questions, count success only when every available version is right. Keep all 33 groups with unsupported answers and all 318 supported groups with a single target class. Of these 2,057 groups, 1,402 include all four versions. The [tables](../results/edelweiss_test_summary.csv) also report this stricter set separately. The last row requires the same preference across all versions **and** all three nonempty widths.

| Display | Trained joint, actual | Trained joint, ideal | Joint ensemble, actual | Joint ensemble, ideal |
|---|---:|---:|---:|---:|
| 48 words | 447 | 1,134 | 540 | 1,242 |
| 112 words | 465 | 1,218 | 596 | 1,406 |
| 224 words | 472 | 1,225 | 584 | 1,432 |
| All three | 300 | 859 | 377 | 931 |

At 224 words the trained reader's limit is 59.55% [57.19, 61.88]. The ensemble's is 69.62% [67.30, 71.78], a difference of 10.06 points [8.06, 12.05]. Even ideal preferences fail on 799 supported groups with the trained reader, or 592 with the ensemble. A further 96 and 165 groups respectively could be handled independently at each level but require incompatible preferences across levels. Exact nesting of source words does not guarantee a consistent answer.

## A numerical qualification

We [traced all repeated token sequences](../results/edelweiss_repeated.csv) under both frozen trained readers. The question alone had identical token IDs in all 2,057 groups. Twelve groups were evaluated at multiple widths in the original batch schedule. Eleven had nonidentical scores, with maximum coordinate differences of 0.01262 or less for ordinary and 0.02630 or less for joint. One ordinary verdict and zero joint verdicts differed. Under identical shapes no repeated input gave different scores. Across the two original evaluation passes, 13 of 2,838 repeated test inputs had divergent scores, out of 32,160 total calls including unique inputs. Development had nine of 426 repeated inputs with divergent scores and one ordinary verdict difference.

Consequently subtracting an actual question-only score is a shared adjustment on **2,046 of 2,057** groups. Allowing every exceptional group to move would change a group rate by at most 11/2,057, or 0.535 points. At most five of 1,107 scope pairs (0.452 points) are exceptions, including one of the primary 443. This bound concerns the assumption of a common question-only score. It does not bound the effects of changing padding on every content view. [Schedule replay](../results/edelweiss_shapes.csv) found 552 test and 586 development sequences per model outside the canonical shape. A [device intervention](../EDELWEISS-DEVICE.md) tests that change separately.

## Scope of this evidence

Exploratory follow-up on previously studied data. The 95% intervals are percentiles from 10,000 paired draws of 700 passages with all their questions and edits kept together. Development used 1,110 requests in 115 passages and evaluation used 7,240 requests in 700 passages. We recovered all earlier comparable decision counts, including the development-selected ensemble weights, and replayed the arithmetic from [public anonymous tallies](../results/edelweiss_test_passages.npz). The [development counts](../results/edelweiss_dev_summary.csv) and [edit data](../results/edelweiss_dev_edits.csv) stay separate. No labels, score differences between versions or fitted oracle offsets belong in the serving input. The immediate testable idea is to train the response to a change separately from the reader's preference for a particular answer, then require a gain over the same features trained directly.
