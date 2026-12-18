# Does observing the opening of a quotation help us select its words?

[Probes](../HAZEL-READ.md) · [Reader design](../SYCAMORE-FIT.md) · [Comparison rules](../SYCAMORE-DECISION.md) · [Choice on 16 books](SYCAMORE-CHOICE.md) · [Paired results](../results/sycamore_paired.csv) · [All scores](../results/sycamore_scores.csv)

**Reading a longer opening helped. Direct readers also got that information, and they won.** Among 1,800 requests on 60 familiar novels, the selected method found 73 more complete quotations across the three screens than the strongest previous methods. When the same model readings were given to 480 new direct controls, the selected method fell 58 quotations behind. The short screen accounted for 40 of that deficit.

## Which words appeared?

The 48-word view keeps the same question and source record as the 112- and 224-word views. A success requires showing a complete reference phrase in the original source. All 299 requests without an exact match anywhere in the available text remain in every denominator. The comparisons are exploratory because earlier work used these books.

| Complete references out of 1,800 | 48 words | 112 words | 224 words |
|---|---:|---:|---:|
| Selected field with whole sentences | **744** | **1,127** | **1,277** |
| Direct whole-sentence reader selected on development | 750 | 1,128 | 1,278 |
| Best across 192 nested whole-sentence direct settings per width | 752 | 1,139 | 1,283 |
| Best among 22,095 earlier settings per width | 728 | 1,088 | 1,259 |
| Best including 480 new direct settings per width | 784 | 1,139 | 1,283 |
| Selected alternative protecting specified cue sentences | 778 | 1,131 | 1,277 |
| Same model as the primary, independent widths | 745 | 1,132 | 1,278 |

All three strongest direct outcomes in the primary comparison can be reached with nested views. At 48 words the winner permits partial sentences outside the protected set. Restricting the comparison to readers that keep every sentence intact still puts the selected field behind at every width. Without any protection a diagnostic scored 807 on the first screen. It is excluded from selection. These conditions do not establish that all semantic qualifications or negations survived.

| Selected reader minus the best per width, percentage points | 48 words | 112 words | 224 words | Mean |
|---|---:|---:|---:|---:|
| Earlier only | +0.89 [−1.11, 2.39] | +2.17 [0.61, 3.39] | +1.00 [−0.17, 1.78] | +1.35 [0.15, 2.13] |
| Earlier and new direct | −2.22 [−3.44, −1.50] | −0.67 [−1.89, −0.33] | −0.33 [−1.11, 0.00] | −1.07 [−1.85, −0.87] |

The 95% intervals use 10,000 paired resamples of the 60 books. Each draw reselects competitors, with exact outcome duplicates merged only for the maximum. Simultaneous intervals and comparisons to a single rule across widths are in the [paired table](../results/sycamore_paired.csv). Even that single-rule comparison gives −1.00 [−1.56, −0.57] on average.

## What did the extra reading buy?

Hold the solver, sentence rule, regional weighting and fitting objective fixed. These are secondary comparisons.

| Available observations | 48 | 112 | 224 | Change in mean recovery relative to the preceding row |
|---|---:|---:|---:|---:|
| Opening token | 700 | 1,086 | 1,270 | — |
| Branches through six opening tokens | 736 | 1,137 | 1,282 | +1.83 [1.00, 2.70] |
| Also measure possible stopping points | 744 | 1,127 | 1,277 | −0.13 [−0.63, 0.39] |

Deeper openings improved the first two screens by 2.00 [0.67, 3.44] and 2.83 [1.56, 4.11] points. The benefit at 224 words was uncertain at 0.67 [−0.22, 1.56]. Obtaining the stopping measurements cost 6,023 of the 23,267 [recorded seconds](../results/hazel_test_clock.csv). These are elapsed times on the shared machine, with overlapping work and without the cost of the other stages. No deployed service ratio follows.

## What was checked?

* The [reading records](../results/hazel_test_read.csv) include 2,096,880 input tokens, 1,390,556 word openings, 342,169 branches, 1,727,436 scored continuations on those branches and 499,108 valid end measurements from 506,565 attempts. The other 7,457 attempts stayed in the accounting.
* The [repeat checks](../results/hazel_test_control.csv) reloaded all books and re-read one request per book. The two scoring routes agreed on preferred legal tokens in 120 branch tests across 21,556 candidate scores, and on 614 end comparisons. Scores were numerically different, with a largest log difference of about 1.16. Changing a sibling left the unrelated scores unchanged in the probes.
* The [display records](../results/sycamore_test_views.csv) include 3,893,400 displays and 12,136,063 source runs, counting the extra diagnostic. The [graded bank](../results/sycamore_test_books.npz) preserves all book totals. The primary dropped no earlier positions, broke no protected boundaries and cut no sentences under the registered splitter. Twelve first screens were empty and counted as failures. Independent screens dropped earlier words on 1,049 requests.
* The [optimization bounds](../results/sycamore_certificate.csv) closed on 1,799 requests for the selected method. The remaining request kept its feasible result at the fixed search limit of 128. Its objective gap was 9,191,148 units at scale $2^{30}$. Even a different answer on that one request cannot close the observed short-screen deficit of 40. An optimal placement for an inaccurate forecast can still miss the correct words.

Preserve the longer-opening direct control in future comparisons. The most useful next test in this series is whether deciding which sentences matter before predicting their exact internal cut points helps on the short screen.
