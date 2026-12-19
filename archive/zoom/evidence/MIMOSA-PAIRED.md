# Can finer span resolution beat the stronger reader of openings?

[Settings fixed before grading](../MIMOSA-VIEWS.md) · [Raw book counts](MIMOSA-BOOKS.md) · [All comparisons](../results/mimosa_paired.csv) · [Search certificates](../results/mimosa_test_proof.csv) · [Opening controls](SYCAMORE.md)

**The full distribution lost to the stronger controls on all three screens.** The same aligned transport forecast, whole sentences and joint decision used for the resolution test recovered 700, 1,105 and 1,271 complete quotations. These are exploratory comparisons on 1,800 requests in 60 known books. All 299 missing quotations stay in the denominator. The 480 MIMOSA settings were fixed before this comparison.

| Display | Full forecast | Best eligible competitor | Difference in percentage points, paired 95% interval |
|---|---:|---:|---:|
| 48 words | 700 | 784 | −4.67 [−6.61, −3.33] |
| 112 words | 1,105 | 1,139 | −1.89 [−3.78, −0.94] |
| 224 words | 1,271 | 1,285 | −0.78 [−2.44, −0.28] |
| All three, sum of counts and mean difference | 3,076 | 3,208 | −2.44 [−3.91, −1.83] |

The pool includes earlier field policies as well as direct controls. It contains 23,235 registered settings. The 224-word winner uses a previous field with independent views. The strongest direct result in the [opening study](SYCAMORE.md) was 1,283. Even that narrower comparison leaves a deficit of 12 at 224 words. Weights come from 10,000 paired book draws, with the strongest alternative reselected per draw and per width. The counts above use the observed books once.

## What changed as more of the forecast became available?

| Spans retained per question | Distinct sentence intervals over all requests | Calls to the placement solver | Search gaps remaining | Complete quotations over three widths |
|---|---:|---:|---:|---:|
| Up to 16 | 18,078 | 3,054 | 0 | 2,969 |
| Up to 1,024 | 403,474 | 21,519 | 0 | 3,075 |
| All | 1,741,251 | 59,757 | 11 | 3,076 |

The full forecast earned one additional hit for 38,238 extra solver calls beyond the middle setting. Those calls have varying costs. This is a count of one stage, with all original neural observations already available. Eleven full-resolution searches exhausted their budget and kept their feasible answers. Neither settling all eleven nor permitting a different display for each of those requests can close the 84-hit short-screen deficit.

At the same resolution the comparison with the corresponding direct endpoint model gave +0.35 [−0.06, 0.78] points across widths. Permitting each width to choose independently would add ten hits while dropping earlier words for 1,469 requests. Exact quotation recovery remains distinct from the ability to preserve meaning, answer a question correctly or reduce the price of reading the book.
