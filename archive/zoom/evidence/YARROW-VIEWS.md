# Can we keep earlier words and still show all the evidence?

**For these proposed views, nesting itself cost zero potential exact hits.** With the marked phrase revealed only to the evaluator, every complete phrase available somewhere at a given width was also available on a legal nested path. This holds under the original cue rule. It changes under full sentence closure. The larger practical loss for the original reader came from what the proposed excerpts left out.

[Plan](../YARROW-VIEWS.md) · [Proof](../THEORY.md#1023-when-one-nested-path-realizes-every-attainable-success) · [Source checks](YARROW.md) · [All counts](../results/yarrow_test_views_stages.csv) · [Matched comparisons](../results/yarrow_test_views_paired.csv)

## Account for each question once

The following rows are mutually exclusive. They sum to 1,800 at each width on the 60 prior evaluation books. An exact match requires the source words in their original positions. No gain by joining text across a gap is permitted.

| First barrier or outcome | 48 words | 112 | 224 |
|---|---:|---:|---:|
| Phrase unavailable | 299 | 299 | 299 |
| Available but too long | 230 | 7 | 0 |
| Fits alone but cannot retain protected sentences | 86 | 15 | 3 |
| Fits with protection but no proposed view shows it | **306** | **248** | **159** |
| Proposed but cannot survive nesting | 0 | 0 | 0 |
| Available on a nested path but missed by the selected reader | 159 | 160 | 87 |
| **Complete in the actual view** | **720** | **1,071** | **1,252** |

Of the 1,185, 1,479 and 1,498 protected possibilities, a perfect selector restricted to the same menus could attain 879, 1,231 and 1,339. More accurate allocation can therefore matter. Even with perfect allocation, a large fraction of the available words would still be outside the proposed views. On [the earlier 480 development questions](../results/yarrow_val_views_stages.csv) the menu ceilings were 203, 315 and 345 and the selected reader gave 164, 267 and 315. There too the nesting loss was zero.

The claim concerns attainable successes with advance knowledge of the evidence. It does not imply the best predictor for the current width will also be the best predictor of what to show later. It also does not say that **every** successful excerpt can be extended.

## What if every sentence has to remain whole?

At 48, 112 and 224 words, 1,113, 1,473 and 1,498 phrases could fit with every touched sentence kept whole. The same menus offered only 673, 1,116 and 1,284 such successes. Requiring a nested path of entirely whole sentences reduced the attainable counts to 599, 890 and 1,015. Only 1,446 questions even had a complete path of such views. The original selected reader had all sentences whole throughout on 251. It was designed to protect the marked sentences. This diagnostic restricts the old menus, so it is **not** an upper bound on a new reader designed for whole sentences.

## What if the words match but punctuation differs?

On 264 of the 299 questions with no exact phrase, the book contains the same contiguous alphanumeric tokens. Keep each occurrence in a single passage, take the enclosing source words exactly as written, and evaluate the unchanged displays. This is diagnostic only. All differences remain per 1,800 requests. No denominator shrinks.

| Measure | 48 | 112 | 224 |
|---|---:|---:|---:|
| Additional alignments that fit with protection | 190 | 259 | 263 |
| Additional alignments on a viable path | 140 | 217 | 239 |
| Additional alignments shown | 112 | 185 | 218 |
| Combined diagnostic score, selected | 832 | 1,256 | 1,470 |
| Combined diagnostic score, best matched direct | 843 | 1,276 | 1,477 |

Against the best of 16,236 direct alternatives the strict differences were −0.389 [−1.333, −0.056], −0.944 [−1.833, −0.556] and −0.278 [−0.889, −0.167] points. The combined differences were −0.611 [−1.611, −0.056], −1.111 [−2.056, −0.722] and −0.389 [−1.056, −0.222]. Training or evaluating on the extra alignments changes what can be seen. Giving credit for them on its own does not reverse the comparison.

We reselected direct methods within 10,000 paired book draws. The strict gap in the average against the best fixed rule by mean was −0.407 [−0.815, −0.185] points. Against the 12,924 nested alternatives alone it was −0.259 [−0.741, −0.056]. This decomposition is specific to the [MARIGOLD](MARIGOLD.md) menus. Their strongest direct scores are 727, 1,088 and 1,257. The wider historical comparison includes [1,259 at 224](TULIP.md), which remains the stronger target.

All 20,295 settings were recreated twice for every question, with matching historical counts for all 3,653,100 evaluation book × setting × width cells and 974,160 development cells. The [evaluation archive](../results/yarrow_test_views.npz) and [development archive](../results/yarrow_val_views.npz) replay the statistics from counts alone. This is a retrospective measurement. Human agreement about meaning, correct generated answers, and lost negations outside the detector are separate issues.
