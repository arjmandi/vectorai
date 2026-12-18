# Locating the right paragraph before reading the answer

[Article panel](../CARAWAY.md) · [Retrieval](../CARAWAY-LOCATE.md) · [What counts as supported](../CARAWAY-SCOPE.md) · [Field](../THEORY.md#960-source-impulses-on-a-complete-article) · [Paired results](../results/caraway_dev_locator_paired.csv)

**Development only.** A first-place gain on 887 questions disappeared at larger retrieval depths and was uncertain on 2,615 out-of-fold fitting questions. The first position warrants further testing on the separate evaluation pages.

For each matched term, propagate its evidence forward and backward across the article at two decay rates. This can give weight to a paragraph following a relevant heading. It can also point to a passage that merely neighbors the answer. Compare three 160-tree fits using 66 lexical and structural features, 94 including neighboring and rectangular-window scores, and 130 with the transport signals. Use the same candidate set and label for each. Direct summation reproduces transport. Its distinctive ingredient is the additional distance information.

## Selection split

There are 851 article titles and 111,088 candidate spans for these 887 questions. The single human annotation supplies 419 long answers and 305 textual short answers. Nine more supply yes/no decisions. Every positive success below is counted over **all 887** questions. A long success requires the exact interval. The short column requires one proposed candidate to contain every marked span, without answering yet.

| Number proposed | Long, transport | Best direct | All short spans, transport | Best direct |
|---:|---:|---:|---:|---:|
| 1 | 203 | 190 | 157 | 145 |
| 4 | 327 | 321 | 248 | 246 |
| 8 | 370 | 369 | 277 | 275 |
| 16 | 400 | 401 | 293 | 296 |

At one proposal the gains were +1.47 percentage points [0.11, 2.38] for exact long addresses and +1.35 [0.34, 2.26] for containing the short answer. Simultaneous lower bounds across eight comparisons fell to −0.23 and 0.00. A second version of the same transport fit putting top-level passages first tied both wins. The corresponding individual gains over direct controls on the out-of-fold **fitting** questions were −0.11 [−0.92, +0.50] and +0.15 [−0.50, +0.65]. We therefore keep both the full and direct-only comparisons. Each uses 10,000 paired normalized-title draws and reselects its strongest alternative on every draw.

The [common 16-candidate list](../CARAWAY-READ.md) uses only direct controls. It retained 401 of the 419 marked long answers and a parent for 294 of 305 short texts. The [full controls](../results/caraway_dev_locator_controls.csv) include first top-level candidate, BM25, coverage, two window sizes, three learned rankers, rank fusion and top-level variants. The shortlist still has to pay for each read. A parent can be far larger than the reader or display budget.

## The cost of preserving the surrounding sentence

| Allowance | All short spans, no guard | With original cues | With extended cues | With all sentences | Entire long, extended cues |
|---:|---:|---:|---:|---:|---:|
| 48 | 304 | 283 | 251 | 166 | 49 |
| 112 | 305 | 288 | 268 | 234 | 198 |
| 224 | 305 | 301 | 287 | 277 | 334 |

These [limits](../results/caraway_dev_locator_supply.csv) assume an answer key, arbitrary gaps and every location in the page. Closing all touched sentences on the shortest screen rules out 138 otherwise feasible short texts. Mechanical segmentation can run through a table. We measure the original, wider and all-sentence limits separately and count all impossible cases as misses. Positive retrieval is distinct from legal presentation and correct interpretation.

The [official Natural Questions scoring rules](https://github.com/google-research-datasets/natural-questions/blob/master/nq_eval.py) also require deciding when to answer. For scale, [BERTjoint, Table 1](https://arxiv.org/pdf/1901.08634) reports 64.7 long and 52.7 short F1 on development. [RikiNet](https://aclanthology.org/2020.acl-main.604/) reports 74.3 and 57.9 on the hidden test for its single model. Neither is comparable to the conditional candidate recall or early training-shard percentages here. Full answers, refusals, a matching split and the original evaluation unit are required.

## Audit

All 15 fits (three families, each trained once on the complete fitting split and four times with a title fold held out) reproduced exactly. All rankings and source observations were recomputed for the 1,534,614 released candidate records including excluded training examples. The compact [source boundary index](../results/caraway_scope.csv) covers 85,746,506 words, including 54,129,165 on evaluation. We independently rebuilt the original guard on 334 pages. Public [counts](../results/caraway_dev_locator.npz) are anonymous title totals sorted by their pattern of outcomes. They support recalculating the comparisons without sharing source text, questions, addresses or per-token logits.
