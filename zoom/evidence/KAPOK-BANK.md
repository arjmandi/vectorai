# Can the right source words survive proposal generation?

**There is enough room to improve upon the earlier exact answers, conditional on choosing the right location.** The complete bank has a correct quotation for 2,568 of the 7,830 questions. Only a grader with access to the references knows which of its 1,308,267 distinct proposals to choose. The best existing direct predictor can fit a correct proposed answer at 48, 112 and 224 words on 1,354, 1,430 and 1,514 questions. The corresponding upper limits with this bank are 2,245, 2,346 and 2,473. The differences are opportunities, not achieved improvements.

[Question](../KAPOK.md) · [Frozen proposals](../KAPOK-BANK.md) · [Earlier limits](JUTE.md) · [All results](../results/kapok_eval_ceilings.csv) · [Candidate counts](../results/kapok_eval_votes.csv) · [Paired uncertainty](../results/kapok_eval_bounds.csv)

## Which additional observations matter?

Use two list readers, four single-answer readers and a derived average of the four. The unmarked source windows are identical. A list reader nominates the best answer of each feasible length in every window. A single-answer reader can put forward its two best locations per window, even if they overlap. Merge identical physical answers, including their component boundaries. Identical words elsewhere do not earn credit. Every hit must match a single complete acceptable annotation at its original token positions. Keep the 198 questions with only multi-component literal alternatives as a separate diagnostic.

| Available choices | Exact | Fit 48 | Fit 112 | Fit 224 | Exact on required lists |
|---|---:|---:|---:|---:|---:|
| Structured list reader | 2,203 | 1,915 | 2,001 | 2,116 | 71 |
| Both list readers | 2,258 | 1,961 | 2,048 | 2,167 | 72 |
| Four single readers, first choices | 2,241 | 1,956 | 2,041 | 2,153 | 0 |
| Four single readers, first two | 2,458 | 2,152 | 2,247 | 2,368 | 0 |
| Four single readers and their average, first two | 2,465 | 2,159 | 2,254 | 2,375 | 0 |
| Both families, leading choices including average | 2,404 | 2,093 | 2,187 | 2,310 | 72 |
| Both families, first two excluding average | 2,564 | 2,241 | 2,342 | 2,469 | 72 |
| Full union | 2,568 | 2,245 | 2,346 | 2,473 | 72 |
| Any legal answer in an observed window | 3,058 | 2,675 | 2,802 | 2,935 | 144 |

All columns count questions, before abstention. Each display must preserve contours of the wider protected sentences and original tokens. Use at most three excerpts. The screen columns ask if a complete acceptable proposal **could** fit, before laying out any actual screen. The final row permits all spans up to 30 WordPieces per component and at most six components in one window.

Adding the four readers and their average to the two list readers makes 310 more answers available, or +3.96 points [3.53, 4.39]. Of these, 164 require the second rank of a single proposal, +2.09 [1.78, 2.41]. The average adds only four when both ranks are used. Relative to the leading choices, the extra possibilities that fit rise by 152, 159 and 163. With both ranks, 490 answers remain absent despite being possible in the windows, +6.26 [5.70, 6.82] for unconstrained choice. All estimates use 10,000 paired normalized-title draws and all 7,830 questions. The [tables](../results/kapok_eval_bounds.csv) also show five-measure simultaneous limits for each contrast.

## A location cannot be replaced by its spelling

Of 2,652,690 nominations, 1,308,267 distinct sets of addresses remain. Just 3,674 of these proposals are acceptable. This is possible on 2,568 questions since multiple voters can give different accepted locations on one question.

* **Repeated wording.** Exactly 69,525 proposals have the same component-by-component visible words as a different proposal on that page. These contain 1,584 correct choices on 1,196 questions. Removing all such proposals loses every correct option on 902 questions. Removing repeated window nominations would have a different effect.
* **Multiple readers.** At least two of the six readers independently nominate 457,262 proposals at the same physical addresses. These supply 2,446 of the 2,568 possible hits. Agreement is useful evidence but a mandatory agreement rule loses 122. The readers have shared training and are statistically dependent. The score average is excluded from this reader count.
* **Multiple windows.** Requiring two nominating windows leaves just 284 questions with a possible correct choice. An answer available in a single window can still have strong reader agreement.
* **Lists.** The union can recover 72 of 198 required lists and fit 60, 65 and 70. Of the 126 missing, 54 have no legal location under the observed constraints and 72 have one outside the bank. Reranking cannot solve those cases.

## How independent is this diagnostic?

In the earlier 4,177-question overlap group the union has 2,541 exact hits out of 3,253 questions with accepted text. Among the 3,653 others it has 27 of 87. The remaining questions still count. Requiring two positive short-answer judgements while allowing different addresses matters. A question with no qualifying literal answer cannot yield literal credit.

The [fitting bank](../results/kapok_fit_ceilings.csv) has 580 possible hits among 2,615 questions. The [selection bank](../results/kapok_val_ceilings.csv) has 209 among 887. Each has one voter per question. All three groups were present on the ALMOND training exclusion list by normalized title, question and page prefix. No tokenized prompt matched the CUMIN training or diagnostic prompt hashes. These checks do not exclude pretraining familiarity, aliases or earlier exposure to this benchmark. The selection and evaluation panels have been used repeatedly.

Each private bank was built twice from fixed reader observations, with direct checks of every previous count winner. The two list arms also recovered the earlier normalized-title totals for individual windows and legal support. After rereading all questions, the title aggregates alone reproduced all tables. A [new predictive study](../KAPOK-RESPONSE.md) will test whether a distribution over locations can select the right answer without a reference.

[Proposal extraction](../src/kapok.py) · [Record verification](../src/kapok_bank.py) · [Reference-only comparisons](../src/kapok_grade.py) · [Evaluation digests](../results/kapok_eval_bank.csv) · [Anonymous title counts](../results/kapok_eval_titles.npz)
