# Does the flexible reader generalize?

**The advantage of sharing words between answers transferred to two new datasets. The advantage of a specific equation did not.** With the same document budget the protected policy added 474 complete displays on contracts and 197 on reading comprehension. On the latter, it lost 42 first hits on net. The intervals for the gains in complete evidence both clear five percentage points after adjustment.

[Design before grading](../TRANSFER-ZOOM.md) · [Prediction rules](../TRANSFER-ZOOM-FIT.md) · [Engineering proof](../THEORY.md#307-remove-dominated-blocks-while-keeping-the-probability-of-omissions) · [Code](../src/transfer_display.py) · [Tests](../tests/test_checklists.py)

## What is new here?

The previous experiment learned how strongly to protect a first hit on a different 17-statement inventory. Here the [chosen policy](../output/retain.json) and its direct competitor retain those settings. A new estimator on each task predicts which source positions to show. The planner is shared. Each question keeps its own expanding list of excerpts, with prior selections locked. Each answer may take up to four times the fixed allowance. Each document and level must respect the total actually spent by the fixed rule. Words in overlapping answers are charged each time. The primary metric counts questions with **every** marked source present, evaluated at three widths. The first-hit measure asks whether **at least one whole annotation** is visible at the smallest width.

| Official split and measurement | Fixed | Protected | Difference in points | Adjusted 95% interval |
|---|---:|---:|---:|---:|
| CUAD complete, out of 3,732 | 2,265 | 2,739 | +12.70 | +10.54 to +14.79 |
| CUAD first hit, out of 1,244 | 680 | 879 | +16.00 | +11.24 to +20.64 |
| MultiRC complete, out of 2,859 | 1,303 | 1,500 | +6.89 | +5.33 to +8.46 |
| MultiRC first hit, out of 953 | 759 | 717 | −4.41 | −7.29 to −1.48 |

[Contract differences](../results/checklist_cuad_test_effects.csv) · [MultiRC differences](../results/checklist_multirc_test_effects.csv). We paired 10,000 resamples of documents and adjusted for eight primary tests. The resampling treats a document as the cluster. It cannot cover training uncertainty, recurring templates, test exposure of downloaded weights or new domains. None of the test source texts matched a case-folded whitespace-normalized training or development text exactly. Near duplicates are still possible.

## The other four primary contrasts

| Change in complete coverage for the protected policy | Change in points | Adjusted 95% interval |
|---|---:|---:|
| CUAD versus unprotected | −0.48 | −0.88 to −0.14 |
| CUAD versus matched direct | −1.05 | −1.75 to −0.41 |
| MultiRC versus unprotected | −3.08 | −4.04 to −2.18 |
| MultiRC versus matched direct | −0.10 | −0.59 to +0.40 |

On CUAD the price of first-view protection stayed inside the intended one-point limit. A different first-display objective using the same evidence, floor and later decisions still beat the proposed one. On MultiRC the main first-hit estimate missed the intended two-point tolerance versus fixed. Its interval includes the tolerance boundary. The loss of coverage versus the unprotected rule exceeded one point. Neither dataset supports a specific superiority claim.

## CUAD and the missing clause

Use the [authors' split](https://github.com/The-Atticus-Project/cuad/tree/67faa0e6023b04fcaae6cc09497ab00e5d63a2a2) of [CUAD](https://arxiv.org/abs/2103.06268) with 41 questions on each of 102 contracts. There are 1,244 questions with marked text and 2,938 without it. Use [Tekin's saved candidate lists](https://arxiv.org/abs/2609.13274v1) from a public RoBERTa checkpoint. Their file identifies the source by hash. Verify the input, discard reference-bearing fields and duplicates, then learn membership from proposal overlap, confidence, location and category on the 62 available training contracts. That release has retrospective test access and uncertain checkpoint exposure. This is a downstream comparison using archived model outputs. No time spent on the upstream 140,359 test windows is included. We evaluate visible evidence in a word budget, which differs from the original extraction score. No conclusion about real contract review follows.

The sources contain 726,811 whitespace words. Break them every eight words, using the true final size. A whole clause requires every block touched by its annotated nonspace characters. In aggregate 12,396 of 14,969 required block and question pairs fell inside at least one proposed interval after block alignment. Selecting every proposal would cover all requirements on 1,070 of the 1,244 positive questions. We let other blocks compete too. [Per-document diagnostics](../results/checklist_cuad_test_ranking.csv) give mean within-document average precision of 67.54% after fitting versus 54.84% for the raw best covering confidence.

[Coverage table](../results/checklist_cuad_test_scores.csv). At 48, 112 and 224 words the protected reader used **1,590,990** words against **1,591,091** fixed, including 845,835 versus 1,114,899 spent on silent questions. Complete coverage of multi-span questions rose from 31.19% to 50.21%. At the first level, touching at least one required block occurred 1,132 times. A complete clause appeared only 879 times. That gap of **253** is why a short excerpt should distinguish a pointer from evidence. A plain additive log objective achieved 76.23% overall and 82.56% first hits. It also left 80 positive questions empty at the first level. This comparison is descriptive.

## MultiRC and the missing partner

Use the [ERASER](https://aclanthology.org/2020.acl-main.408/) release of [MultiRC](https://aclanthology.org/N18-1023/). Each question has one consistent set of required sentences across answer variants. Discard all possible answers and classification labels. On the 400 training documents, use [BGE](https://huggingface.co/BAAI/bge-small-en-v1.5) features, [MiniLM](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) pair ratings and lexical and neighboring cues. We checked the pipeline on 56 validation documents. The 83 test documents have 953 questions requiring 2,204 sentences. The [first four choices](../results/checklist_multirc_test_ranking.csv) contained all evidence 397 times for raw BGE, 434 times for MiniLM alone, 571 times for a learned reader without MiniLM, and 586 times with both. This is a custom question-only evidence task. It does not evaluate answer classification.

[Coverage table](../results/checklist_multirc_test_scores.csv). At 32, 64 and 128 words, the protected reader used 199,289 words versus 199,553 for fixed. Complete views rose on 302 requests and fell on 105. At the smallest setting complete answers rose from 118 to 216 but first hits were lost 84 times and gained only 42 times. The policy left 14 questions empty versus 15 for fixed. Most of the problem is **which** sentence to show. A reader forewarned of the answers could complete 248 first views under the original caps and up to 609 with a flexible allocation. The unprotected policy completed 291 first views while leaving 361 blank.

Omitting the pair model avoids [13,564 cross-encoder inputs](../results/checklist_test_encoding.csv). Under that variant the protected reader completed 1,488 displays versus 1,500 with both encoders. Actual fixed bills differ slightly because the chosen sentence lengths change. This comparison suggests an opportunity for sharing work. It does not establish a speed ratio between complete services.

**Next question.** A known floor on a predicted hit is a weak proxy for one complete piece of useful evidence. The [mathematical distinction](../THEORY.md#308-a-first-hit-depends-on-the-unit-of-evidence) suggests modeling the relationships among sentences and the boundaries of entire clauses. These test results are now visible. Redesigns on the same panels must be labeled as follow-ups.
