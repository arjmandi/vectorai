# Can a reader use what semantic zoom uncovers?

[First test](../TURN.md) · [Meaning and abstention](../TURN-MEANING.md) · [New question and length control](../TURN-BRIEF.md) · [Evidence selection](SCROLL.md)

The first test has a sharp separation between finding and answering. On 19 complete novels the number of questions with every marked source in view went from **65 to 103** as the allowed reading grew. The number of exact answers stayed at **17**. To distinguish an evidence failure from a response format failure we repeated the generation exercise on fresh questions with a concise response instruction, replacing the extra text in one arm with passages from the same book.

## 1. What happens to the first 228 questions?

Each title contributes three questions at each of four levels of difficulty defined by the required number of supports. The first 76 questions formed the [original primary panel](../results/turn_test1.csv). Two further waves used the next two hash positions in each cell. Each new view adds intact paragraphs while keeping the earlier view. Within an addition the paragraphs are in book order. Original positions accompany the excerpts. Only exact input token prefixes carry over between generations. The model never reads its own previous answer in the next prompt. Qwen3 4B Instruct 2507, four-bit, generates greedily up to 80 output tokens.

| Words allowed | All sources | Mean fraction shown | F1 | Exact | Abstained | Mean answer words | Generation to here |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 65 | 49.71% | 23.27 | 17 | 21 | 29.0 | 2.75 s |
| 512 | 78 | 57.02% | 23.23 | 17 | 13 | 31.6 | 5.37 s |
| 1,024 | 101 | 68.53% | 23.03 | 17 | 5 | 37.5 | 9.47 s |
| 1,536 | 103 | 70.72% | 22.84 | 17 | 4 | 39.1 | 13.85 s |

[All waves together](../results/turn_pool3.csv) · [Paired uncertainty](../results/turn_pool3_diff.csv) · [Changing which questions succeed](../results/turn_test1_shifts.csv). The 16.67 point gain in complete evidence has a 95% title interval of 12.72 to 20.61. Answer F1 changed by −0.43 [−2.62, 1.59]. Of 38 newly complete questions, 13 improved, 12 deteriorated and 13 tied on F1. The count of exact answers within this group stayed at two. A model with no supplied passage scored 8.35 F1. A separate prompt with the reference snippets and no correct answer supplied scored 31.28. That result diagnoses how this particular generator reads directly supplied evidence.

**Four answers cost more than one.** On the first 76, generating the four views with fresh inputs each time took 23.17 seconds per question. Reusing the identical input prefix reduced this to 13.69 seconds. Reordering every view into book order and retaining what remained shareable took 21.38 seconds. A single generation at the last level took 9.56 seconds. A reader who wants only the final answer has no reason to pay for the first three. Across all 228, charging the incremental passage service raises the cumulative generation time of 13.85 to 13.98 seconds. Charging the full allocated amount gives 15.50. These last totals combine separately timed work.

## 2. Could the overlap measure have missed a real improvement?

The [semantic check](../results/turn_vote_diff.csv) compares generated and reference answers alone using [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) cosine and the smaller of two directional entailment probabilities from [mDeBERTa](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli). Abstention earns zero positive credit. For fragments, omission of the question can make both tests unreliable. These scores provide no human judgment of correctness.

| Final minus initial | All 228 | 206 answered at both ends |
|---|---:|---:|
| F1 points | −0.43 [−2.61, 1.58] | −1.60 [−3.91, 0.59] |
| Cosine | +0.0330 [0.0021, 0.0660] | −0.0004 [−0.0248, 0.0226] |
| Two-way support | +0.0084 [−0.0150, 0.0334] | +0.0064 [−0.0189, 0.0339] |

The interval for F1 here uses the separate 5,000-draw meaning analysis. A vote over the four existing answers raised F1 to 24.37. The estimated change in two-way support was −0.0020 [−0.0207, 0.0168]. Choosing the best of the answers with the answer key could have reached 29.65. The vote failed the stated requirement that **both** semantic signals improve and persist among shared non-abstentions. This suggests two possible interventions. Give the generator a clearer answer format. Test the value of the added words separately from the effect of longer input.

## 3. Fresh questions and two direct controls

The [new panel](../results/brief_panel.csv) uses the fourth to sixth eligible question per title and difficulty. It contains **228 further questions** on the same 19 books. The retrieval system had seen these works and its offline rankings had been evaluated. These questions are new to this generation comparison. We ran **ten generations per question**, with four levels for the previous format and four with the new instruction. The generator is asked for a short phrase, usually eight words or fewer, with all necessary details, qualifications and negations. There is no word truncation, no reference answer in a prompt and no reduction of the 80-token limit.

The ninth answer uses the marked snippets. The tenth keeps the first view unchanged, then fills the same space with whole paragraphs of the same book, excluding the chosen and marked sources. A [subset-sum construction](../src/turn_brief.py) matched the number of paragraphs in every one of the [684 additions](../results/brief_replacement.csv) and exactly matched word totals on 681. The three remaining additions each fell one word short. Excluding marked sources uses information that would be unavailable in deployment. Unmarked relevant text can survive, and replacements can actively distract. A win over the replacement alone would not demonstrate improvement over the initial view.

## 4. What changed on the 228 fresh questions?

**The clear gain came from asking for a precise answer.** With the exact same long context on each question, concise answers raised F1 by 9.74 points. The chosen additional passages helped compared with an equal amount of replacement text. The case for an improvement over the original concise view narrowly missed the preset threshold.

| Main contrast for concise answers at 1,536 words | Control F1 | New F1 | Change | Adjusted interval | Better / worse / tied |
|---|---:|---:|---:|---:|---:|
| Original format, same passages | 20.45 | 30.19 | +9.74 | +6.36 to +13.77 | 115 / 64 / 49 |
| Same format, initial 256 words | 27.00 | 30.19 | +3.19 | −0.27 to +6.87 | 78 / 58 / 92 |
| Same format, matched replacements | 26.16 | 30.19 | +4.03 | +0.31 to +7.42 | 85 / 56 / 87 |

[Paired title intervals](../results/brief_all_diff.csv), 10,000 draws, seed 5531. Bonferroni two-sided protection for the three prespecified contrasts. The unadjusted interval for the second was +0.32 to +6.15. In the original format, adding words gained 0.18 points. The difference in the two expansion effects was +3.01 [−0.63, +6.86] under the same interval width. We cannot conclude that the shorter instruction makes zoom itself more effective. The instruction actually used 10 more input tokens. It asked for fewer output words.

| New waves | Difference from original format | Difference from 256 | Difference from replacements |
|---|---:|---:|---:|
| [Fourth draw](../results/brief_book4_diff.csv) | +12.07 | +1.34 | +1.24 |
| [Fifth draw](../results/brief_book5_diff.csv) | +9.20 | +5.68 | +4.22 |
| [Sixth draw](../results/brief_book6_diff.csv) | +7.97 | +2.54 | +6.62 |

Each wave includes 76 questions and uses all 19 books. The estimates share books and should not be treated as independent replications with new works.

### Which questions would we like to expand?

| Concise format | 256 | 512 | 1,024 | 1,536 |
|---|---:|---:|---:|---:|
| Complete evidence, count | 64 | 79 | 92 | 102 |
| F1 | 27.00 | 29.01 | 29.49 | 30.19 |
| Exact answers, count | 20 | 24 | 22 | 22 |
| F1 with every marked source present, zeros otherwise | 12.45 | 14.71 | 16.12 | 17.35 |
| Reference occurs in a single passage, normalized | 25.88% | 27.63% | 29.82% | 29.82% |
| Best F1 with one excerpt and an answer key | 55.75 | 58.99 | 64.07 | 64.55 |
| Generation seconds to reach the view | 2.11 | 4.00 | 7.13 | 10.43 |

[Averages, difficulty groups and extractive bounds](../results/brief_all.csv) · [Per-title means](../results/brief_all_titles.csv). The marked-source prompt in this format scored 36.75 F1. The amount of evidence and the reader's ability to reason from it impose different limitations. A copying ceiling uses the correct answer for scoring and does not limit free generation. Even a passage containing the right words can have the wrong meaning.

- The **38 newly complete** questions gained 10.11 F1 points [2.96, 17.21]. Eighteen improved and nine worsened. The **64 already complete** questions lost 1.89 [−6.36, 2.36]. The **126 still incomplete** questions gained 3.68 [−0.17, 7.38]. These three groups are defined using the answer key. A live reader cannot directly use them. The 38 in this panel are entirely different from the first study's 38.
- A cosine comparison gained 0.055 [0.027, 0.085] overall and 0.046 [0.020, 0.073] among the 219 answered at both ends. Two-way entailment gained 0.018 [−0.009, 0.048] and 0.017 [−0.013, 0.048] respectively. Estimated maximum contradiction probability fell by 0.046 [0.012, 0.078] across all cases. These are nominal supporting intervals. The requirement for improved meaning on **both** measures remains open.
- With whole-answer F1 gated on having all required evidence, the change in the average over the full panel was +4.89 points [2.96, 6.78]. Changes in which passages are included can move that score even if the answer does not change.

### Where time went

Across all four successive completions the concise arm generated a mean 45.57 tokens per question, down from 173.59. At the final level, 67 outputs in the original arm reached the token limit and no concise ones did. Mean answer length fell from 38.22 words to 7.11, with the references averaging 7.71. Generation took 10.43 seconds instead of 13.31, a 1.28× ratio [1.25, 1.30]. Adding the separately timed warm passage work gives 10.56 and 13.45. Charging the full allocated passage work gives 12.09 and 14.97. Neither meets the twofold goal. The sum of times to the first token was 9.39 seconds in the shorter-output arm. Selecting fewer inputs before generation is an opportunity to save considerably more.

**Comparison with the literature.** The [original benchmark](https://novelhopqa.github.io/) evaluates accuracy with 64k, 96k and 128k token excerpts. [Li and colleagues, Table 1](https://arxiv.org/html/2605.06416v1#S4.T1), report 37.0 F1 for query-only retrieval with DS-V3.2 and 38.7 for their signature-conditioned system. These are useful reference points for the problem. Our local 19-book subset, word budgets, retrieval, model and scoring protocol differ. We have no matched rerun of either large system. The paired comparison here concerns a change to the reader and the evidence it receives.
