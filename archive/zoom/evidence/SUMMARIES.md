# Can the first view become a faithful longer one?

**Keep two promises separate.** A progressive excerpt can retain each highlighted source word as a reader opens more detail. A good editor may need to rewrite the first sentence to supply a better account. In 312 pairs of expert summaries, **zero** complete short headlines could be embedded word for word, in order, within the corresponding longer account after normalization. This makes exact word retention a restrictive definition of how meaning should persist.

## 1. What an ideal writer could achieve

The [Multi-LexSum experiment](../ACCOUNTS.md) begins with a long expert account. The short and tiny human summaries are held out. We do not give the system all the original filings. Among the 908 test cases, 616 have a short account and 312 have both short and tiny versions. The requested limits are 48 and 144 whitespace words. A later source view has no word limit. At equal weight across the two abridgments, what is the best possible result **if an optimizer is given both reference answers**?

| Permitted output on the same 312 cases | Rechoose at each level | Retain every earlier address | Cost of retention |
|---|---:|---:|---:|
| Any ordered collection of whole sentences | 43.12 | 41.98 | 1.14 points |
| One uninterrupted word interval at each level | 45.36 | 42.81 | 2.56 points |
| One uninterrupted run of whole sentences | 37.35 | 34.59 | 2.75 points |

These are upper bounds for ordinary ROUGE-L within the indicated families. They are unavailable to an actual reader. The [first optimizer](../results/accounts_test_oracle.csv) searches the space of sentence combinations. The [window optimizer](../results/coherent_expert.csv) uses the maximum over every contained shorter interval. Fix the inner interval first and the sentence-constrained result falls to 31.27. Fix the outer first and it reaches 32.68. Even a perfect choice at one scale need not extend well. The [paired loss for whole windows](../results/coherent_expert_diff.csv) was 2.75 points (95% interval 2.42 to 3.09).

The higher word-window ceiling has a substantial readability cost. Its first view starts inside a sentence on **95.83%** of cases. None of the 312 optimal window pairs selected by that solver had all boundaries at sentence edges. Tie choices can matter. A larger vocabulary of fragments is an opportunity to game word matching.

A second [ordered matching analysis](../COMMITMENT.md) uses a deliberately different metric, normalized whitespace words as both score units and costs. On average, only 45.01% of the tiny words survive in order in the short reference. At least 11.70 words per case must be inserted on average to preserve the entire tiny version while also containing the short version. All the tiny words survive on 0/312 expert pairs and [15/312 independently generated pairs](../results/commitment_draft_source.csv). These are tests of subsequences. Synonyms and genuine paraphrases can fail them.

Given both targets, a [joint word optimizer](../results/commitment_expert.csv) reaches 76.35 versus 77.75 separately at the two limits. The tiny view averages 12.71 words in 8.01 runs and the longer view 84.97 words in 27.46 runs. These are **not comparable to ordinary ROUGE-L** in the table. The calculation shows exactly how permissive the output family would have to become. [Proofs and algorithms, §§79–80](../THEORY.md) · [Overlap data](../results/commitment_expert_source.csv) · [Differences](../results/commitment_expert_diff.csv).

## 2. Which real writer wins?

Use the [authors' released models](https://github.com/multilexsum/dataset#trained-models) for long-to-tiny and long-to-short generation. The [source paper](https://arxiv.org/pdf/2206.10883#page=8) reports its own results, including different processing details. We ran both actual checkpoints with their generation settings on the same corresponding inputs. There is a 1,024 subword input limit. About 28.2% of tiny and 26.6% of short inputs reached it. The quoted excerpts can access the entire long account. This is a practical systems comparison.

| Writer | Tiny, 312 | Short, 616 | Equal level weight | Exact source addresses |
|---|---:|---:|---:|---|
| Released PEGASUS and BART | 25.83 | 42.47 | 34.15 | No |
| Same outputs clipped to word limits | **25.84** | 42.59 | **34.22** | No |
| Direct features, nested excerpts | 22.67 | 44.33 | 33.50 | Yes |
| Nested excerpts with graph propagation | 22.03 | 44.37 | 33.20 | Yes |
| Three-word protection with qualifier rules | 21.41 | 43.72 | 32.57 | Yes |
| Both drafts guide a nested source selection | 21.66 | 44.32 | 32.99 | Yes |
| BART as the only guide, validation-selected rule | 22.00 | **44.57** | 33.28 | Yes |

Numbers are unstemmed ROUGE-L F1 points. In the equal-level column, each case with both references contributes to both level means. Paired-case results are separate. One PEGASUS and 105 BART outputs exceeded the corresponding limits. Clipping is an after-the-fact control and can break a sentence. [Generation and word caps](../results/released.csv) · [Controls](../results/draft_test.csv) · [Timing](../results/released_time.csv).

**The result changes with the requested level.** Against the clipped generators the graph reader gained 1.77 points on the short account (+0.80 to +2.78) and lost 3.81 points on the tiny account (−5.35 to −2.34). The overall difference was −1.02 (−1.90 to −0.12). On only the 312 cases with both references it was −1.99 (−3.04 to −0.95). [Paired comparisons](../results/released_diff.csv). The best short score in the table comes from a follow-up that has seen earlier test results. No general win is claimed.

**Why keep a separate source path?** The generator can introduce a number that never occurred in that literal form. The strict check flagged 2/312 and 13/616 raw generated outputs. This includes alternate formatting. An excerpt can have the opposite defect. In 388 of 616 longer graph views a displayed sentence was missing at least one of the specified cue words relevant to the check. The [repair](../CORE.md) preserves required cues within each included sentence and strives to retain a designated phrase of up to three words per originally selected sentence. It kept every designated phrase on [306/312 and 609/616](../results/core_test_kept.csv) cases. A sentence may still be omitted entirely. Correct scope, identification of the speaker and truth do not follow from these checks.

## 3. Can AI drafts guide a field of real words?

[The bridge](../BRIDGE.md) computes a distribution over increasing matches of words from a frozen draft to source positions. It rewards adjacent runs, sums the mass of all admissible alignments and uses derivatives of the log sum as inclusion probabilities. A second optimizer turns these into budgeted source excerpts, preserving tracked qualifications and nesting. Only source positions and the display order are needed later. The correspondence can be computed without enumerating exponentially many alignments. See [§77](../THEORY.md) and [the implementation](../native/draft.cpp).

The metric matters. At equal level weight the two-draft method lost 1.23 ROUGE-L points against the clipped drafts (−1.96 to −0.50). It scored 0.7182 with the independent [all-MiniLM-L6-v2 encoder](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), versus 0.7062 for the graph excerpts and 0.7112 for clipped drafts. Its cosine improvement over the graph was +0.0121 (+0.0069 to +0.0174). The difference from clipped drafts was inconclusive at +0.0070 (−0.0006 to +0.0147). Lengths differ. Neither score verifies a claim. [ROUGE differences](../results/draft_test_diff.csv) · [Cosines](../results/draft_test_independent.csv) · [Paired cosine differences](../results/draft_test_independent_diff.csv).

**The first draft is expensive.** The two [generator passes](../results/draft_test_generators.csv) on all 616 short-panel inputs took 6,240 and 15,702 seconds on this CPU. Both inputs were generated even for cases without a tiny reference to avoid making the presence of a target a feature. For these same 616 accounts, [alignment plus selection](../results/draft_test_time.csv) took 1.06 seconds after generation and other learned estimates. Packing took 0.42 seconds. Reopening the complete records took 0.22 seconds and [opening four views](../results/draft_test_archive.csv) took 0.064 seconds. Source plus order occupied 1.31 MB, versus 2.63 MB for the source and 1.09 MB for compressed text alone. A baseline can cache generated summaries too. These timings establish cheap repeated access to predefined views. They do not establish cheaper answers to fresh questions.

## 4. Can a second model protect the meaning?

This is a distinct check on the [LongNovel release](https://huggingface.co/datasets/SII-BDML/LongNovel/tree/f48b00b8ec8b326c44cf13c162fa2d0cc1e4681a). It asks whether an already supplied summary deserves a low consistency label. It cannot certify the outputs above. Use all 600 English and Chinese test rows across four lengths from 16k to 100k. Report mean balanced accuracy across lengths.

- The original [source-aware classifier](../results/consistency_test.csv) achieved 54.13%. A classifier using only candidate style reached **58.50%**. This detects a shortcut in the task.
- A [multilingual entailment pass](../TEXT_CHECK.md) improved the validation choice. On test it reached 55.13% versus 51.00% after substituting another source, a gain of 4.13 points (+0.79 to +7.42). The gain over averaging the entailment predictions was only 0.13 points, with an interval spanning zero. [Results](../results/nli_test.csv) · [Paired differences](../results/nli_test_diff.csv).
- The [published LongNovel comparison, Table 4](https://aclanthology.org/2026.emnlp-main.1423.pdf#page=7) lists 76–80% across lengths for its supervised Qwen3-8B and 81.5–83% for the reported voting ensemble. These are external contextual results. We did not time these models or pair their answers. This gap is a blocker for unattended semantic compression.
- A separate [threshold decision](../RISK_BUDGET.md) can be checked without processing every clause. It examined [20,014 of 39,462 candidate windows](../results/nli_budget_test_cost.csv), 50.28% of the input tokens, with identical decisions for that rule. A simple alternative took 50.76%. This saving applies to a different classifier from the 55.13% result. The guarantee concerns reproducing its decision, including its mistakes.

## 5. Design decision

Treat a tiny synopsis as an editable claim linked to a stable, expandable evidence record. Retain the source anchors and scopes when the display text changes. If every word must remain visible, use a nested excerpt and make the coverage loss explicit. A cheap reader cannot present an unreliable checker as evidence of factual equivalence.

The [additional scientific-paper tests](../README.md#scientific-papers) compare three-level summaries on 1,536 and 1,274 papers. They found value in matching the target format and controlling exposure. The direct estimators remained competitive when given the same source features. The three-level win required in the [original criteria](../PROTOCOL.md) remains open.

## 6. Put that decision to a real test

The [headline experiment](../HEADLINE.md) gives every hybrid the same PEGASUS title, including for all cases with no tiny reference. It is generated, clearly separate from quoted source material. For the next level choose a nested excerpt of up to six runs, with at least three words per run. Apply the 20-cue rule inside the excerpts. When the title stays visible, subtract its full length from 144. When it moves to history, expand the excerpt using only additions. The title still exists on demand. A control can select its entire longer view independently.

| What happens to the title? | Short, 616 | Equal weight over available levels | Both levels on the same 312 cases |
|---|---:|---:|---:|
| Replace it with clipped BART | 42.59 | 34.22 | 33.66 |
| Prepend to BART and trim to fit | 39.85 | 32.85 | 32.20 |
| Always visible, then source excerpts | 41.52 | 33.68 | 32.22 |
| Fold on half the cases using a prediction | 43.15 | 34.50 | 33.06 |
| Fold, retaining all prior source words | **44.14** | **34.99** | **33.48** |
| Fold, reselect freely with the same writer | 44.10 | 34.97 | 33.45 |
| Independent graph excerpt from the earlier study | 44.37 | 35.11 | 33.59 |

[Level results](../results/headline_test.csv) · [Paired differences](../results/headline_test_diff.csv) · [Validation choices](../results/headline_dev.csv) · [Coverage and time](../results/headline_test_check.csv).

- **The cue-preserving excerpt can grow without retraction.** Starting with 113.32 source words on average, it grew to 126.45 with zero lost source words and zero listed cue omissions within covered sentences. A fresh same-writer pass lost 1.26 source words per case and did not give a measurable quality advantage. Keeping the title visible throughout was more costly. It lost 2.62 points compared with folding it (−2.88 to −2.36).
- **The measured win depends on the population.** Against the two clipped generators, the history method gained 1.54 points on all 616 longer accounts (+0.53 to +2.58), or 0.77 overall (+0.27 to +1.29). On only the paired 312 cases that overall difference became −0.18 (−0.88 to +0.54). In these cases BART scored 41.49 on the longer account versus 41.13 for the history writer. The new policy never sees reference availability. A reader who wants both levels for every item should care particularly about the paired result.
- **Similarity is a different test.** At equal level weight the independent embedding cosine was 0.7182 with history, 0.7159 with a visible title and 0.7112 for the two generators. The history result was [0.0070 higher](../results/headline_test_independent_diff.csv) than the generators (+0.0039 to +0.0100). The tiny view is exactly the same in all three. No claim follows about which wording a human would prefer.
- **A quota is a policy choice.** If the reader permits folding exactly 308 of the 616 titles, the development-trained rule gains [0.33 points](../results/headline_test_quota.csv) on the longer view over a random half (+0.19 to +0.46). Simply folding the longest titles gains 0.25 points. That difference between the two heuristics is small. They hide 11.01 and 12.49 words per case, respectively. A per-title quota does not equalize the number of hidden words.

### A last check on presentation order

The [position follow-up](../POSITION.md) fixes the headline, every word of the excerpt and the budget. The validation choice puts the visible generated note after the excerpt with the highest estimated mass of headline matches. It reached 41.91 on the longer view, [0.39 points above](../results/position_test_diff.csv) putting the note first (+0.27 to +0.51). An extra BART pass to place the note reached 41.99. Even with the actual reference, the best legal gap between excerpts gave 42.90. Restricting the comparison to paired accounts, even that ideal choice achieved only 40.15 versus BART's 41.49.

If we allow the note to interrupt a displayed excerpt, the [upper bound](../results/position_test.csv) reaches 43.39. Interleaving all tokens arbitrarily while respecting each of the two sequences reaches 44.28. This is diagnostic. In 102 of 616 cases even the unordered token-overlap ceiling is below the clipped BART score. Moving these particular words cannot solve those cases. The new writer needs different content. [Mathematics, §91](../THEORY.md).

## 7. A common generative control on human-written accounts

Select by hash 96 accounts with both human targets. The [fixed requests](../experiments/accounts_review.py) ask the local four-bit Qwen3-4B-Instruct-2507 for a headline of about 20 words and a summary of about 100. The hard maxima remain 48 and 144. After the [cache correction](TRIANGLE.md) the outputs averaged 13.2 and 94.7 words. No output required clipping. The second request shared the account prefix. The original two phases took 481.23 s and 378.44 s, with 114,843 newly processed input tokens and 16,174 generated tokens in total. The corrected calls produced 16,394 tokens. They did not repeat the entire timing experiment. This is a separate run from the 128-case CPU comparison below.

| System | Headline ROUGE-L | Short ROUGE-L | Both levels |
|---|---:|---:|---:|
| Qwen3 4B, corrected | 16.17 | 25.34 | 20.75 |
| Source front | 17.48 | 37.42 | 27.45 |
| Cue-protected step model | 22.59 | 41.94 | 32.27 |
| Earlier protected graph | 22.33 | 41.98 | 32.15 |
| Direct protected model | 22.86 | 41.54 | 32.20 |

The step model gained 11.51 points [9.65, 13.38] in mean overlap relative to this corrected generation setting. The two strongest simple alternatives in the table are within 0.12 points of it. The model was asked to write short outputs and human accounts share vocabulary with the longer source. Neither a verbatim excerpt nor this metric establishes that a legal claim has been described fairly. A stronger, task-specific generation test is in [the first-position study](FIRST.md).

[Corrected metrics](../results/triangle_accounts.csv) · [Paired contrasts](../results/triangle_account_pairs.csv) · [Number and year counts](../results/triangle_ratios.csv) · [Original metrics](../results/accounts_generation.csv) · [Original generation time](../results/accounts_generation_cost.csv)
