# Does the last source change a new answer?

**15 December 2026.** This is a local analysis plan. It follows [the question](FINISH.md), [price audit](FINISH-PAID.md), [excerpts](FINISH-WINDOWS.md), [fitting rules](FINISH-FIT.md) and [proof plan](FINISH-VERIFY.md). The earlier question sets and retrieval outcomes motivated this work. Book 16 is the rehearsal. No reserved response has been requested yet. The code already scored the old 228 as a diagnostic and used the eight development titles for tuning. The existing released LEAN reader has begun filtering the new material. No reference answer, retrieved ground truth or downstream answer is allowed in the choice of prompts or purchases.

## One answer per decision

Use **all 1,366 reserved questions** from the [preselected roster](results/finish_panel.csv). Preserve the earlier delivery and every source coordinate. Do not select by how clean the answer looks or how many sources were retrieved. Keep the 19 titles fixed. We ask the same local Qwen3 4B model to produce a short answer, including necessary qualifications and negations. See the [exact prompt](src/turn_brief.py), [token format](src/turns.py) and [inference path](experiments/turn_generate.py). Use greedy decoding with independent caches, the same four-bit model and an 80-token limit. There is no warm prefix, generated history or example answer. An output of Unknown, as defined in the previous evaluation, gets zero.

Each question has **six independent primary requests** even where two prompts happen to agree. Randomize all questions once with seed 90527. Make 16 groups, randomly permute each group of six methods and rotate that permutation across six questions before drawing again. The test only changes the supplied passages. Use no book-specific instructions. A leading or trailing […] indicates omitted text. Charge all such markers, the question, instructions, original paragraph numbers and chat template to input tokens. A source-word count only measures the visible quotation.

| Key | What the answer model sees | Maximum quoted words |
|---|---|---:|
| `short` | Ordinary nested paragraphs | 256 |
| `middle` | Ordinary nested paragraphs | 512 |
| `long` | Entire final service selection | 1,536 |
| `field` | Contiguous sentence ranges, using the tuned rooted utility | 256 |
| `linear` | Independently tuned additive expectation | 256 |
| `lean` | Published LEAN-base keep decisions on the very same catalog | 1,536 |

The two tuned objectives use the same local attention network and adjacent-sentence credit. The [chosen settings](output/finish-plans.json) give the first a 10% full-passage bonus, temperature 0.8 and multiplier 3 on source share. The second uses no bonus and unit temperature. A positive overall scalar does not change an additive optimum in real arithmetic.

Four **secondary interventions** isolate what changed. Use the same price and exposure as the field but erase the nonlinear terms (`match`), issue the first tangent proposal (`first`), use the proposal after integer verification (`optimal`, explicitly flag any unresolved case), and take the released keep-minus-drop logit order under a 256-word cap (`rank`). These are all at 256 words. Only for these counterfactuals, map a byte-identical prompt and identical set of source positions to a measured request in a fixed order of preference. Otherwise issue a fresh independent answer. Never transfer across questions. Look for differences even between identical primary requests. Quantify any such instability before interpreting this reuse. Complete the primary panel first. If a hardware or time limit affects supplementary generations, keep all complete groups and disclose the incompleteness. The supplementary panels have no role in selecting, stopping or pricing primary generation.

## Adapt before calling the language model

For the primary three-level policy use the 512-address distribution at unit temperature. Use the actual paid scores in the live comparison, and price the effect of replacing them with the CPU reconstruction as a sensitivity. At 256, 512 and 1,536 words, score the chance of **complete** coverage (`last`). Compare expected source share, softmax mass, uncertainty about coverage of the initial view spread evenly across two additions, expected count of required sites shown, complete plus one half of share, and highest individual hit probability (`share, mass, uncertain, outside, blend, head`). These controls are implemented in [the frozen predictor](src/finish.py). The mass, uncertainty and count controls need not be calibrated probabilities for the last piece.

For each group of up to 32 consecutive requests **in the original within-title roster order**, enforce a hard limit equal to the sum of input tokens for the middle views. Use a multiple-choice dynamic program with gains rounded to multiples of $2^{-20}$, then prefer fewer tokens at a tie. Every request gets one answer. Replaying only the chosen independent answer measures its quality at that choice. Include the price of constructing possible inputs, even the ones never generated, when pricing a serving policy. There are no realized generator timings or response lengths available at decision time.

For an additional **five-way** choice, include both compact readers alongside the three intact levels. Price every view with the **same** local activation parameters as the tuned field. Let $s_i$ be the chance that what is visible of passage $i$ includes a latent required detail given that passage is needed. The probability of exposing all such details under conditional independence is

$$
P(s)=\sum_{h=1}^4 p_h\,e_h(w\odot s)/e_h(w).
$$

Let $R(s)=\sum_i r_i s_i$ be their expected share. Use $(P+R)/2$ for the five-way policy (`native_joint_middle`). These are estimates of exposure, not estimates of language-model F1. Also report each term alone, the original rooted field and probability of seeing all paragraphs intact. Repeat adding the released greedy condition, including its whole cost. For the half-and-half policy, repeat at a tighter limit equal to the sum for the initial views. Derive and store **all decisions before the first reserved answer**.

## What counts as a gain?

Use the question-weighted mean over all titles as primary. Use the same normalized token F1 as [the concise test](evidence/TURN.md). Report exact answer match, abstentions, answer length, complete source coverage, F1 times complete coverage, and actual work. Separately report reference-specific credit, the fraction of marked paragraphs included in full, the fraction touched, all touched, and the fraction of required words retained. Use [the previous definition of credit](FINISH-FIT.md) including its fallback. For interpretation include independent answer cosine and directional entailment diagnostics. Lexical agreement, entailment models and benchmark references can each miss a real misunderstanding.

Compare a variable-depth policy to the best query-independent mix of static methods at or below its **actual mean input token count**. Include every feasible constant and every mixture of two methods. This is an upper envelope with hindsight, reoptimized per metric and inside each resample. For three-level policies first use the three intact levels. For the five-way comparator give the static policy all six primary outputs, including the released compressor. Report the stronger envelope elsewhere as a check. When comparing observed seconds construct the analogous envelope using measured costs. A comparison is unavailable where no static arm is affordable. A separate oracle optimizes observed values with each batch's true integer cap. It cannot be deployed.

### Primary paired comparisons

Use 20,000 paired resamples of the 19 whole titles, each drawn uniformly with replacement. Keep every question and its original within-title batch together. Recompute question weighting in each sample. Report percentile 95% intervals and Bonferroni intervals for this two-sided family of twelve. Uncertainty here describes heterogeneity by book, with frozen model fits. Book and question sampling, reused retrieval results and the history of the experimental design limit generalization. These are local results with a predeclared family within this follow-up.

1. Answer F1 of long versus short.
2. Answer F1 of field versus short.
3. Answer F1 of field versus independently tuned linear.
4. Answer F1 of field versus published greedy filter at its own length.
5. Intact complete coverage of field versus short.
6. Reference-specific credit of field versus independently tuned linear.
7. Complete coverage of the last-piece policy versus the best intact mixture.
8. Answer F1 of the last-piece policy versus the best intact mixture.
9. Complete coverage of the last-piece policy versus share.
10. Complete coverage of the last-piece policy versus uncertainty.
11. Answer F1 of the five-way policy versus the six-method mixture.
12. F1 times complete coverage of the five-way policy versus the six-method mixture.

Show means by book, equal-title and source-count summaries, the cases with newly complete evidence and those already complete, plus simple comparisons to the middle and long policy. AUC uses half credit for ties when predicting newly complete evidence. Take the top 342 by score increase on the test set for the quarter diagnostic, breaking ties in original roster order. Report the Brier score of the probability model. Do not use any of these quantities to select a price or change the reader.

**Time and interpretation.** Count measured generation work and include the earlier live retrieval at its actual amortization. Distinguish cold book construction, optional offline source features, loading and shared runtime costs. Count sentence preparation, pricing, controller, any compressor and exact verification if requested. Shared GPU and CPU loads can change wall time. Report the hardware and operating scope. An observed saving from compressing a prompt is insufficient for the 10,000-request test in [the project criteria](PROTOCOL.md). A method with a positive comparison at its own operating length may still lose to a cheaper system, especially once we charge for producing the shorter prompt.
