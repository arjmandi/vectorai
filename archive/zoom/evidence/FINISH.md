# Can Vectorai predict when more text will change the answer?

**It can identify many questions that will gain a missing source. It is less successful at predicting a better answer.** At the same average input allowance, the adaptive policy recovered every required paragraph on 35.58% of requests, versus 33.62% for the best random mixture of fixed reading depths. Answer F1 rose by 0.73 points with an interval spanning zero. A 256-word selection gave similar answer F1 to the full 1,536-word catalog but lost about 17 points of complete evidence.

[Question](../FINISH.md) · [Test plan](../FINISH-ISSUE.md) · [Quoted windows](../FINISH-WINDOWS.md) · [Cost assumptions](../FINISH-RATES.md) · [Reproduction](../REPRODUCE.md)

## 1. What the model read

Start from an existing book index, a raw question, the previous reader's actual reviewed paragraphs and its four nested displays. The screen never sees an answer key. Ask a local four-bit Qwen3 4B model for a concise answer using only the purchased passages in its prompt. Use greedy decoding with independent caches and an 80-token limit. The earlier studies used different questions on these same books. This panel has **1,366 reserved questions across 19 works**, excluding the 456 earlier generation questions and any identical question text. These are fresh generations on familiar titles. Some earlier retrieval studies already included these questions.

Each question received six independent calls in rotated order, making 8,196 primary calls. Four secondary interventions were also evaluated. For those only, reuse a measured response on the same question when the input prompt and the positions are identical. This required 1,634 more calls, for **9,830 actual calls and 13,660 scored method-question combinations**. Among 734 [groups of identical primary prompts](../results/finish_test_all_identical.csv) comprising 1,487 calls, no answer string differed. Raw prompts, book passages, reference answers and generated strings stay in the local cache.

Answer F1 measures normalized token overlap with the reference. Exact requires a normalized string match. Unknown receives zero. Intact evidence requires every marked paragraph in full. Touched means at least a word from each. Neither is a human judgment of faithfulness. A sentence may answer a question without the entire paragraph and a correct phrase can be embedded in an incorrect answer.

## 2. A wider view can help or distract

The next table compares [the same questions](../results/finish_test_all_groups.csv) at 256 words and 1,536 words of intact excerpts. The groups are determined by evidence labels **after** the calls. A reader cannot know them beforehand.

| Outcome of expanding the view | Questions | F1 at 256 | F1 at 1,536 | Better / worse answers by F1 |
|---|---:|---:|---:|---:|
| Complete at the start | 382 | 45.79 | 42.20 | 85 / 113 |
| Last source appeared | 211 | 23.26 | 28.99 | 78 / 52 |
| Still incomplete | 773 | 23.99 | 25.41 | 272 / 237 |
| **All** | **1,366** | **29.97** | **30.66** | **435 / 402** |

The two endpoints differed by +0.69 points [−1.55, +2.93] after adjustment. The 5.73-point improvement on newly complete questions motivates targeting that group. Even within it, 52 answers deteriorated. An exact computation of *whether another paragraph appeared* would still leave uncertainty about what the generator does with it.

## 3. Choosing a short excerpt

The field gives credit both for estimated source coverage and for combinations of source details. It selects a contiguous range of sentences per paragraph under a hard cap, predicts the relevant portions with a small attention model and keeps the original locations. The additive comparator is tuned independently. The matched comparator fixes the field's attention, temperature and full-passage bonus while removing its nonlinear terms. See the [chosen parameters](../output/finish-plans.json). The uncut views are the actual [previous service outputs](RACE.md).

| Input to the same answer model | Words | Input tokens | F1 | Exact | Intact | Touched | Ready s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Short, intact | 255 | 478 | 29.97 | 9.08% | 27.96% | 27.96% | 2.33 |
| Middle, intact | 510 | 837 | 30.28 | 9.15% | 33.67% | 33.67% | 3.62 |
| Long, intact | 1,534 | 2,230 | 30.66 | 8.78% | 43.41% | 43.41% | 8.94 |
| LEAN-base, published keep decisions | 222 | 457 | 25.14 | 7.61% | 4.25% | 31.33% | 3.98 |
| LEAN scores, sorted to 256 words | 255 | 527 | 27.03 | 8.20% | 5.05% | 34.26% | 4.10 |
| Independently tuned additive | 256 | 486 | 31.26 | 9.37% | 26.28% | 34.63% | 2.39 |
| **Field** | **256** | **485** | **31.58** | **9.88%** | **26.65%** | **34.85%** | **2.39** |
| Matched additive | 256 | 483 | 31.60 | 9.96% | 26.94% | 34.55% | 2.37 |
| First proposed solution | 256 | 483 | 31.48 | 9.96% | 26.79% | 34.48% | 2.37 |
| Certified optimal solution | 256 | 485 | 31.55 | 9.88% | 26.65% | 34.99% | 2.40 |

[Scores and durations](../results/finish_test_all_summary.csv) are question-weighted. Input tokens include the question, original address markers, instructions, formatting and chat template. Ready seconds include observed retrieval and preprocessing components. These are reconstructions from measured runs, not a simultaneous server test.

**The matched additive method is the key comparison.** The field's F1 difference was −0.02 points [−0.44, +0.46] against it in a secondary paired analysis. The difference against the independently selected additive model was +0.32 [−0.82, +1.50] and against short intact +1.60 [−0.07, +3.82] in the adjusted family. The field lost 1.32 points of intact evidence [−2.02, −0.73] against short. It also lost 0.65 [−1.40, −0.02] on the reference-specific credit measure against independently tuned additive. That measure rewards retained terms at the correct source and falls back to word coverage if no terms are available.

Against [LEAN](https://arxiv.org/abs/2612.03679), the improvement was +6.44 F1 [4.38, 8.40]. We applied the [released weights](https://huggingface.co/nlpai-lab/LEAN-base/tree/439b35cf1d72eff2d471d88dd9d1003f567636ed) to the same novel passages and verified the local computation against the [reference implementation](https://github.com/dltmddbs100/LEAN/tree/b7993885c7c6421451df610ce7be87e23f2c621c/src). Its standard decisions use fewer words. With the 256-word sorting rule the secondary F1 gap was +4.55 [3.34, 5.74]. These are local results on novels. The task, hardware and supplied paragraphs differ from the original publication. A separate [NovelHopQA comparison](https://arxiv.org/html/2605.06416v1#S4.T1) reports 38.7 F1 with a different model and retrieval system. Our slice, decoder and prompt differ, so a cross-paper ranking would not isolate an algorithmic advantage.

## 4. Higher numerical resolution reached its limit

An independent integer checker certified the optimum of the stated finite utility for **all 2,732 menus**. At 256 words this changed 139 screens, 135 with a strictly better utility, by an average 0.000494 across all requests. Of those 139 changes, 98 changed the answer, 31 improved F1 and 35 lowered it. The net difference was about 0.02 F1 in favor of the original approximation. Under the 512-word contract 52 screens changed. These checks cover fixed legal ranges and their fitted coefficients. They do not prove that the objective captures meaning.

[Proof design](../FINISH-VERIFY.md) · [Aggregate checks](../results/finish_proof_test.csv) · [Independent integer verifier](../src/finish_proof.py) · [Numerical proof records](../output/finish-test-proofs.jsonl.zst)

## 5. Decide how much to buy before asking for the answer

For each question, estimate the chance that the final missing source appears between two view sizes. A separate estimate predicts a gain in the fraction of marked sources available. For every arriving block of up to 32 questions, purchase one view per question within the sum of input-token costs of all the middle views. Each choice uses exactly one answer. A random mixture competitor gets to choose the best fixed policies and mixing weights with hindsight for each metric at the same average token price. Recompute that benchmark in every resample.

| Policy | Mean input tokens | Complete | F1 |
|---|---:|---:|---:|
| Last missing source | 833 | **35.58%** | 31.01 |
| Fraction gained | 834 | 34.70% | 31.73 |
| Uncertainty | 835 | 33.16% | 31.09 |
| Best fixed mixture for each metric, at the first row's cost | 833 allowed | 33.62% | 30.27 |
| Five-view joint policy, including excerpts | 835 | 34.11% | 32.11 |

The last-source rule chose 654 short, 545 middle and 167 long calls. It spent 1,138,088 of 1,142,977 available tokens. It obtained 104 of the 211 newly possible completions. Its [forecast](../results/finish_test_all_forecast.csv) placed 102 of these 211 opportunities in the top 342 by estimated gain, versus 48 for uncertainty. The area under the ranking curve was 0.692 [0.651, 0.735] and the Brier score was 0.125. The forecast averaged 19.28% versus a realized frequency of 15.45%.

Against fixed mixing the completion advantage was **+1.96 points [0.63, 3.42]**. Against uncertainty it was +2.42 [1.15, 3.81]. Against fraction gained the difference was +0.88 [−0.22, +2.00]. The F1 advantage against fixed mixing was +0.73 [−0.49, +1.56]. The five-view policy gained 0.53 F1 [−1.10, +1.57] over its stronger competitor with access to all six primary outputs. This evidence supports targeting last-source events. The answer objective remains open.

The [12 primary comparisons](../results/finish_test_all_primary.csv) use 20,000 paired whole-title bootstrap draws and two-sided Bonferroni intervals. [Secondary differences](../results/finish_test_all_extra.csv) are descriptive, with ordinary paired intervals. The books have been used repeatedly. Neither the scope of the intervals nor the question count supports a claim about all users or all novels.

## 6. Did this make repeated answers cheaper?

On the measured component sums, the field ran **3.75×** as fast as long with the book ready [3.70, 3.80], or 2.48× [2.28, 2.68] with setup amortized across the workload. Against short the corresponding time ratios were 0.975 and 0.879. The nominal speed relative to independently tuned additive was 1.001× with the book ready. The [LEAN CPU stage](../results/finish_lean_test.csv) alone added about 1.78 seconds per question on this machine, including the cost of filtering 100,396 sentence candidates. Timing intervals resample books and cannot measure hardware variation across runs.

If both answer F1 and intact evidence must stay within one point of the long view, [none of the evaluated cheaper policies qualified](../results/finish_test_all_competition.csv). This is why the visually impressive reduction from 1,534 to 256 words is insufficient evidence of drastically cheaper repeated inference.

[All time ratios](../results/finish_test_all_speed.csv) · [Cost components](../results/finish_test_all_meters.csv) · [Full accounting](../FINISH-RATES.md)
