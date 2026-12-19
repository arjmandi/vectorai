# Can Vectorai halve the price of repeated inference?

**The denominator decides the answer.** Answering 10,000 fresh questions with a reader that always checks eight paragraphs is expensive. Giving a cheaper competitor the same compressed token features and permission to exit early removes most of the gain. This is the comparison that should guide an investment decision.

### Which bill matters?

For $N$ requests, measure $T=W+L+\sum_i (R_i+P_i+V_i+D_i)$, with writing, opening, retrieval, predicting, verifying and decoding all charged. Two systems with costs $(W_a+L_a,t_a)$ and $(W_b+L_b,t_b)$ reach a twofold advantage for $a$ if

$$
N(t_b-2t_a)\ \ge\ 2(W_a+L_a)-(W_b+L_b).
$$

If the right side is positive and the coefficient on the left is nonpositive, no amount of reuse can produce the target under those rates. This check is algebra, not a forecast of rates on a new collection. Report actual observations and rates separately. Changing a level of a saved answer, asking a new question, changing a corpus and reusing a model are four different operations.

* [SQuAD](../SERVICE.md) requires an answer span and a source paragraph. The common pool contains 2,067 paragraphs. Each new service pass uses 10,000 distinct question strings. The [HotpotQA reader](../BEAM.md) instead identifies *both supporting titles* among the supplied distractors. [Whole novels](PRICE.md) require all linked evidence. Timings are comparable within a single run on a common contract only.
* The Apple MLX services run on one M1 Pro. They charge an index build and reopen to each policy that uses it. Shared pretrained model loading, training, downloads and the disjoint warm-up are reported separately. Pair GPU synchronization with the timed blocks. Policies are interleaved within the workload. Background jobs included CPU analyses and other book indexing. The intervals condition on this machine and run. The same collection and question population have been used for several exploratory follow-ups.
* The operating criteria are point estimates with both F1 and correct source required. The stricter analysis checks the lower end of the paired differences too. In either case keep the same reference for each comparison. Intervals for individual effects are pointwise. Searching many possible policies can overstate the performance of the winner.
* At every stage, measure quality at the same time as cost. A guarantee that a model selected exactly the same address it would have selected after more work is useful, but a model can select a wrong address very consistently.

## 1. Give the direct exit every feature it can use

[Original service](../results/live.csv) · [Matched design](../LENS_SERVICE.md) · [Second service, 34 policies](../results/lens.csv) · [Setup](../results/lens_setup.csv) · [Blocks](../results/lens_events.csv) · [Paired comparisons](../results/lens_diff.csv) · [Eligibility](../results/lens_decisions.csv)

The first run gave 2.46× over eight checks and 1.07× over a tuned direct exit at a one-point tolerance. In the next run we gave direct exits the learned span location features too. The projected index used 37.67 MB versus 5.65 MB with text and ordinary retrieval features. The more expensive index cost 7.27 seconds including opening. Shared weights used about 268 MB. A block comprises 128 questions with batches up to 32 pairs. These are throughput results.

| Policy | Seconds, including write | Checks / question | F1 | Source hit |
|---|---:|---:|---:|---:|
| Eight original checks | 279.69 | 8 | 83.41 | 88.27% |
| Eight checks with the learned prior | 285.96 | 8 | 84.63 | 89.93% |
| Learned prior and bounded exit | 89.11 | 1.465 | 84.66 | 90.43% |
| Learned prior and fixed two checks | 90.29 | 2 | 84.36 | 89.82% |
| Direct confidence exit at 0.015 | **66.02** | 1.063 | **83.96** | **89.88%** |
| Mixed exit at 0.015 | **65.97** | 1.056 | 83.86 | 89.65% |
| Faster joint exit | 62.78 | 1.007 | 82.4115 | 89.46% |

**At the original floor.** The mixed exit gave 4.24× over fixed eight. Its F1 difference was +0.44 points [0.01, 0.92]. Against the cheapest eligible direct control the ratio was **1.001×** [0.985, 1.017], with F1 difference −0.10 [−0.36, +0.14]. Both the direct and mixed policies already check about one passage. Increasing request count alone cannot halve the time. The joint exit missed the one-point F1 tolerance by about 0.0005 points. Retaining full precision for eligibility prevents rounding from reversing that decision.

**At the higher floor.** At the stricter point estimate of the learned eight-read control, the bounded exit gave 3.21×. But the F1 difference was only +0.03 points [−0.23, +0.31]. Requiring a nonnegative lower endpoint leaves no eligible adaptive arm. At a one-point tolerance with lower endpoints, the best adaptive advantage was 1.032×. This is why a tiny change in the floor can produce a large change in an apparent speedup.

## 2. Does opening more sources have to cost a second answer?

The [evidence experiment](ADAPTIVE.md) separates three objects. The first is a verified answer. The second is a list of other places the reader can look. The third is a proof that no possible passage can upset a particular ranking. An interface that needs useful alternatives can ask for the second object without paying for the third.

This follow-up ran 23 policies on the same 10,000 fresh requests per policy. The field model used a stored eight-bit document code and a low-dimensional response to each question. A [GPU parity audit](../results/fast_parity_gpu.csv) found seven per-passage span changes among 128 questions for the eight-bit distilled field versus its reference. No leading evidence changes were observed there. Results in the table are actual live outputs.

| Policy | Seconds | Mean checks | F1 | Top one hit | Top three hit |
|---|---:|---:|---:|---:|---:|
| Eight checks, original ranking | 277.13 | 8 | 83.41 | 88.27% | 95.46% |
| Eight checks, bounded score | 276.91 | 8 | 83.43 | 88.66% | 95.78% |
| Bounded answer, simple supplements | 114.50 | 2.006 | 83.44 | 88.67% | 94.80% |
| Same answer, learned supplements | 121.99 | 2.006 | 83.44 | 88.67% | **96.23%** |
| Extra checks, learned supplements | 153.99 | 2.674 | 83.44 | 88.67% | 96.23% |
| Learned prior and one check | 60.10 | 1 | 82.68 | 88.20% | 95.99% |
| Learned prior and two checks | 90.63 | 2 | 84.42 | 89.89% | 95.99% |
| Learned prior and eight checks | 284.23 | 8 | 84.61 | 90.02% | **96.17%** |
| Learned prior and bounded answer | **84.27** | 1.388 | **84.75** | **90.54%** | 95.94% |

[All rows](../results/supplement_live.csv) · [Setup](../results/supplement_live_setup.csv) · [Block times](../results/supplement_live_blocks.csv) · [Paired differences](../results/supplement_live_diff.csv)

Holding the answer fixed, learned supplements gained 1.43 points [1.08, 1.75] at depth three versus the simple supplements. The extra checks did not improve the aggregate three-source hit rate here. With the learned prior on the answer as well, the bounded answer gave **3.37×** [3.31, 3.44] against eight checks. The price was a 0.23-point loss [−0.42, −0.05] at depth three. Against two checks the advantage was **1.075×** [1.055, 1.096], with +0.33 F1 [0.13, 0.53]. If the one-point tolerance is relative to the original eight, the direct one-check policy also qualifies by point estimate and is faster.

The bounded score can match its own exhaustive answer in ideal arithmetic. The live eight-check and early bounded answers have very slightly different F1. Finite precision, batching and near ties matter. The verified discrete equivalence tests should never be generalized into a bit-for-bit guarantee across separate neural executions.

## 3. Can two pieces of evidence be found before calling a large model?

The [released Beam Retrieval model](../BEAM.md) is a real two-hop control. Given a question, titles and their supplied paragraphs, score candidate title pairs. A trained lexical prior, an inexpensive verifier and an expensive verifier each provide separate evidence. A bounded reader can stop as soon as the lowest plausible score of the leader beats the highest plausible score of everybody else, including an option to reopen the outside search. Its [quality and cost audit](../TWO_READERS.md) includes the case where the true answer never entered its proposal set.

A [384-request service run](../results/guard_live.csv) took 55.52 seconds for the strict joint reader, 429.30 seconds for width-two Beam and 76.25 seconds for a small-model confidence rule, including setup. That gives 7.73× against the released reader and 1.37× against the strong local control. The time advantage motivated testing whether many cases could bypass even the first expensive verification.

### A risk bound for changing one's mind

Fit two gates on one set of 15,525 training questions. Calibrate them on a separate set of 15,525. Before the large reader, the first gate may propose a purely lexical result and the second a proposal using small-model evidence too. Each gives a number $r_j$ where smaller permits earlier acceptance. For each calibration request let $u$ be the smallest $r_j$ among **all wrong proposals**, or infinity if none are wrong. Choose the $k$-th smallest calibration value as the threshold, $k=\lfloor(n+1)\epsilon\rfloor$. Use strict inequality and allow no exits if $k=0$.

Any erroneous early acceptance implies that the new $u$ is below the threshold. Under exchangeability of calibration and future examples, and a proposal rule fit independently of calibration, rank symmetry gives probability at most $k/(n+1)$. Ties only make the strict rule more conservative. This covers multiple early opportunities and a preferred answer that can change. It is marginal over calibration and the next request. It does not bound the observed error rate in every batch, give a conditional probability on accepted requests or cover a shifted population. Correctness of the fallback is separate. See [§76](../THEORY.md), the [protocol](../TICKET.md), [calibration table](../results/ticket_calibration.csv) and [code](../src/ticket.py).

### Full-panel comparisons

Charge every large-model token plus 0.08 per small-model token with reuse of earlier observations. A zero in the early column means no *new* calibrated exits. A price ratio is a work proxy. The numbers are not seconds.

| HotpotQA, 7,405 requests | Correct pairs | Price | Early | Wrong early | Retrieved out of 88 outside the proposal set |
|---|---:|---:|---:|---:|---:|
| Width-two Beam | 7,220 | 5,397.25 | — | — | **51** |
| Small confidence rule | 7,215 | 769.15 | — | — | 46 |
| Strict joint reader | **7,232** | 503.36 | — | — | 45 |
| Calibrated allowance 0.10% | 7,231 | 334.86 | 73.56% | 12 | 45 |
| Score-gap control at 0.10% | 7,230 | 343.16 | 68.17% | 9 | 44 |
| Calibrated allowance 0.50% | 7,224 | 240.19 | 85.54% | 39 | 42 |
| Score-gap control at 0.50% | 7,223 | 234.74 | 85.64% | 42 | 42 |

[All policies](../results/ticket_test.csv) · [Paired comparisons](../results/ticket_test_diff.csv)

The primary 0.10% gate made 12 wrong early decisions, or 0.162% of all requests. **This observed fraction exceeds the nominal allowance.** Only one of the twelve would have been right under the strict fallback. Wrong answers and the loss of previously correct answers are different risk measures. The price fell by 1.50× relative to the strict reader and 16.12× versus Beam. Relative to the simple score-gap control it fell by only 1.025× and one more question was correct. Relative to Beam the exact accuracy difference was +0.15 points [−0.07, +0.36]. On these data the proof improves the interpretation of a risk parameter, while the learned gate has no clear large efficiency edge over the simple alternative.

### Does the result transfer?

On 1,252 MuSiQue two-hop requests without refitting, the calibrated reader got **752** pairs right. Width-two Beam got **643** (+8.71 points [6.63, 10.78] for the calibrated reader), the strict joint reader **734** (+1.44 [0.80, 2.16]) and the score-gap control **752** (0.00 [−0.48, +0.48]). The estimated prices for the calibrated and gap rules were 4,918 and 4,876. Early exits fell to 19.97%. Of 348 pairs originally missing from the shortlist the calibrated reader recovered 101, the gap rule 100 and Beam 100. [Results](../results/ticket_musique.csv) · [Paired comparisons](../results/ticket_musique_diff.csv). This is transfer of a **HotpotQA reader**. A MuSiQue-trained leaderboard system solves a different comparison.

### Timed second test, 768 fresh two-hop requests

The next 768 distinct requests after two earlier blocks were divided into 24 groups of 32. Each of nine policies performed actual model calls with no shared answer cache. Charge each arm its required model loads. A separate synthetic warm-up was excluded. All nine policies matched their replayed decisions and token bills on this panel. The full public development set was already used for the earlier comparisons.

| Policy | Seconds including loads | Correct out of 768 | Accuracy |
|---|---:|---:|---:|
| Width-two Beam | 817.31 | 748 | 97.40% |
| Small confidence rule | 120.45 | 746 | 97.14% |
| Strict joint reader | 96.08 | 752 | 97.92% |
| Calibrated 0.10% | 62.78 | 752 | 97.92% |
| Simple gap 0.10% | 67.51 | 752 | 97.92% |
| Calibrated 0.25% | 54.57 | 752 | 97.92% |
| Calibrated 0.50% | 47.96 | 751 | 97.79% |
| Simple gap 0.50% | 44.62 | 751 | 97.79% |

[Time and drift](../results/ticket_live.csv) · [Paired uncertainty](../results/ticket_live_diff.csv) · [Calls by block](../results/ticket_live_blocks.csv) · [Model sizes](../results/ticket_live_setup.csv)

With the primary allowance, the time ratio was **13.02×** against Beam [10.91, 16.01], **1.92×** against the small confidence rule [1.62, 2.32], **1.53×** against the strict joint reader [1.41, 1.70], and **1.08×** against the simple gap rule [1.02, 1.17]. The 0.50% gate took about half the strict joint time, but the matched gap rule was faster and found just as many correct pairs. The calibrated 0.10% rule had six wins and two losses against Beam. Its accuracy difference of +0.52 points [−0.13, +1.30] is inconclusive.

A reader requiring similar point accuracy on this workload can reasonably prefer the calibrated pipeline to unmodified width-two Beam. A team that has already implemented the simple gap control should expect a much smaller benefit. This result is evidence about finding two named sources in a supplied pool. It is not a measurement of a language model answering an arbitrary question over an entire library.

## 4. Can a smaller reader eliminate the first expensive call?

After [six small readers](../SLIM.md) and a [policy comparison](../SELECTIVE_READ.md), a selected ELECTRA reader could answer using a compact first pass. A fitted gate predicts the value of more work. It chooses whether to keep that answer, send the question to the larger reader, or pay for a procedure that might require still more evidence. A direct confidence rule gets the same preview. We measured actual calls and output quality in one 18-policy run on 10,000 distinct requests.

| Policy | Seconds | Small reads | Large reads | F1 | Source hit |
|---|---:|---:|---:|---:|---:|
| Eight original checks | 275.58 | 0 | 8 | 83.41 | 88.27% |
| Earlier direct exit | **64.01** | 0 | 1.063 | 83.96 | 89.88% |
| Earlier mixed exit | 64.11 | 0 | 1.056 | 83.86 | 89.65% |
| Small reader only, direct search | 29.82 | 1 | 0 | 73.21 | 81.92% |
| Small reader only, learned locations | 35.45 | 1 | 0 | 78.24 | 87.78% |
| Predicted value, selected for no loss | 71.52 | 1 | 0.632 | 82.28 | 90.10% |
| Predicted value, selected for one-point loss | 57.16 | 1 | 0.360 | 81.07 | 89.76% |
| Direct confidence after the preview | 83.65 | 1 | 0.917 | 84.19 | 90.28% |

[Timings and quality](../results/preview_live.csv) · [Paired uncertainty](../results/preview_live_diff.csv) · [Block charges](../results/preview_live_events.csv) · [Initialization](../results/preview_live_setup.csv)

**One more pass has to repay its cost.** The primary value rule accepted the smaller answer 72.44% of the time. This cut large-model verification from 45.09 to 35.86 seconds versus the previous direct exit. The preview itself added 16.56 seconds. It therefore lost on time and on answer F1 against that direct exit (−1.68 points, 95% interval −2.10 to −1.24). Against eight fixed checks the F1 difference was −1.13 [−1.78, −0.38]. The cheaper value setting also missed the original quality floor. The direct confidence rule improved F1 over eight checks by 0.78 points [+0.19, +1.47] and over the earlier direct exit by an inconclusive 0.23 [−0.09, +0.55].

**Calibration did not transfer.** The primary value policy had 87.12 F1 and 0.418 large reads on [3,072 selection questions](../results/preview_check.csv) from SQuAD training articles. These were held out of the gate fit. The pretrained readers may have seen them. On the [10,570 development requests](../results/preview_test.csv) this became 82.27 and 0.632. On the [3,000 adversarial requests](../results/preview_adv.csv) it became 24.21 and 2.395 versus 25.87 and 2.253 for the earlier direct exit. The selected no-loss label is a validation target. A system that promises it on new questions would be miscalibrated.

**The next obstacle is batch utilization.** Even after the small reader, a scattered collection of long and short follow-up calls can be slow. A [batch allocator](ADAPTIVE.md) can determine a larger set of reads before the first full call and group them by length. Its token results have to survive a separate clock test.

## 5. What does control of the next batch buy?

**One fresh request per question, 24 methods.** Rebuild and reopen the same 2,067 source paragraphs, then process 10,000 distinct questions in 79 arrival blocks of at most 128. Randomize method order inside each block. Use a separate warm-up of 16 and up to 32 neural pairs per call. Outputs must be contiguous source spans. The §86 allocator chooses the windows to read *before* calling the full network and packs those windows by length. The earlier comparators run in the same trial. The local check compares a second set of features with no field propagation. Shared model loads and training are separate. The GPU had exclusive use by this study, while CPU preparation for other experiments continued. Wall times apply to this machine under that load. Paired 95% intervals resample arrival blocks for time, holding the initial write fixed, and articles for language, with 4,000 draws each. See the [plan](../HARD_READ.md), [charged stages](../results/queue_live_stages.csv), [setup](../results/queue_live_setup.csv) and [full trial](../results/queue_live.csv).

| Reader | Total seconds | Full reads | Billed tokens | F1 | Source hit |
|---|---:|---:|---:|---:|---:|
| Eight complete paragraphs | 302.62 | 8.000 | 1492.59 | 83.41 | 88.27% |
| Earlier mixed exit | 71.28 | 1.056 | 187.06 | 83.86 | 89.65% |
| No full read | 20.90 | 0 | 0 | 68.56 | 87.86% |
| Simple confidence at 96 | 40.33 | 0.717 | 95.79 | 81.34 | 87.78% |
| Single forecast, rounded price allocation at 96 | 42.68 | 0.944 | 95.96 | 82.68 | 89.45% |
| Single forecast, exact allocation at 96 | 42.78 | 0.945 | 96.00 | 82.73 | 89.45% |
| Single forecast at 112 | 45.02 | 1.052 | 111.99 | 83.22 | 89.62% |
| Single forecast at 128 | 49.34 | 1.157 | 127.99 | 83.71 | 89.76% |
| Two forecasts at 96, local | 54.13 | 0.929 | 95.99 | 83.07 | 89.45% |
| Two forecasts at 96, one step | 54.59 | 0.946 | 95.99 | 83.32 | 89.52% |
| Two forecasts at 96, full propagation | 52.89 | 0.941 | 95.99 | 83.27 | 89.47% |

**The same numbers answer three different questions.**

1. Against eight full reads, exact 96 delivered a **7.07× speedup** [7.00, 7.15] and gained 1.18 source points. Answer F1 fell 0.69 points [−1.30, −0.01]. The point result clears the one-point screen. The interval permits a loss beyond one point. No capped block exceeded its allowance. Device padding raised the mean 96.00 to 117.60. The 95th percentile of service time per block was 0.53 seconds, excluding the initial write. It describes batched service and excludes waiting to fill the batch.
2. Against the earlier fastest qualifying exit, exact 96 delivered **1.67×** [1.63, 1.70], with an F1 loss of 1.13 points [−1.54, −0.71]. Increasing to 112 delivered 1.58× [1.55, 1.62] with −0.64 [−1.09, −0.21]. At 128 it delivered 1.44× [1.41, 1.48] with −0.15 [−0.62, +0.31] and +0.11 source points. The 128 policy exceeded the eight-read point estimates on both measures. The F1 interval against eight [−0.33, +0.95] includes losses. These operating points are descriptive. A quality screen performed on a finite sample does not guarantee future quality.
3. Against a simpler competitive reader with the *same* extra inputs, exact allocation changed 42.68 to 42.78 seconds at 96. Adding full propagation to a two-forecast design gave −0.05 F1 points [−0.34, +0.22] versus one step. The strongest speed result belongs to controlling how much the full network reads. This trial supplies no evidence for a twofold advantage due to solving the equation.

[Paired comparisons](../results/queue_live_diff.csv) · [Both quality screens](../results/queue_live_decisions.csv) · [Each arrival block](../results/queue_live_events.csv) · [Workload projections](../results/queue_live_curve.csv)

**A concrete barrier to the next factor of two.** For exact 96, writing and reloading took 7.18 seconds, retrieval 7.54, token locations 6.19 and full reading 21.41. Deciding the batch took 0.18 seconds. Making that decision free can save less than 0.5%. Even removing the whole reader stage while keeping all other stages unchanged would leave roughly 21.37 seconds, slightly more than half of 42.68. This arithmetic is conditional on the measured stages and profiling overhead. Improving the fastest method materially requires changing more than the stopping rule. The [shared-encoder experiment](../STITCH.md) tries to move interaction work into the writer and reuse retrieval states. Its extra memory also has a price. The one-forecast index was 37.67 MB and a two-forecast version 69.68 MB, before shared weights.

## 6. Can three interaction layers replace most of a fresh answer pass?

The [shared-encoder plan](../STITCH.md) reuses the ninth-layer BGE states of the question and the indexed paragraphs. A learned map connects them to a reader with three interaction layers. The [purchase rule](../STITCH-DECISIONS.md) chooses whether to consult it, whether to keep its answer and how many subsequent full calls to make. One control denies it any consultation. A second lets it see the compact location predictions. All use exact source spans.

**A successful fit can make a poor reader.** The independent held-out variance explained by a regularized linear map was 52.3% on question states, 46.9% on documents and 15.3% on the null state. That map alone missed every answer span in 1,535 positive examples and returned null on all 649 negatives. After further training, the fourth epoch minimized held-out loss, with 46.64% correct positive spans and 71.34% correct nulls. The fifth epoch had higher exact accuracy but worse loss. Five epochs cost 4,795 seconds of elapsed time over 270,131 presentations. The selected map and final layers have 5,768,450 parameters. [Mappings](../results/stitch_maps.csv) · [Training](../results/stitch_9_fit.csv) · [Selection](../results/stitch_9_check.csv) · [Weights and digest](../results/stitch_9_model.csv).

**Numerical comparison.** On the same stored encoder outputs for 48 questions and 384 pairs, the optimized GPU and reference PyTorch readers differed in three span choices, including one at rank one. The CPU implementation differed in one. The GPU mean absolute logit difference for answer and null scores was 0.00896 with a maximum of 0.0623. Similar scores can produce different spans. Live outputs below are scored directly. [GPU](../results/stitch_parity_gpu.csv) · [CPU](../results/stitch_parity_cpu.csv).

**40 methods, 10,000 distinct requests apiece.** This new trial repeats the earlier readers from a fresh write. It includes reload, retrieval, selection, all consultations and the answer with its source. Models and training are separate. Methods run in randomized order within arrival blocks on one device. The model price of a consultation was set before deployment at 30% of full depth per token. The table charges measured time. The suffix 7 identifies a price on a curve and is a descriptive comparison. Other prices and alternative validation selections remain in the full tables.

| Reader | Total seconds | Short calls | Full calls | F1 | Source hit |
|---|---:|---:|---:|---:|---:|
| Eight original checks | 277.98 | 0 | 8 | 83.41 | 88.27% |
| Earlier mixed exit | 65.30 | 0 | 1.056 | 83.86 | 89.65% |
| Rounded allocation at 96 | 39.76 | 0 | 0.944 | 82.68 | 89.45% |
| Exact allocation at 128 | **46.08** | 0 | 1.157 | 83.71 | 89.76% |
| Location only | 19.67 | 0 | 0 | 68.56 | 87.86% |
| Short reader only, one paragraph | 32.36 | 1 | 0 | 68.11 | 87.78% |
| Short reader only, eight paragraphs | 103.77 | 8 | 0 | 69.22 | 88.97% |
| Full calls only, price 7 | 62.36 | 0 | 1.214 | 84.02 | 89.71% |
| Learn the consultation value, price 7 | 66.62 | 0.338 | 1.182 | 83.95 | 89.72% |
| Predict the continuation, price 7 | 67.01 | 0.349 | 1.189 | 84.12 | 89.87% |
| Require one consultation, price 7 | 72.20 | 1 | 1.130 | 84.08 | 89.93% |

The continuation variant spent 5.25 seconds on the preview and saved 1.03 seconds of subsequent reading versus the same-price control. It kept the preview's answer on 2.27% of requests. The index grew from 37.67 MB to 164.43 MB. Its F1 difference against that control was +0.10 points [−0.03, +0.25] and its source hit increased by 0.16 points [+0.02, +0.31]. Requiring a consultation raised the source hit by 0.22 points [+0.06, +0.38]. The extra signal can help identify the source. It did not repay the time or storage here. On the [3,000 adversarial questions](../results/consult_adv.csv), the one-point continuation choice from validation scored 26.35 F1 and kept its short answer on 0.20%. Its no-consultation comparator reached 26.40.

**What held up.** The fastest reader clearing both eight-read point estimates was still the 128-token allocator. It ran 6.03× [5.99, 6.08] faster than eight checks, with F1 +0.30 [−0.33, +0.95] and source hit +1.49 [+0.93, +2.10] points. Against the previous mixed exit it ran 1.42× [1.39, 1.45] faster with −0.15 [−0.62, +0.31] F1 points. The fastest reader within a point of eight reads was rounded 96. Its F1 loss interval [−1.35, −0.06] crosses the one-point floor. Neither fastest reader needs this additional interaction layer stack.

[10,570 ordinary questions](../results/consult_test.csv) · [Selection](../results/consult_check.csv) · [Live results](../results/consult_live.csv) · [Paired contrasts](../results/consult_live_diff.csv) · [All quality screens](../results/consult_live_decisions.csv) · [Stage times](../results/consult_live_stages.csv) · [Setup](../results/consult_live_setup.csv) · [Batches](../results/consult_live_events.csv)
