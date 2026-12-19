# Can we save expensive reading without sacrificing difficult pairs?

[Decision review](../../REVIEW.md) · [Source audit](PAIR-RELEASE.md) · [Plan](../PAIR-FALLBACK.md) · [Post hoc check](../PAIR-FALLBACK-SCOPE.md) · [Proof](../THEORY.md#1061-what-does-the-best-query-independent-mix-of-early-decisions-cost) · [Replay](../REPRODUCE.md#rk-does-the-early-decision-help-a-strong-final-reader)

**The early screen has measurable value. Its savings do not transfer at the required level.** With the more conservative of two historical error allowances, HotpotQA needs 2,820 full decisions instead of 7,384. On the observed questions we lose no correct pair from the published reader. The simpler score-gap rule reaches the same total number correct with 3,075 full decisions and far fewer preliminary model calls. On MuSiQue even the most aggressive of all 50 rules cannot halve full decisions.

This is an **exploratory replay** of a supporting-passage task. We measure how well we can direct a fixed number of full decisions. Neither elapsed time nor individual passage reads can be recovered from this comparison. The stopping rules and the readers do not require a learned differential-equation solver.

## Change only what happens after we defer

The [earlier adaptive system](../TICKET.md) first proposes a pair from word matches, then, if needed, buys small-model scores on at most four proposed pairs. It can stop after either stage. We kept each original early decision. Only if the system asked for more did we substitute the corresponding [HotpotQA](https://github.com/canghongjian/beam_retriever/blob/902980bfb5bd47a963569ab9c3621fd5ae81204a/results/retrieval/hotpot_pred_best_retr.json) or [MuSiQue](https://github.com/canghongjian/beam_retriever/blob/902980bfb5bd47a963569ab9c3621fd5ae81204a/results/retrieval/musique_pred_best.json) passage set released by the authors of [Beam Retrieval](https://aclanthology.org/2024.naacl-long.96.pdf#page=7). This assumes the same output on a subset. We also used the saved decisions of our local width-two run, which scored higher on HotpotQA but much lower on MuSiQue.

The original 0.10% rule was the primary comparison. The 0.05% rule uses a more conservative calibration. We looked more closely at it **after** seeing the results of all 50 choices. The percentages refer to error allowances in training. In particular 0.10% does not limit actual mistakes to one per thousand here.

| Final reader and screen | Exact pairs on all questions | Correct when absent from the first four | Questions sent to small model | Full decisions |
|---|---:|---:|---:|---:|
| HotpotQA release alone | 7,204 / 7,405 | 46 / 88 | 0 | 7,384 |
| Primary | 7,212 | 44 | 4,264 | 1,937 |
| Conservative | 7,211 | 46 | 7,261 | 2,820 |
| Conservative score gap | 7,211 | 46 | 3,982 | 3,075 |
| MuSiQue release alone | 1,051 / 1,252 | 218 / 348 | 0 | 1,252 |
| Primary | 1,053 | 217 | 1,187 | 1,002 |
| Conservative | 1,051 | 218 | 1,252 | 1,076 |

The 21 HotpotQA questions with only two candidates have a forced choice. All quality scores include them. Both sides pay zero full decisions on those 21. A small-model purchase is a question, including scoring its proposed pairs. Some questions go through both stages.

**Why the conservative setting matters.** The primary screen wins 11 pairs and loses three compared to full reading on HotpotQA. Two losses occur on the 88 questions lacking a correct early proposal. The conservative screen wins seven and loses zero. Four of its early answers are wrong, but the full reader got those wrong too. On local width-two decisions it scores 7,222 against 7,220 with no lost pairs. The simpler conservative gap policy wins eight and loses one against the release. A high score alone does not distinguish these error patterns.

**Why a better final reader matters.** The primary rule on MuSiQue goes from 752 correct with the previous reader to 1,053 with the substitution, a gain of +24.04 points [21.26, 26.88]. The released reader alone got 1,051. We have located a weakness of the original system, without training or timing a replacement. A preliminary gate and a strong final model can be complementary.

[All recorded outcomes](../results/pair_release_swap_panels.csv) · [Pairwise effects](../results/pair_release_swap_paired.csv) · [Hard-case losses](../results/pair_release_swap_scope.csv)

## Would randomly spending the same amount do as well?

Give a direct competitor the word and small-model scores on all four proposals for free. Let it choose **any nonnegative weight** for combining them, then independently spend a full decision on any fixed fraction of nontrivial questions. There are exactly 970 global decision patterns on HotpotQA and 694 on MuSiQue under the stated tie rule. The strongest cheap patterns reached 95.89% and 57.83% exact, respectively. We also allow the competitor to pick a different best weight per measure, reselected on each draw. These are strong controls within this specific menu. They do not cover a reader trained with other evidence.

| Comparison to the best fixed mixture, published final reader | Exact gain, points [95%] | Set F1 gain [95%] | Full calls saved relative to always calling |
|---|---:|---:|---:|
| HotpotQA primary | +1.13 [0.81, 1.42] | +0.56 [0.40, 0.72] | 73.77% |
| MuSiQue primary | +5.38 [4.62, 6.09] | +3.41 [2.92, 3.84] | 19.97% |
| HotpotQA conservative, simultaneous | +0.95 [0.54, 1.37] | +0.47 [0.06, 0.89] | 61.81% |
| MuSiQue conservative, simultaneous | +3.67 [2.08, 5.27] | +2.34 [0.75, 3.94] | 14.06% |

Primary intervals are pointwise. The conservative rows use simultaneous centered bands for all 50 rules and both measures within the panel and final reader. Both measures improve against the matched fixed mixture even though the hard-case and cost requirements can fail. The [full sensitivity table](../results/pair_release_swap_intervals.csv) gives a nonzero price to the primary rule's small-model purchases. At one fifth the price of a full decision the MuSiQue advantage in exact score falls to +0.47 [−0.02, +1.25].

## Does the cheapest adequate control also need twice the work?

On HotpotQA, a fixed mixture matching both exact pairs and set F1 **with no loss** must use every full decision to match the release. At one point allowed, it needs just 28.11% of them. Requiring the same floor on the 88 hard cases raises the necessary fraction to **98.09%**. That is because none of the four cheap proposals can ever succeed on those cases. The corresponding MuSiQue fractions are 100%, 96.17% and 98.40%. We [verified exact feasible mixtures](../results/pair_release_swap_limits.csv) for each observed panel, including both quality measures, using integer score counts.

| HotpotQA using the release | Primary, 0.10% | Conservative, 0.05% |
|---|---:|---:|
| No loss overall | 3.81× | 2.62× |
| No loss overall and on hard cases | Fails quality | 2.62× |
| One point allowed overall | 1.07× | 0.74× |
| One point allowed overall and on hard cases | Fails quality | 2.57× |

These are ratios of required final decisions. A value below one means the fixed policy can spend less. At no loss, 37 of the 50 choices meet all counted-work checks on HotpotQA before the hard-case guard and **four** after it. The conservative screen keeps its strict result in 10,000 of 10,000 paired draws with that guard. The primary does so in 1,340. These frequencies describe the observed data. **A bootstrap of zero observed losses cannot model unseen losses.** A separate simultaneous 95% band on full-pass ratios over all 50 choices is wide, [1.65, 3.58] around 2.62× for the conservative rule. This is a useful candidate for a fresh test.

On MuSiQue, even the most aggressive rule still calls the full reader **678** times for 1,252 questions. It gets 1,011 pairs, 40 fewer than the release. The budget for a twofold reduction against always calling is **626**. No fixed lottery over these rules can use fewer than 678 in expectation, even without any quality constraint. The conservative rule saves only a factor of 1.16.

[Joint resamples](../results/pair_release_swap_joint.csv) · [Primary thresholds](../results/pair_release_swap_thresholds.csv) · [Simultaneous bands](../results/pair_release_swap_bands.csv)

## When do the extra small calls cost too much?

If one small-model purchase costs $u$ times one full decision and all else is free, the conservative screen on HotpotQA costs $2820+7261u$. Halving the full reader's 7,384 requires **$u\le 0.1201$**. The simpler conservative score-gap screen costs $3075+3982u$ for the same total number correct and the same hard-case total. It becomes cheaper when **$u>0.0778$**. These [break-even points](../results/pair_release_swap_terms.csv) assume constant marginal costs and omit index construction, lexical ranking, scheduling and output. Batching may change the prices. No elapsed time is assigned to saved decisions. The [earlier live experiment](PAIR-RELEASE.md#how-much-speed-survives) timed a different final reader.

## Reproducibility

We reconstructed the routes from the two fixed learned error predictors under an input-file guard, before attaching reference outcomes. All 75 configurations per collection matched the historical routes and early pairs across both sets. We enumerated the global-weight intersections using exact rational values of stored scores. Each paired draw resamples groups of normalized question strings (7,405 on HotpotQA and 1,249 on MuSiQue), carrying both scores, stage counts and membership of the hard subset. We did 10,000 draws per panel, repeated all calculations and checked the primary results with the all-rule computation. Labels never determine a route. The analysis is exploratory because these development panels have been studied repeatedly.

[Proposal inputs](../results/pair_release_proposals.csv) · [Historical checks](../results/pair_release_routes.csv) · [Direct mixture choices](../results/pair_release_swap_direct.csv) · [Code](../experiments/pair_fallback_report.py)
