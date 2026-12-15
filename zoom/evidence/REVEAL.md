# Can an overview change purpose while every earlier word stays?

**Yes, under a specific reading contract.** An overview and a short account need not reward the same details. We can assign a continuous release time to each word that maximizes predicted value over the entire slider while preserving the previous text and keeping marked qualifications together. On 908 long expert accounts, this retained **99.89% of the integrated reward** available to a reader allowed to withdraw words. That is a measurement of the model's preferences. Independent human reference summaries tell a more mixed story.

[Design](../REVEAL.md) · [Evaluation](../REVEAL-TEST.md) · [Derivation, §§99–104](../THEORY.md#99-a-changing-meaning-of-importance-over-an-entire-reading-session) · [Reproduction](../REPRODUCE.md) · [Earlier summary study](SUMMARIES.md)

## 1. What do the arrows mean?

A word can earn positive or negative credit per unit of slider time. Two neighboring words can earn extra credit together, for instance when completing an expression. A separate price discourages opening many disconnected excerpts. A list of directed implications prevents the reader from dropping the [recognized qualification](../SCOPE.md) of a retained fragment. The constraints are only as good as the cue list.

A tiny account at $t=1/3$ might need to name the parties, but a short account at $t=2/3$ may spend relatively more of its budget on the outcome. Define both sets of credit rates from separate predictions. Use an all-negative unary preference at the start and an all-positive one at completion. Interpolate rates between these four knots. At each inner level normalize the rates using a price calculated from the predicted benefit of an independently attractive excerpt at a target length. Of the 108 options on [454 development inputs](../results/reveal_grid.csv), the [chosen model](../output/reveal.json) used target offsets 10 and 60, a fee parameter of 0.5 and equal emphasis. These offsets are distinct from the 48- and 144-word display caps.

Each arrow is a derivative of **remaining credit**, $B_i'(t)=-u_i(t)$ for a word and $G_i'(t)=-g_i(t)$ for a link. With no remaining time, credit is zero. Integrating gives piecewise quadratics. A word entering at $r_i$ gets $B_i(r_i)$, and a pair earns $G_i(\max(r_i,r_{i+1}))$. Assigning every word one release time forces nesting for all intermediate screens, including those never sampled. Conditional on the time of the last word of a prefix, the best prefix is independent of the suffix. This gives an exact [continuous dynamic program](../native/reveal.cpp) in real arithmetic. It also lets a reader discard the model activations and reuse one list of coordinates and times. New preferences or a new question can still require new model work.

**Example.** A single word earns $1-2t$. The reader allowed to retract it shows it for the first half, earning 0.25. A permanent commitment yields at best zero, whether released at the very beginning or the very end. Two optimal schedules show opposite things halfway through. No numerical resolution can decide which is the intended reading. That is why we measure regret, stability and independent summary quality separately.

## 2. What the model wants and what people wrote

The earlier graph reader supplies two sets of word predictions from the same source. The [full numerical audit](../results/reveal_graph_test_audit.csv) covers 473,306 addresses. Independent choices at the two interior levels would retract at least one word on **511 of 908** inputs. Optimizing the entire continuous path achieved 74,540.44 aggregate credit versus 74,622.07 with pointwise reselection. There were 79,056 release events, averaging 87.07 per account. The maximum absolute difference between the optimized and separately re-integrated value was $7.4\times10^{-13}$. No word in the earlier capped view was lost. Stopping before an indivisible event shortened 17 tiny and 71 short views.

Evaluate [Multi-LexSum](https://huggingface.co/datasets/allenai/multi_lexsum) using a **long expert account** as the input. Each number below is unstemmed ROUGE-L F1 in points. The first target exists on 312 cases, the second on 616. The equal-weight column averages those two numbers. The final column uses only the 312 cases with both references. The only parameter selection for this solver was on development examples. We have used this test cohort to study other designs, so the comparisons are exploratory.

| Method | Tiny | Short | Equal weight | Both references |
|---|---:|---:|---:|---:|
| Use short preferences at both stages | 17.71 | 44.04 | 30.87 | 29.25 |
| Choose tiny first, then extend greedily | 22.23 | 41.80 | 32.02 | 29.84 |
| Choose independently at both knots | 22.68 | 44.06 | 33.37 | 31.77 |
| Earlier graph editor with cue constraints | 21.94 | 44.24 | 33.09 | 31.61 |
| Earlier direct editor, no cue constraints | 22.68 | 44.33 | 33.50 | 31.89 |
| Grid at the four knots only | 12.03 | 39.05 | 25.54 | 23.84 |
| 25 grid points | 22.80 | 43.98 | 33.39 | 31.83 |
| **Continuous progressive session** | **22.94** | **43.98** | **33.46** | **31.87** |
| Continuous without protecting cues | 23.30 | 44.09 | 33.69 | 32.08 |
| Released PEGASUS and BART, can rewrite | 25.84 | 42.59 | 34.22 | 33.66 |

[Score table](../results/reveal_graph_test.csv) · [Account-paired differences](../results/reveal_graph_test_diff.csv) · [Prediction and display code](../experiments/reveal_test.py)

* Changing the preference helps. The continuous session gained **2.59 points** [2.12, 3.04] over the single-preference version and 1.45 [1.11, 1.81] over the greedy policy at equal weight. Versus the cue-protected earlier editor the first view gained 1.00 [0.31, 1.70], while the longer one lost 0.26 [0.04, 0.50]. The overall interval includes zero before rounding.
* The direct editor remains competitive. The continuous difference was −0.04 [−0.47, +0.38]. Against the two released generators the first view lost 2.90 points and the longer one gained 1.39. The equal-weight difference was −0.76 [−1.69, +0.12], but on the same 312 cases it was **−1.80 [−2.85, −0.83]**. Missing references change the conclusion.
* The continuous screens averaged 22.15 and 105.36 words in 3.68 and 3.92 excerpts. None of the scored views were empty or over budget. Removing the cue rules allowed at least one marked dependency to break on 47.12% and 56.33% of the respective views. With the rules, the violation rate was zero. That addresses a syntactic test, with no assurance of factual completeness or fluency.
* Grid precision alone did little after the first few refinements. Against the 25-point method the overall increase was 0.07 [−0.15, +0.28]. The finer solution is most compelling when one needs the actual optimum, **all** levels, or explicit information about which addresses are stable.

## 3. Where precision costs time

The [first comparison](../results/reveal_time_test.csv) starts with the same model-supplied rates on the same machine and includes all release times and traceback. It excludes shared model inference, reading the record, and screen formatting. Native FP64 calculations, 75 random groups, three interleaved repetitions, sums of within-group medians and 5,000 paired group resamples. Errors are integrated regret divided by account length. The disagreement column counts accounts with any word difference on either capped screen.

| Time nodes | Seconds for 908 | Worst regret per word | Above $10^{-6}$ | Screens differ |
|---|---:|---:|---:|---:|
| 4 | 0.040 | 0.05368 | 908 | 908 |
| 25 | 0.082 | 0.000683 | 908 | 810 |
| 97 | 0.255 | 0.0000351 | 908 | 435 |
| 385 | 1.007 | 0.00000197 | 678 | 148 |
| Sufficient grid, mean 1,039 | 2.723 | $2.06\times10^{-7}$ | 0 | 54 |
| 1,537 | 3.888 | $1.32\times10^{-7}$ | 0 | 35 |
| 6,145 | 17.426 | $8.1\times10^{-9}$ or less | 0 | 11 |
| Continuous | 0.392 | Reference | 0 | 0 |

[Per-input errors](../results/reveal_time_test_rows.csv) · [Paired block times](../results/reveal_time_test_blocks.csv)

Using the same random rounding threshold for every word preserves all order constraints. This yields an analytical $O(h^2)$ grid error bound for cell width $h$. The continuous calculation was **6.95×** [6.87, 7.03] faster than a grid sized by this sufficient rule, but the rule can overpay. It was 4.80× slower than the 25-point grid. This comparison alone establishes no advantage over an optimized adaptive solver, nor a speedup for end-to-end question answering.

### A stronger numerical competitor

The [next comparison](../REVEAL-GRID.md) gave the grid a development-selected size. We also built a stronger competitor. After solving on the grid, move each consecutive group that entered together to its best continuous time within half a grid cell on either side. Neighboring groups remain ordered. These independent corrections cannot hurt predicted reward. They sometimes repair many screen changes. At 25 points they reduced disagreements from 810 to 316 accounts, and reduced the mean per-word error by 74%.

| Development loss target | Uniform grid and time | Corrected grid and time | Continuous time | Continuous speed relative to corrected | Corrected screens differing |
|---|---:|---:|---:|---:|---:|
| $10^{-4}$ | 73 · 0.205 s | 49 · 0.159 s | 0.412 s | 0.39× | 104 |
| $10^{-5}$ | 193 · 0.531 s | 145 · 0.415 s | 0.412 s | 1.01× | 22 |
| $10^{-6}$ | 577 · 1.555 s | 289 · 0.797 s | 0.412 s | **1.94×** | 8 |
| $10^{-7}$ | 1,729 · 4.518 s | 961 · 2.579 s | 0.412 s | **6.27×** | 0 |

[Development curve](../results/reveal_grid_dev.csv) · [Frozen choices](../output/reveal-grid.json) · [Full comparison](../results/reveal_grid_test.csv) · [Blocks](../results/reveal_grid_test_blocks.csv)

These times are from one new paired run. Both grids met their selected empirical targets on every test account except the finest uniform grid, which missed twice. At $10^{-6}$ the continuous advantage over the stronger corrected grid was 1.94× [1.92, 1.96], versus 6.90× over the analytical grid in the same run. At $10^{-5}$ the corrected method tied [0.994, 1.023]. At $10^{-4}$ the corrected version won. The time benefit of solving the continuous problem depends on the precision actually required.

## 4. Where the frontier grows too large

On a synthetic chain of 1,048,576 sites with random coefficients the continuous solver took about half a second. A much shorter chain posed a harder problem. We made the first preference rise smoothly along the text and the second decrease, then mixed the same random neighboring implications into both examples. At 65,536 sites the [original stress run](../results/reveal_stress.csv) stored **682.74 MB** of predecessors. These are counts of actual entries times record width, excluding capacity, temporary arrays, inputs, outputs and the per-site index. Peak process memory can be larger.

**First attempted repair.** Use two coarse problems with lower and upper gains to exclude impossible release times. This has a proof for nonnegative links. It can also increase fragmentation as the interval boundaries change. On the 8,192-site smooth example the [bracket-only variant](../results/reveal_bound_stress.csv) took 1.63 s against 0.124 s without bracketing. This failure is why there is no unconditional bracketing step in the proposed reader.

**Second repair.** Save the optimizing predecessor, then simplify the working function. Replace a collection of quadratic pieces by one quadratic only after measuring the largest positive and negative discrepancy over every piece. Their difference bounds the maximum loss charged to this step. Adding these differences gives a regret bound for the recovered source addresses. The first [residual implementation](../results/reveal_bound_stress.csv) took 0.100 s versus 3.279 s and 13.11 MB versus 682.74 MB on the opposing case. It was [slower on ordinary accounts](../results/reveal_bound_book.csv).

**Third repair.** Check residuals only when the frontier exceeds 32 arcs, retaining the original unshifted arithmetic and simpler traceback allocation. Cap each attempted charge at $10^{-8}$ per word. In this implementation additional predecessor entries can stand for the same choice at different times. This spends some memory to avoid extra tests.

| Input | Exact | Switch at 32 | Ratio and paired interval | Trace entries in decimal MB, exact → switched |
|---|---:|---:|---:|---:|
| 908 accounts | 0.406 s | 0.385 s | 1.05× [1.05, 1.06] | 68.29 → 66.96 total |
| 1,048,576 random | 0.496 s | 0.496 s | 1.00× [0.98, 1.03] | 91.39 → 91.39 |
| 65,536 opposing | 3.376 s | 0.096 s | **35.33× [34.34, 36.58]** | 682.74 → 21.48 |

[Real-input timings](../results/reveal_guard_book.csv) · [Stress timings](../results/reveal_guard_stress.csv) · [Original bounds protocol](../REVEAL-BOUNDS.md) · [Numerical audit](../REVEAL-AUDIT.md)

The difficult case had a per-site error bound of $4.81\times10^{-11}$ and re-evaluated error of $1.69\times10^{-12}$ or less. Neither of the two tested screens changed on the accounts. The same refactored kernel with compression disabled took 0.389 seconds on those accounts, so almost all the modest ordinary-case gain can be achieved without simplifying anything. The looser nine-arc version was faster again but changed 21 word decisions. Three or seven repetitions of one synthetic chain estimate timing variability only. They are not independent books. There is no general bound of 32 on the resulting number of arcs. In the first bounds tables the grid storage column is the *logical* full trace. For the million-site grid the code actually stores a 1,024-row block and forward checkpoints, making that estimate inapplicable to peak memory.

## 5. Which decisions are stable?

A word can move across a display boundary at nearly zero cost. Compute a stronger check by asking how good the **entire** schedule can be if word $i$ enters at exactly $s$. Run the continuous solver from each end, combine the two conditional values, and subtract the duplicate contribution of the middle word. This is a continuous version of a [max-marginal](https://proceedings.mlr.press/v9/weiss10a/weiss10a.pdf#page=3). Discard release times whose best possible schedule is too poor. Every remaining interval from earliest to latest encloses the time for that word in every competitive schedule. With a word cap, bound the first excluded event as well. This check is stricter than seeing the same screen in two trial runs.

| Allowed regret per word | Average uncertain fraction across the slider | Both raw screens certified | Both capped screens certified | Accounts with a witnessed capped change |
|---|---:|---:|---:|---:|
| 0 + numerical padding | 0.0059% | 896 / 908 | 812 / 908 | 0 |
| $10^{-8}$ | 0.133% | 660 / 908 | 610 / 908 | 1 |
| $10^{-6}$ | 1.36% | 92 / 908 | 89 / 908 | 4 |
| $10^{-4}$ | 19.17% | 0 / 908 | 0 / 908 | 648 |

[Conditional analysis](../results/reveal_guard_book_audit.csv) · [Per-document details](../results/reveal_guard_book_audit_events.csv) · [Long-chain analysis](../results/reveal_guard_stress_audit.csv) · [Independent finite oracle](../tests/test_reveal_audit.py)

The uncertain fraction averages over words and continuous slider times. “Both” requires **every** decision at two particular time points. A witnessed change is an actual competing path obtained from the tested approximations, independently re-integrated and strictly within the allowed loss after a numerical margin. The witnesses are a lower bound. If a pair of views cannot be certified, it may still be unique. At the smallest allowance 905 tiny and 899 short raw views were certified, falling to 888 and 829 after capping. Compulsory co-release makes the conservative cap check inconclusive in some cases.

The exact conditional pass took an additional 1.77 s across 908 accounts for all four tolerances. The switched calculation obtained the same counts, charging 1.73 s. For the million-site random chain its separate check took 2.21 s with 0.57 MB of active saved polynomial records in checkpoints and the current block. Inputs, outputs, workspace, allocator capacity and the earlier solution are excluded from this last memory figure. We use FP64 and lower the cut by $2\times10^{-11}\max(n,|v|)$, where $n$ counts words and $v$ is a feasible total reward. Proofs assume real arithmetic. A formal floating-point certificate would require outward rounding throughout.

**Product decision.** Store the chosen release addresses to make exact repeat visits cheap. If the reader needs confidence that alternative near-optimal decisions agree, pay for the conditional analysis during compilation. Preserve the underlying passage and show more context whenever key words remain unresolved. The document's own changing reward model can be internally consistent and still omit an important fact.
