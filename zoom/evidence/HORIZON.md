# Can we ask new questions of a compact story?

**Yes, with a measurable loss.** On 86 stories, increasing the budget from 96 to 768 interior keys per head raised four-choice accuracy from **52.06% to 60.95%**. The complete model achieved **68.43%**. A separate reader predicted when the model would settle on its final answer. It matched 1,547 of 1,552 final choices, but its total speedup was just **1.03×**. No system met the twofold goal with comparable accuracy.

[Design before testing](../HORIZON.md) · [Grading plan](../HORIZON-GRADE.md) · [All 32 readers](../results/folio_horizon_summary.csv) · [Five comparisons](../results/folio_horizon_contrasts.csv) · [Independent replay](../experiments/horizon_replay.py) · [Rebuild](../REPRODUCE.md#gm-thirty-two-live-readers-on-all-86-development-stories)

## What information is stored?

An ordinary language model stores a key and a value for every earlier token in every attention layer. The key helps a new query locate a word. The value carries what that word contributes. We asked whether one much smaller set of functions, written before any questions arrive, could serve a whole story. For a scaled query $q$ and positive masses $m_i$ one such function is
$$
 F(q)=\log\sum_i m_i\exp(q^\top k_i).
$$
Its gradient is a weighted average of the keys. The response needed by the model is the weighted average of the **values**. One way to recover it is to add $s^\top v_i$ to each exponent and take the gradient with respect to $s$ at zero. The normalizer must also survive, since the incoming words compete with the stored story. This distinction explains why a normalized picture of the directions alone would lose information.

We generated trial queries from the existing 36-layer language model. One writer asked the model to read the story a second time. Another used a sample from the first pass, rotating the query coordinates to probable future positions. We retained the first 16 and last eight positions and allocated the remaining budget across 288 key-value heads. Each head got a fitted function, with its own keys and values. The model still reads the question through those functions. The memory does not contain a lossless table of the original text. This is a queryable numerical field. We did not ask a diffusion model to draw a bitmap.

We used the Gutenberg subset of [QuALITY](https://aclanthology.org/2022.naacl-main.391/), both question sets together, in the [development release](https://github.com/nyu-mll/quality). Of 1,552 questions, 873 carry the official difficult marker. These stories were held out of our fitting, selection and calibration. This is a public collection, so pretraining overlap is unknown. A writer saw its story and the instruction for constructing probes. It had no access to the actual questions, their answers or their lengths before committing its memory. All 86 numerical records were verified before using the public grades.

## What increasing the resolution bought

| Interior keys, mean | MB per story | Correct | Difficult | Same as full | Read, seconds | Total, seconds |
|---|---:|---:|---:|---:|---:|---:|
| 96 | 18.96 | 808 | 406 | 1,028 | 643.30 | 3,594.29 |
| 192 | 34.32 | 911 | 457 | 1,143 | 661.51 | 3,643.71 |
| 384 | 63.27 | 938 | 472 | 1,193 | 677.21 | 3,732.97 |
| 768 | 117.70 | 946 | 480 | 1,194 | 670.17 | 3,844.17 |
| All positions, four-bit cache | 273.29 | 1,058 | 536 | 1,462 | 988.71 | 3,585.10 |
| All positions, native | 971.71 | 1,062 | 542 | 1,552 | 946.68 | 3,538.41 |

The first four readers use the same one-pass ranking. We checked **18,427,392 retained positions** across successive levels. Every key survived into the next level. Fitted values and masses may change on surviving keys. Each level is a complete deployment with its own space charge. Keeping all four would take **234.25 MB** on average. A finer solution of the original 96-key function cannot restore the additional keys. A larger memory explicitly brings more of the story into scope.

| Change of budget | Answers changed | Fixed a wrong answer | Lost a right answer | Net change |
|---|---:|---:|---:|---:|
| 96 to 192 | 287 | 158 | 55 | +103 |
| 192 to 384 | 171 | 77 | 50 | +27 |
| 384 to 768 | 86 | 33 | 25 | +8 |
| 96 to 768 directly | 355 | 205 | 67 | **+138** |

The endpoint improvement was **+8.89 percentage points [6.01, 11.91]** with a 99% paired story interval. It helped 59 stories on balance, harmed 11 and tied on 16. Of the 355 changed answers, 83 switched from one wrong choice to another. On difficult questions it fixed 114 and lost 40. Greater detail helped on average. It could not guarantee a better answer to any one question. Neither a summary's fidelity nor its usefulness to a human reader was evaluated in this task.

The four-bit cache lost four correct answers overall and six on the difficult subset. It made 90 different choices. It met the two one-point quality tolerances on these sample means, though the corresponding 95% difference intervals extend to −1.15 and −1.98 points. It was slower than native. Even the widest single-pass memory trailed native by 7.47 points overall and 7.10 on difficult questions.

[All changes](../results/folio_horizon_levels.csv) · [Per story](../results/folio_horizon_moves.csv) · [Intervals](../results/folio_horizon_intervals.csv) · [How containment was verified](../src/horizon_support.py)

## Does fitting a derivative help a real model?

We held the keys fixed on a separate support selected by rereading. Each row uses 192 interior positions on average. KL measures divergence from the original distribution over the four letters in nats. The local rate error compares the response to a small angular displacement on the first request per story. Lower is better for both.

| Values and masses on the same keys | Local rate error | KL | Correct | Same choice |
|---|---:|---:|---:|---:|
| Retain the original values | **12.10%** | 1.511 | **943** | 1,163 |
| Local Attention Matching comparison | 16.74% | 2.298 | 793 | 975 |
| Relative fit | 13.25% | 1.348 | 926 | **1,165** |
| Include angular changes | 12.59% | **1.345** | 927 | 1,163 |
| Conserve mass, one step | 12.81% | 2.043 | 808 | 1,001 |
| Conserve mass, four steps | 12.70% | 1.786 | 858 | 1,062 |

The primary angular comparison changed divergence by **−0.0031 nats [−0.0170, +0.0105]**. One conservative step versus the local reference changed it by **−0.2550 [−0.5055, +0.0056]**. Both 99% intervals include zero. The latter clears an ordinary 95% interval, which was not the chosen test. More integration steps improved the point estimates in this pair. Retaining the unmodified values still recovered the most human answers of these six methods.

Conservation did fix a separate numerical problem. The [bounded writers](BARY-TRIAL.md) kept all value coordinates in range. The local reference exceeded the source range on 21,367 of 24,768 heads and its largest absolute value was 407,552. Its solves used zero fallbacks. See [the differences from the published algorithm](../MATCH.md) before interpreting this as a comparison with an external system. Different query access, calibration, allocation and arithmetic can change the result.

[Local errors](../results/folio_horizon_heads.csv) · [Value ranges](../results/folio_horizon_bounds.csv) · [Independent story totals](../results/folio_horizon_frames.csv)

## Does the writing cost pay back?

The main small memory used **28.31× less storage** at 192 keys, taking 426 ms per question with the memory ready versus 610 ms for native. That 1.43× advantage saved 285.17 seconds over all 1,552 questions. Writing the memory cost 390.48 seconds extra. The resulting total speed ratio was **0.9711 [0.9657, 0.9766]**. Native was faster even before asking about the 151 lost correct answers.

At these per-request rates, the two costs would meet after about **25 requests per story**, compared with the observed 18.05. That is a projection assuming unchanged workload mix. Increasing the number of readers can amortize the extra setup. It cannot turn a limiting ready ratio of 1.43 into 2. Against the fastest qualifying direct alternative, a full-depth reader with a small output projection, even the projection to 10,000 questions per story gives only 1.42×. The reader still misses the quality requirement.

We also tried four reductions in the upper-layer computation on a different 192-key memory. The best human score among the four ready readers faster than twice native was **697 of 1,552**, from copying earlier question states. Even without counting setup, these shortcuts gave up too much accuracy. The [dense arithmetic calculation](PREFIX.md) predicted why shrinking the story alone cannot halve the work.

[Workload projections](../results/folio_horizon_prices.csv) · [Fastest alternative at each quality threshold](../results/folio_horizon_competition.csv) · [Every reader](../results/folio_horizon_summary.csv)

## When can the reader stop?

Here every method retains the entire story cache. The primary reader predicts the final four scores from the current state and its change across four layers. It has eight opportunities to stop between layers 12 and 34. [The training comparison](VELOCITY.md) used 48 fit stories, 11 for validation and 59 for calibration, none from this evaluation. It took 3,478 seconds to prepare training caches, 1,335 to record trajectories and 73 to check them. The primary shared readout and calibration inventory adds 1.32 MB beyond each story cache.

| Actual service | Early exits | Mean depth | Matches full | Correct | Difficult | Total seconds |
|---|---:|---:|---:|---:|---:|---:|
| Full, small projection | 0 | 36.00 | 1,552 | 1,062 | 542 | 3,530.78 |
| Direct scores, 1% | 609 | 33.98 | 1,546 | **1,063** | 544 | 3,492.60 |
| Predict change, 1% | 609 | 32.32 | **1,547** | 1,062 | 543 | 3,445.03 |
| Account for order, 1% | 659 | 31.95 | 1,545 | 1,062 | 543 | **3,436.58** |
| Account for order, 5% | 1,262 | 27.55 | 1,496 | 1,047 | 530 | 3,327.47 |

The primary rule made 3,110 confidence checks. It stopped 240 times at layer 24 and 340 times at 28. No question stopped before 24. Across all the questions, five departures from the original answer included one correction and one lost answer. Disagreement was 0.322% by request and 0.332% by equal story weight. The [conditional guarantee](../THEORY.md#589-charge-the-held-out-story-for-actual-early-exits) concerns expected disagreement with a fixed teacher on exchangeable stories. It cannot establish that the teacher is right. New questions averaged 85 tokens versus 96 in calibration. The public split provides no proof of exchangeability.

**Did the choices improve over fixed computation?** We gave the fixed reader all 58 depth and prediction alternatives and allowed mixtures at the actual arithmetic cost. At that price the strongest mixture for agreement selected the state predictor at 30 layers about 60% of the time and the complete small projection otherwise. It agreed 98.99% of the time versus 99.68% for the adaptive reader. The primary change was **+0.69 points [0.11, 1.14]**. The best pair changed across the resamples. The observed pair won in just 7,430 of the 20,000 draws.

**Did the choices give better answers?** No. At the same arithmetic ceiling, raw scores at layer 28 gave **1,073** correct and **553** difficult answers, ahead of the primary reader by 11 and ten. This is a hindsight calculation from complete trajectories. It matched only 1,326 native choices. The training goal matters. Predicting what the final layer will say is a different task from finding which option is true.

The primary policy saved 10.1% of question arithmetic and 9.9% of ready time. It achieved 1.025× total speed against the fastest qualifying direct reader and trailed the order-aware alternative. Even free perfect early decisions starting at layer 12 would buy less than **1.786×** in arithmetic under the present 1% exposure limit. That limit permits at most 893 early exits on the observed story sizes. A different guarantee or a cheaper path through the question would be needed. Relaxing to 5% lost 1.37 points on the difficult subset, beyond the allowed one point.

[Static comparison](../results/folio_horizon_static.csv) · [Resampled winners](../results/folio_horizon_mixtures.csv) · [Policy inventory](../results/folio_horizon_policy.csv) · [Exposure limit](../results/folio_horizon_caps.csv) · [Shift checks](../results/folio_horizon_shift.csv) · [Stored costs](../results/folio_horizon_shared.csv)

## How to audit the claims

- We ran 32 methods on each of 1,552 questions, **49,664 timed calls**, in shuffled order. Costs include each deployment's required setup, followed by separate pretokenized questions on one shared local GPU through the four returned scores. Model startup, training, networking, tokenization and diagnostics are outside these prices. No other GPU study ran concurrently. CPU work was in progress. The uncertainties measure variation across stories, not machine-to-machine timing variability.
- The full immutable and original controls matched every letter score. Four uncached first-question checks had a small numerical difference, with maximum 0.375 and no answer changes in 86 checks. Rereading took 2,618.78 seconds for those first requests versus 50.80 seconds with native memory ready. That 51.55× gap would give a misleading comparison for a service that can already reuse the story. All four live policies matched their independently recorded replays on every question.
- Only the five designated contrasts above use **99%** intervals, with 20,000 paired story bootstrap draws and a Bonferroni adjustment for the five comparisons. They are nominal percentile intervals. Other findings are descriptive. Two comparisons supported the proposed direction, two remained uncertain and the primary time comparison favored native.
- The [public replay](../experiments/horizon_replay.py) uses the per-story numbers and 55,556 [policy records](../results/folio_horizon_replay.csv.gz). It verifies all 32 reader totals on the checked metrics, all 58 static alternatives, the transitions and all five primary intervals without a model or the original stories. It checks calculations on the recorded outcomes. It cannot independently establish the model calls or grades. [The rebuild](../REPRODUCE.md#gm-thirty-two-live-readers-on-all-86-development-stories) covers those steps.

[Input inventory](../results/folio_horizon_inventory.csv) · [Checks](../results/folio_horizon_checks.csv) · [Live receipts](../results/folio_horizon_service.csv) · [Archive checksum](../results/folio_horizon_archive.csv)
