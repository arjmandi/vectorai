# Can a reader look at the same passage twice?

**A second look helps on ordinary questions.** The short-first reader paid for an average of **1.72 checks** per question and scored **83.39 F1**. The eight-read reference scored 83.44. The most useful operation was allowing an incomplete answer to be checked again at full length. At the same token allowance this added 0.34 points [0.17, 0.54] relative to forbidding that action. The identical intervention changed F1 by less than 0.01 points on adversarial questions.

[Question](../RECOVERY.md) · [Estimation](../RECOVERY-FIT.md) · [Choice](../RECOVERY-PRICE.md) · [Proof](../THEORY.md#292-an-equation-for-evidence-the-first-answer-did-not-supply) · [Timed follow-up](../RECOVERY-LIVE.md) · [Rebuild](../REPRODUCE.md#bn-short-first-verification)

## What is being bought?

Start with eight proposed locations for each question. Take the cheap locator's favorite and read up to 128 source tokens, with a shorter choice allowed when needed to fit the block. Predict which full replies would supply an exact full-reader winner still missing. A passage with the right address and the wrong character boundaries is still missing. Give a premium to proposals outside the top three of retrieval or of the locator, without knowing the correct source. Spend up to 256 total input tokens per request on average within each block. This includes the first call, questions and separators. Keep the highest ranked paid quotation, replacing the short reply if the same source was read again.

The [forecasts](../results/recovery_fit.csv) use 3,072 training-side requests. Every purchase is charged at the length of its model input, even if part of the text is being read again. The search of 24,240 initial settings and 45,024 final combinations used 3,072 different development requests. It made [974 named choices](../output/recovery.json) representing 548 distinct policies. The principal one, `need_core_protected`, was chosen to protect the mean, the source score and two small groups. It is the same policy in all three panels below. These repeated evaluations on familiar datasets are exploratory.

## Where did the desired answer disappear?

| Stage | Development | Ordinary | Adversarial |
|---|---:|---:|---:|
| Questions | 3,072 | 10,570 | 3,000 |
| Correct reference location and boundaries already present | 2,611 | 8,709 | 1,520 |
| Newly supplied by the second wave | 291 | 1,009 | 273 |
| Available when the selection was made | 2,902 | 9,718 | 1,793 |
| Actually selected | 2,856 | 9,606 | 1,760 |
| Never acquired | 170 | 852 | 1,207 |
| Present but lost in ranking | 46 | 112 | 33 |

This is a loss accounting for the original eight-read choice. Perfect reranking with the same observations could repair at most 112 out of 964 differences on ordinary questions and 33 out of 1,240 on adversarial ones. A better human answer can depart from the original ranking. On ordinary questions the new response improved token F1 for 311 and reduced it for 311. On adversarial questions 225 improved and 226 declined.

The ordinary reader returned to the first passage on 627 questions, at a cost of 125,329 additional input tokens already included in the budget. This admitted a previously missing winner in 184 cases. Some other purchases then become unaffordable. The comparison below changes the whole allocation while keeping the budget fixed. Crediting all 184 as net wins would overstate the effect. On the adversarial examples just seven first passages were opened twice.

## Same allowance, different rules

| [10,570 ordinary questions](../results/recovery_test.csv) | Checks | F1 | Source | Hard F1 | Late F1 | Same tuple |
|---|---:|---:|---:|---:|---:|---:|
| All full | 8.00 | 83.44 | 88.23 | 42.26 | 58.47 | 100% |
| Protected, 256 tokens | 1.72 | 83.39 | 88.51 | 42.82 | 58.99 | 90.88% |
| Forbid a second look | 1.73 | 83.05 | 88.20 | 42.82 | 58.21 | 89.24% |
| Greedy value per token | 1.72 | 83.37 | 88.49 | 42.82 | 58.99 | 90.77% |
| Learn the integrated ranking path | 1.71 | 83.89 | 88.99 | 39.41 | 60.39 | 91.69% |
| Remove the low-rank premium | 1.68 | 83.72 | 88.86 | 30.76 | 53.09 | 94.19% |
| Original terminal ranking | 1.72 | 83.73 | 89.03 | 42.10 | 59.65 | 91.57% |
| Separately selected for averages, 192 tokens | 1.40 | 84.21 | 89.84 | 23.71 | 54.21 | 90.88% |

Hard and late mean the source ranks fourth through eighth by the cheap locator (153) or by initial retrieval (440), respectively. The [paired article intervals](../results/recovery_paired_test.csv) on the protected reader against eight were −0.05 points [−0.44, +0.38] for F1, +0.28 [−0.20, +0.80] for source, +0.56 [−3.03, +3.90] for hard and +0.52 [−1.41, +2.92] for late F1. The subgroup intervals allow losses beyond the one-point target. The exact allocation gained 0.03 points [−0.03, +0.08] over the simple greedy rule. Integrating a ranking path improves mean F1 by 0.49 points [0.24, 0.74] against the main forecast but sacrifices hard F1. This is a training target comparison. Inference uses a fitted model in both cases.

On [3,000 adversarial questions](../results/recovery_adv.csv) F1 was 24.68 versus 24.98, source hit 57.30% versus 54.23%, late F1 14.61 versus 14.66 and hard F1 12.18 versus 16.12. The last difference is **−3.95** points [−8.77, +0.13] across 174 questions. The main rule fails the difficult-case point target. See [all paired comparisons](../results/recovery_paired_adv.csv).

## What this establishes

A conditional model can purchase markedly fewer replies and retain mean answer quality in a familiar domain. The ordinary replay used 255.97 verifier tokens per question versus 1,492.61. This is neither a 5.83-fold service speedup nor a proof against a competitive direct reader. Retrieval, locator work, decision time, irregular batches, padding and a second device launch can consume much of the saving. A [registered service comparison](../RECOVERY-LIVE.md) measures these costs separately. The [access audit](../results/recovery_access_test.csv) independently called the controller with an instrumented reply function and verified the resulting paid decisions against the replay.

## Live requests on three additional collections

**The second look helped. The selected reader failed the quality and cost test.** We built an index for each collection, sent the same raw question strings to 33 readers in shuffled order per 128-request block, paid for every response and returned source locations and quotations. The 30,000 questions come from 154 additional SQuAD training articles, held apart from fitting and selecting the controller. The underlying published reader may have trained on them. Each collection has 10,000 distinct requests. A separate 10,000-request test on SQuAD development remains exploratory. See the [fixed plan](../RECOVERY-LIVE.md), [traffic](../results/recovery_panels.csv), [controllers](../output/recovery-live.json) and [time and quality totals](../results/recovery_live_combined.csv).

| Three collections together | Seconds | Reads per request | F1 | Source | Late F1 | Hard F1 |
|---|---:|---:|---:|---:|---:|---:|
| Eight in full | 822.55 | 8.00 | 85.48 | 91.18 | 65.45 | 55.45 |
| First two only | 248.83 | 2.00 | 82.07 | 87.31 | 12.92 | 27.01 |
| Earlier two-read policy | 295.82 | 2.00 | 85.28 | 91.00 | 66.19 | 53.90 |
| Earlier three-read policy | 384.06 | 3.00 | 85.49 | 91.18 | 65.26 | 55.45 |
| 128 tokens on average | 138.48 | 1.16 | 83.38 | 90.38 | 55.24 | 18.86 |
| Selected 256-token policy | **216.39** | 1.72 | **84.36** | **90.29** | **67.27** | **53.45** |
| No second look at the first passage | 216.08 | 1.73 | 83.95 | 90.19 | 66.44 | 54.18 |
| Same settings, greedy allocation | 216.22 | 1.72 | 84.34 | 90.27 | 67.41 | 53.83 |
| Predict an integrated path instead | 216.31 | 1.71 | 84.76 | 90.77 | 68.94 | 52.23 |
| Greedy, separate 320-token setting | 270.75 | 1.87 | 85.24 | 90.85 | 67.01 | 55.35 |

The [pooled comparison](../results/recovery_live_combined_diff.csv) used 5,000 paired article resamples within collection for quality and 5,000 paired request-block resamples for time. Intervals describe composition of a recorded run. They do not measure variation across training, machines or new service days.

- Relative to eight checks, the 256-token rule saved a factor of **3.80** [3.78, 3.82] but lost **1.12** F1 points [−1.37, −0.89] and 0.89 source points [−1.13, −0.65]. Late F1 rose 1.82 points [0.36, 3.19] on 1,244 questions. Hard F1 fell **2.00** points [−4.61, +0.48] on 480. The goal allowed at most one point of loss on each.
- The previous two-read rule brought the apparent speed gain down to **1.37×** [1.36, 1.37]. That earlier rule also missed the hard threshold. Of the [competing methods](../results/recovery_live_combined_criteria.csv) satisfying the four point estimates, a 320-token greedy rule cost 270.75 seconds. It starts with a full-width request and budgets the rest across the group. The 256-token policy was 1.25× as fast but failed to qualify. The 192-token policy that met just the two average criteria was faster at 199.82 seconds. Its hard F1 was 29.74.
- Returning to the original passage in full was purchased **1,890** times. Allowing that option improved F1 by **0.412 points** [0.310, 0.519] over forbidding it at the same cap. It changed 788 passage or character boundaries, and did little for the hard group. Ignoring information in the opening response lost 0.974 points [0.788, 1.163]. Replacing the greedy purchase with an exact one added 0.024 points [−0.015, +0.064]. These controls distinguish the information in an observation from the precision of the decision.
- Of 216.39 seconds, 21.43 were index construction and reopening, 20.87 retrieval, 16.60 span prediction, 155.90 neural reading and 0.92 prediction and decision for the purchase. Packing, formatting and residual timing account for the remainder. The assisted indexes totaled 114.86 MB across collections, versus 17.35 MB for unassisted search. Generic model startup, controller fitting and grading were separate. These are batch times on a shared Apple computer. The methods used the same GPU in turn.

### Was that loss confined to one sample?

| Workload | Selected seconds | F1 change | Source change | Late change | Hard change | Second look, F1 gain |
|---|---:|---:|---:|---:|---:|---:|
| [Original](../results/recovery_live_test_diff.csv) | 73.49 | −0.22 | +0.22 | −0.22 | −1.06 | +0.25 |
| [Additional 1](../results/recovery_live_part1_diff.csv) | 72.86 | −1.13 | −0.99 | +1.63 | −1.82 | +0.28 |
| [Additional 2](../results/recovery_live_part2_diff.csv) | 71.52 | −1.36 | −1.18 | +0.36 | −3.21 | +0.36 |
| [Additional 3](../results/recovery_live_part3_diff.csv) | 72.01 | −0.87 | −0.49 | +3.50 | −0.59 | +0.59 |

All changes are points against eight checks except the last column, which compares with the no-revisit control. Only the third additional panel met the four point thresholds and none cleared the joint interval and timing criterion. On the [original live requests](../results/recovery_live_test_orders.csv), 1,171 candidate sequences and 1,471 locator orderings differed from the earlier archives. Twelve questions changed membership in the late group and seven in the hard group. The live grades use the new common grouping.

**A limit on routing.** Even perfect advance knowledge of each 128-question block could not make these 33 service choices cheap enough to halve the previous time across the new panels. See the [independently checkable optimization](FRONTIER.md).
