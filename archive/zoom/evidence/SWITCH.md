# How much of selective reading survives a change of solver?

**One update kept 3.48 of the 3.71 F1 points gained over a fixed mixture.** We replaced the second compact reader, refit its confidence on a separate queue and repeated the service. At exactly 1,535 full reads for 2,048 questions the equilibrium reader led the stronger of two replacements by **0.23 points [−0.15, +0.41]**. We can defend the decision to vary the amount of reading on these questions. The data leave the contribution of the equilibrium uncertain.

[Intervention](../SWITCH.md) · [Earlier service](CASHEW.md) · [Training comparison](SUMAC.md) · [Differences with each rival](../results/switch_effects.csv) · [All comparisons](../results/switch_paired.csv)

## What changed?

The three existing models learn how to combine evidence at different scales. One constrains the response at each scale to the equilibrium value, one takes a single update and one learns independent gains. We retained the features, capacity, source nomination, first compact reader, dispatch mechanism and full reader. All three still have access to positions. The equilibrium implementation uses a formula. This is a test of that constraint in a trained reader. None of the three calls the original AI that draws a numerical grid.

Each [calibration](../results/switch_fit.csv) had 80 inputs and the same 1,879 eligible examples out of 2,048 on the first 48 articles. All three designs matched the earlier values. The equilibrium fit reproduced the earlier predictions exactly. On the second 48 articles each service built its own index from 2,020 raw paragraphs, searched without the answer key, paid for every full call and returned literal intervals. Each ran twice, in opposite orders, both normally and after shuffling its opening bids. All repeated archives agreed. A serial scheduler verified each delivery. The [equilibrium comparison](../results/switch_history.csv) also reproduced the original and shuffled scores and bills over the full resampling panel.

| Reader | F1 | Gain vs equal-work mixture | Gain vs its own shuffled bids | Correct source | F1 on late retrieval / late locator |
|---|---:|---:|---:|---:|---:|
| Equilibrium | 85.39 | +3.71 [2.63, 4.14] | +3.99 [2.93, 4.97] | 92.24 | 62.60 / 51.32 |
| One update | 85.15 | +3.48 [2.39, 3.97] | +3.61 [2.58, 4.50] | 92.24 | 62.60 / 51.32 |
| Independent gains | 85.11 | +3.44 [2.41, 3.92] | +3.55 [2.43, 4.64] | 92.29 | 63.18 / 51.32 |

[Full scores](../results/switch_scores.csv). The 77 late-retrieval and 27 late-locator cases are defined in advance. The single affordable fixed depth scored only 70.21. We use the stronger 81.67 mixture in the table. Eight reads scored 86.15. We resampled the same articles 10,000 times, recomputed spending on every resampled queue and compared at identical total work. The mixture frontier and the better of the two replacement readers were each recomputed within each draw. These are exploratory intervals on familiar training articles. They do not measure transfer.

## Where did the system make different decisions?

All 2,048 initial locations agreed. With one update, 331 proposed spans and all confidence estimates changed. We redirected 70 of 1,535 full calls. Depth changed for 136 questions. The final source or interval changed for only 38, including 33 with changed depth and five at unchanged depth. For independent gains the same counts were 327 proposals, 64 redirected calls, 124 changed depths and 32 changed intervals, six at unchanged depth.

One of 1,471 common full calls between equilibrium and independent gains changed its returned boundary. The two strings have identical tokens under the answer scorer. All 1,465 common calls with one update returned the same boundaries. Comparing schedule and proposed answers together can mix their effects. [Change counts](../results/switch_movement.csv)

## Why the application test remains open

| Reader | Largest deficit vs eight reads | One-point test on this queue | All four quality floors in 10,000 draws at one point | Joint passes, strict / one point |
|---|---:|---|---:|---:|
| Equilibrium | 0.760 | Pass | 3,282 | 45 / 86 |
| One update | 0.992 | Pass | 2,542 | 19 / 45 |
| Independent gains | 1.032 | Miss | 2,484 | 15 / 38 |

The [joint test](../results/switch_joint.csv) requires a positive F1 gain over an equal-work mixture, protection on all four outcomes and at most half the full reads of the cheapest qualifying competitor. All three had a positive gain on all draws. With the one-point allowance the read ratio was 2.0009× [1.26, 3.17], reaching two in 3,620 draws. Under strict parity the ratio was 2.3140× [1.44, 3.87], yet every candidate failed strict quality on the observed queue. The original [131,316-policy menu](MACADAMIA.md) is a common reference. Repricing a larger set of compact alternatives could lower the ratio. The fractions of successful draws describe sensitivity to the observed article mix.

## Cost of serving and cost of checking

| Reader | Service seconds, first / reverse | Mean | Full model input positions | Extra audit calls | Audit seconds, first / reverse |
|---|---:|---:|---:|---:|---:|
| Equilibrium | 20.11 / 16.25 | 18.18 | 258,765 | 191 | 11.42 / 11.16 |
| One update | 17.81 / 16.24 | 17.02 | 257,072 | 192 | 11.27 / 11.06 |
| Independent gains | 18.56 / 16.45 | 17.50 | 259,142 | 201 | 11.43 / 11.22 |

[Both clocks and all shuffled runs](../results/switch_time.csv). Setup, opening and reading, dispatch, constructing the answer strings and checking their literal intervals are charged. Each index was 289,330,967 bytes. General assets were loaded separately, averaging 0.20, 0.09 and 0.09 seconds respectively. The two other running numerical studies were suspended during these services. The timing differences between orders alone preclude a speed claim.

After sealing the deliveries we separately bought the remaining observations needed to replay the paired queues. No audit purchase could influence a delivered answer. Each replay uses the observations in its own run. The separate serial audit, training and uncertainty calculation are research expenses. This comparison uses 2,048 requests and cannot settle the cost target at 10,000.
