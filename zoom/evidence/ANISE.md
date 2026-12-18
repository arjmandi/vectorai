# Can we recover the answers lost to earlier displays?

**Yes, most of the net shortfall on the largest screen.** On 7,830 questions, keeping all earlier words previously cost 155 complete answers at 224 words relative to independently placed screens. Planning the three displays together reduced that gap to **13** with the same evidence, answer scores, sentence guard and at most three separated excerpts. It cost 12 answers on the smallest screen. Direct competitors still won at every width.

[Geometric obstruction](ANISE-LIMITS.md) · [Test contract](../ANISE-PATH.md) · [Development study](ANISE-SELECTION.md) · [Proof and numerical condition](../THEORY.md#966-a-certificate-for-planning-several-widths)

## Human answers on the full page

The exploratory comparison uses the [same public validation panel](CARAWAY.md) and 10,000 paired normalized-title draws. The joint rule chose the best predicted score among 12 paths, varying which screen was optimized first and how much legal space it left for earlier screens. The earlier, independently chosen and new placements all use the same fitted probabilities. Only the independent path is allowed to lose words.

| Display | 48 words | 112 words | 224 words | Mean coverage |
| --- | ---: | ---: | ---: | ---: |
| Shortest first | 1,923 | 2,173 | 2,431 | 27.79% |
| Largest padded screen first | 1,903 | 2,236 | 2,586 | 28.63% |
| Joint search | 1,911 | 2,240 | 2,573 | 28.62% |
| Independent screens | 1,922 | 2,247 | 2,586 | 28.76% |

These are complete human literal answers visible anywhere on each screen. All 7,830 requests count, including no-answer cases. Against shortest first the mean improvement was **+0.84 percentage points** [0.63, 1.05]. The 48-word change was −0.15 [−0.32, 0.00]. At 112 and 224 the gains were +0.86 [0.54, 1.18] and +1.81 [1.44, 2.20]. The last two remain positive in simultaneous intervals. Compared with simply beginning at 224 words and working back, the mean change was −0.004 [−0.132, 0.127]. Trying all orders has not demonstrated a human advantage over that cheaper choice. Largest-first keeps the last independently optimal screen by construction.

The joint approach retained all earlier source positions. It kept the wider cue guard intact and spent 46.36, 108.18 and 223.33 words on average. Its 224-word answer pointer was correct at 677 literal addresses, up from 616. Both a complete marked short answer and its long context were on screen 1,981 times, up from 1,794. Correct short and long predictions supported by one annotation reached 557, up from 500. The corresponding short-answer F1 with visibility required rose from 24.97 to 26.58.

## The stronger comparison

Rivals can optimize separately at each width, choose direct products or their own fitted probabilities, and use the same cheaper and more expensive planning procedures. The strongest direct placement is reselected inside every draw. Also report single policies selected by the mean and equally constrained rivals.

| Width | Selected | Direct envelope | Difference in points | Simultaneous 95% |
| ---: | ---: | ---: | ---: | ---: |
| 48 | 24.41% | 25.57% | −1.16 [−1.58, −0.79] | [−1.67, −0.71] |
| 112 | 28.61% | 29.37% | −0.77 [−1.14, −0.46] | [−1.22, −0.39] |
| 224 | 32.86% | 33.51% | −0.65 [−0.98, −0.34] | [−1.04, −0.28] |

The mean gap was −0.86 [−1.15, −0.60]. Enforcing identical wide guards and nesting on the direct alternatives gave −0.19 [−0.37, −0.11] against the width-specific envelope and −0.04 [−0.22, +0.05] against one fixed direct rival. Outside the earlier MRQA development work the mean change from forward planning was −0.03 points [−0.07, 0.00] on 3,653 rows with only 87 literal targets. The full-panel gain was concentrated on familiar questions.

## What extra computation bought

The average predicted total was 2.474 for forward, 2.560 for largest-first, 2.565 for joint and 2.580 for independent screens. Joint planning closed 86.3% of the original gap in predicted score. On 2,643 requests the residual was at most $10^{-9}$, certifying the predicted optimum within tolerance. The original three independent screens were already nested on only 1,943 questions. The shared optimizer invoked its one-width or batched-width dynamic program 49,238 times across this selected search. Every underlying reader still had the [original retrieval and neural cost](../results/fennel_cost.csv). These are offline quality and numerical tests.

## Extra excerpts can hide the cost of a weak answer

Allowing up to three, four and then six excerpts reached 1,906, 2,273 and 2,656 complete answers. The largest display had 630 exact literal pointers. Allowing six throughout gave 1,997, 2,301 and 2,655, but only 609 exact final pointers. Those two settings have separately selected scores. The latter **trailed** the corresponding direct envelope by 0.23 points [0.15, 0.48]. At 48 words it averaged 4.83 excerpts and 2.19 fragments of four words or fewer. An additional piece of an answer can leave its explanation harder to read. These settings are diagnostics, with their own stronger rivals.

[All 180 new placements](../results/anise_eval_screens.csv) · [Paired uncertainty](../results/anise_eval_paired.csv) · [Predicted bounds](../results/anise_eval_utility.csv) · [Anonymous title counts](../results/anise_eval_stats.npz) · [Sealed placements](../results/anise_eval_paths.csv) · [Next domain](../GINGER.md)
