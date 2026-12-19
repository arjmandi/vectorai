# Does the longer view help after the cache correction?

**On the second panel, a concise answer gained 3.52 word-F1 points from the longer view.** The corrected comparison passes the original adjusted threshold. The result is sensitive to the 19 titles and how the question was phrased. Independent measures of meaning do not both show a clear improvement. On 59 questions the expanded answer scored worse.

[Generation plan](../TURN-BRIEF.md) · [Correction](TRIANGLE.md) · [Original report](TURN.md) · [Regraded answers](../results/triangle_effects.csv) · [Contrasts](../results/triangle_contrasts.csv) · [Sensitivity analysis](../PERCENTILE.md)

## Two sets of questions on the same books

Each panel contains 228 questions, twelve per novel, with equal numbers needing one, two, three or four marked sources. Each larger view adds intact paragraphs while keeping the earlier evidence. The model generates a fresh answer and can reuse exactly matching prompt positions. It does not read its own earlier output.

The original comparison on the second panel used two response instructions at every budget, a replacement control and a marked-evidence control. We kept each question, paragraph, instruction, token limit, model and scoring rule. We changed which positions an earlier word could see during certain cached calls. All expected differences due to that diagnosis were replayed. The [historical study](TURN.md) remains available for timing, original outputs and protocol details.

| Word limit | First panel, original F1 | Second panel, original F1 | Second panel, concise F1 | Concise exact answers | Concise answers with all sources in view, F1 averaged over all questions |
|---:|---:|---:|---:|---:|---:|
| 256 | 23.27 | 20.27 | 27.00 | 20 | 12.45 |
| 512 | 23.16 | 22.37 | 29.02 | 24 | 14.71 |
| 1,024 | 22.92 | 22.17 | 29.49 | 22 | 16.12 |
| 1,536 | 22.83 | 20.79 | 30.52 | 23 | 17.71 |

The last column assigns zero when the screen omits any marked source. A source appearing in view does not prove that the answer used it. The concise instruction asked for a short response while preserving necessary detail, qualifications and negations. It did not truncate the answer. At the final level it produced an average of 7.23 words, against 38.29 for the original instruction on the same questions.

## The three comparisons we committed to

The long concise view is the proposed answer. The replacement control adds paragraphs from the same novel while excluding the chosen additions and marked sources. It matches the paragraph count in all 684 additions and the word count in 681. The three remaining additions are one word short apiece.

| Comparison at 1,536 words | Control F1 | Gain | Adjusted interval | Better / worse / tied |
|---|---:|---:|---:|---:|
| Original format, same passages | 20.79 | +9.730 | +6.435 to +13.594 | 115 / 65 / 48 |
| Concise format, initial 256 words | 27.00 | +3.518 | +0.029 to +7.145 | 79 / 59 / 90 |
| Concise format, replacement passages | 26.16 | +4.357 | +0.458 to +7.758 | 86 / 57 / 85 |

We used 10,000 shared whole-title draws, seed 5531, and Bonferroni two-sided intervals across the three contrasts, as specified before the original generation test. With the earlier implementation the second interval was −0.272 to +6.867. Ten of 228 final concise answers changed in the correction. Two improved, six got worse and two tied. The two improvements outweighed the declines. The mean correction at this level was +0.329 points [−0.430, +1.417]. The observation that a threshold was crossed does not show that the numerical repair is itself an accuracy intervention.

**What did we learn about the question?** Keeping the evidence fixed while specifying the answer format produced the largest effect. The original format gained +0.520 from expansion on the second panel. The estimated difference in expansion effects between formats was +2.998 [−0.129, +6.439] at the same adjusted width. The data are compatible with no difference in these two effects. The marked-evidence control got 36.75 F1. A better passage selector still needs a capable reader.

## Could the random seed decide the result?

It can on a close comparison. We [calculated the distribution](../THEORY.md#613-remove-simulation-noise-from-a-paired-title-interval) of the paired effect over all $19^{19}$ ordered title resamples by integer convolution. We reconstructed exact rational F1 from token overlap. Rounding each title's paired effect down on a grid also gives an upper limit using the maximum loss to rounding. Each reported percentile of the full distribution is within 0.001 F1 point of its computed lower bound.

| Comparison | Adjusted lower endpoint, 10,000 draws | Lower endpoint across all resamples | Upper endpoint across all resamples |
|---|---:|---:|---:|
| Earlier implementation, initial concise view | −0.272 | −0.2403 to −0.2392 | 6.8628 to 6.8639 |
| Corrected, original format | +6.435 | 6.4394 to 6.4405 | 13.5554 to 13.5565 |
| Corrected, initial concise view | +0.029 | **0.0745 to 0.0756** | **7.1204 to 7.1215** |
| Corrected, replacements | +0.458 | 0.5615 to 0.5625 | 7.7941 to 7.7951 |

The displayed brackets round outward. For the corrected comparison against the initial concise view, between 0.7159% and 0.7174% of all resamples have a nonpositive gain. With 10,000 fresh independent draws the probability of reporting a positive adjusted lower endpoint lies between **91.58% and 93.42%**. That is the repeatability of a numerical test on these questions. It is not the probability that a longer view helps a new reader. [Exact counts and finite-draw limits](../results/percentile_checks.csv)

## When did expansion help?

| Marked evidence on the second panel | Questions | F1 change | Improved | Worse |
|---|---:|---:|---:|---:|
| Became complete | 38 | +12.71 | 19 | 9 |
| Already complete | 64 | −2.13 | 11 | 18 |
| Stayed incomplete | 126 | +3.61 | 49 | 32 |

The new questions with one, two, three and four required sources gained 1.43, 3.84, 3.86 and 4.94 points respectively. Across the three waves the gains were 2.41, 6.06 and 2.09. Thirteen titles gained on average and six lost. Removing any one title moved the estimate to between +2.68 and +4.07. These summaries use known outcomes. They do not tell a live reader which questions to expand. [Subgroup and title comparisons](../results/percentile_groups.csv)

## What about meaning and the first panel?

On the second panel, mean embedding cosine increased by 0.055 [0.027, 0.085]. Two-way entailment increased by 0.022 [−0.007, +0.054]. Among the 219 shared non-abstentions those changes were +0.046 [0.020, 0.073] and +0.021 [−0.011, +0.054]. These are ordinary 95% title intervals. Both tests compare the answer and reference alone, which can misjudge short phrases. The proposed criterion for a reliable semantic improvement fails.

On the first 228 questions, 65 had complete evidence at 256 words and 103 at 1,536. The exact answer count stayed at 17. The corrected F1 difference was −0.444 [−2.635, +1.580] using the separate 5,000-draw analysis. On 38 questions gaining complete evidence, 13 improved, 12 declined and 13 tied. A vote using all the replies reached 24.45 F1. Choosing the shortest existing response reached 26.83. Those alternatives pay for all four answers. Generation time in the original comparison was 13.85 seconds per question through all four levels. The paired correction reused histories and does not replace that timing.

**Decision.** Expand when there is a specific missing source or uncertainty worth checking. Keep the initial answer available. A method that could predict which added paragraph resolves the omission would be more useful than uniformly increasing the word budget.
