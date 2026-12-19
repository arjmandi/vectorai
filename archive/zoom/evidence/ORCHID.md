# Can gradients tell us which sentence matters?

[Question](../ORCHID.md) · [Frozen choices](../ORCHID-FIT.md) · [Earlier manuscript comparison](HICKORY.md) · [Argument](../THEORY.md#944-confidence-can-move-in-exactly-the-wrong-direction-for-a-display)

**The derivative added almost nothing over attention.** On 1,044 papers, adding the sensitivity of Qwen3 4B's confidence to the same reader with attention changed mean ROUGE-L by +0.005 points, with paired 95% limits of −0.116 to +0.125. The three views kept the same earlier words. They lost to the strongest direct alternatives at every allowance. The primary panel and two additional panels have been studied before. These are exploratory tests on a fixed menu. Each width has its own human writing target, unlike a fixed question about a book.

## The path from the book idea to this test

- **Information.** The titles and source words come from the earlier manuscript experiment. There are 315,782 extractive choices on 3,786 papers, with 1,263 for fitting, 384 for selection and 2,139 for evaluation. The model sees each sentence touched by at least one choice in full. An existing first stage has already chosen the menu. There are 79,288 touched sentences among 181,705 available to this stage. No target enters a prompt.
- **Model.** A frozen four-bit Qwen3 4B Instruct reads a common prefix. Three separate suffixes ask which sentence best serves each purpose. Each sentence has a distinct one-token label. The numerical outputs are scores for existing labels. Source words come only from the recorded text.
- **Differential equation.** Reduce the visibility of the displayed keys by multiplying attention weights before normalization by $e^{-t}$. A head's probability $p$ on the selected keys obeys $dp/dt=-p(1-p)$ with other incoming quantities fixed. If $c$ is the sum of its log-gate derivatives and $d=1-e^{-t}$, the estimated loss from this head is $dc/(1-dp)$ with the original downstream derivative held fixed. This is exact for that head's frozen linear readout. It is an approximation to the whole network. See the [derivation](../THEORY.md#919-attention-log-gates-as-an-intervention-field).
- **Resolution.** We measured the tangent at full visibility and finite changes at 50% and 95% attenuation. Varying the strength of an intervention is different from increasing spatial resolution. The [word grid](PETAL.md) tests the latter directly.
- **Choice.** Among 2,268 [development configurations](../results/orchid_selection.csv), the [chosen method](../output/orchid-selection.json) used the tangent, joint loss, 384 rounds, a half blend with the older projection and width weights 0.8, 1, 1. We kept 77 configurations and 17 archived alternatives. The main direct comparison uses 38 non-derivative configurations and those 17, including separate choices at each width. The answer-key solutions are ceilings only.

## The test at each allowance

Scores are on a 0–100 scale. The mean rival may use different methods at each width, chosen again in each of 10,000 paired article resamples. Parentheses give pointwise 95% limits for the difference in points. [All scores](../results/orchid_outcomes.csv) · [Pointwise and simultaneous limits](../results/orchid_paired.csv)

| Set | Words | Chosen | Strongest direct | Difference |
|---|---:|---:|---:|---:|
| Main, 1,044 | 48 | 30.759 | 30.952 | −0.193 (−0.765, −0.006) |
| | 112 | 41.806 | 42.640 | −0.834 (−1.070, −0.678) |
| | 224 | 25.585 | 26.015 | −0.430 (−0.597, −0.329) |
| | mean | 32.716 | 33.202 | −0.486 (−0.722, −0.421) |
| Transfer, 176 | 48 | 31.884 | 33.356 | −1.472 (−3.213, −0.399) |
| | 112 | 38.641 | 39.764 | −1.123 (−1.730, −0.698) |
| | 224 | 26.532 | 27.302 | −0.770 (−1.169, −0.484) |
| | mean | 32.352 | 33.474 | −1.122 (−1.797, −0.746) |
| Remaining, 919 | 48 | 29.811 | 30.354 | −0.543 (−1.160, −0.245) |
| | 112 | 33.617 | 34.190 | −0.573 (−0.812, −0.439) |
| | 224 | 25.783 | 26.362 | −0.579 (−0.733, −0.440) |
| | mean | 29.737 | 30.302 | −0.565 (−0.807, −0.463) |

On the main panel the simultaneous interval spans zero at 48 words (−0.892 to +0.074). The other two levels remain below zero. Among **nested** alternatives alone the mean difference is −0.107 (−0.293 to −0.035). Relative to the single strongest nested mean policy the difference is −0.035 (−0.182 to +0.045). Matching every choice and replacing the derivative with the finite response gave no clear advantage to either, with tangent minus finite +0.044 (−0.073 to +0.161). The gap to a shuffled comparison was −0.003 (−0.125 to +0.115).

Dropping nesting at the same settings brought mean overlap up to 33.073. It removed earlier words for 1,022 of 1,044 papers. The nested choice with reference access reached 36.730, including 40.283 at the short width. The independent ceiling was 38.235. There is substantial room to choose more useful short content on the current menu. The hard requirement to keep earlier words cannot explain the entire gap.

## Did preserving source words preserve meaning?

The chosen path lost zero earlier positions on all 2,139 evaluation papers. The main views averaged 16.47, 103.88 and 202.52 words under their respective limits. The registered protection kept all 672 touched marked sentence occurrences intact on the main set. A wider dictionary found 895 marked occurrences, 205 sliced and 119 omitted markers across 95 of 3,132 displays. Across all three panels there were 220 omitted markers in 173 of 6,417 views. These are lexical warnings. Establishing reversals would require examining what the statement asserts. [Caution counts](../results/orchid_cautions.csv) · [Test with human edits](LILAC.md)

## Numerical and time checks

The [24 pilot label choices](../results/orchid_forward.csv) agreed with separate execution despite a maximum logit discrepancy of 0.9934. For eight fitting articles, three candidate excerpts and three requests per article, [actual interventions](../results/orchid_interventions.csv) gave the following descriptive results. The 72 measurements at each setting share inputs.

| Reduction | Correlation with observed change | Correct signs | Mean absolute error | Error predicting no change |
|---:|---:|---:|---:|---:|
| 12.5% | 0.300 | 42/72 | 0.191 | 0.203 |
| 50% | 0.674 | 51/72 | 0.215 | 0.292 |
| 95% | 0.711 | 48/72 | 0.363 | 0.452 |

The tangent's correlation with a central difference at log step 0.125 was only 0.114. Rounding and a finite step can both contribute. The numerical model has not been validated as an exact surrogate for an entire changed network.

The [five acquisition records](../results/orchid_charges.csv) total 3,200,580 prefix tokens and 355,884 new ones. Recorded observation time was 14,915.66 s including 12,452.10 s on prefixes and 827.55 s on derivatives. The [fitting stage](../results/orchid_fit_cost.csv) took another 1,473.16 s. The three [main](../results/orchid_main_planning.csv), [transfer](../results/orchid_transfer_planning.csv) and [remaining](../results/orchid_remaining_planning.csv) selection stages took 64.84 s combined after observation. This excludes earlier manuscript processing, all model acquisition and the rest of a serving system. Some work ran concurrently. These observations cannot establish cheaper repeated inference.

**Decision.** Keep the common attention baseline. Confidence can increase by shifting probability to the wrong sentence. Its scalar field discards which sentence gained. Measure response to a specific piece of evidence, and compare the same proposed positions and direct readings before crediting an equation.
