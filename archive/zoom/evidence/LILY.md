# Can we predict when to keep the earlier answer?

[Definition](../LILY.md) · [Numerical test](../LILY-NUMERICAL.md) · [Learning protocol](../LILY-FIT.md) · [Length field and error proof](../THEORY.md#922-a-common-length-field-for-competing-answers)

**Finding.** Six coordinates per distinct word occurrence sufficed to choose an answer with the maximum token F1 in every measured prefix **when given the true occurrence information**. With the information available to a real reader the error grew by three orders of magnitude. Selecting a whole earlier reply helped versus always showing the latest reply. The simpler learned alternative outperformed our primary design on both panels.

## Is this loss caused by numerical resolution?

A reply with two copies of a word receives credit for at most two copies in the hidden answer. Give each occurrence its own index. For a reply of length $a$ and hidden answer of length $b$ each matched occurrence contributes $2/(a+b)$. The expected value of a reply is the sum, over its occurrences, of the expectation of that term multiplied by presence in the reference. For each occurrence we can store a few moments of a single response and query them at any allowed length. This formulation retains the association between presence and length. It is related to the [general F-measure maximizer](https://proceedings.neurips.cc/paper/2011/hash/71ad16ad2c4d81f348082ff6c4b20768-Abstract.html) and [separation of the Cauchy kernel](https://arxiv.org/abs/1909.06911).

| Largest query length | First tested greedy rank below one part per million | Uniform relative bound |
|---:|---:|---:|
| 128 | 18 | 5.682 × 10⁻⁷ |
| 1,024 | 25 | 5.268 × 10⁻⁷ |
| 1,000,000,000,000 | 92 | 8.740 × 10⁻⁷ |

The [integer calculation](../results/lily_bounds.csv) allows any positive reference length. At the largest range with 92 coordinates, ordinary linear pivot spacing gave 0.99991, logarithmic spacing 0.00003796 and the tested piecewise interpolation 0.02557. Finding the greedy pivots used [165,419 product evaluations in 4.73 seconds](../results/lily_cost.csv). This is a guarantee for a field over a trillion possible answer lengths. No trillion-word book was stored or read.

On [4,096 synthetic distributions](../results/lily_simulations.csv) with correlated presence and length, ranks 1, 2, 4 and 6 changed 1,496, 202, 14 and 0 choices from exact expectation. At six, only 286 winners had a conservative double-precision margin certificate. At 16 all 4,096 did. Replacing the joint estimate with a mean length changed 640 choices. Numerical accuracy under known probabilities does not imply these probabilities can be learned.

## Predict the moments using available words

Use the [previously paid answers](JURY.md) and their visible evidence up to each step. Hold out each of 19 works in turn. No other question in that work, later answer or alternative order's observations enter the corresponding fit. Inputs to the direct estimator include the summaries of the same word features. Compare six learned coordinates, a direct estimate of the whole grade and a separate membership and length forecast. The primary method blends the first two equally. The stronger simple control blends the final two equally.

All 1,366 searched cases have three stages at 256, 512 and 1,536 words. The 464 cases with supplied evidence have four stages and **24** orders per question. Average over orders first. Report these as distinct panels. They can share questions. The book-order column uses one of those orders, so it is a sensitivity check only.

| Choice at the final step | Search F1 | Four supplied, mean F1 | Four supplied, book order F1 |
|---|---:|---:|---:|
| Always latest | 30.66 | 30.16 | 30.16 |
| Consensus | 32.30 | 27.46 | 26.36 |
| Six moments | 33.50 | 30.76 | 30.55 |
| New direct | 33.90 | 30.76 | 30.57 |
| **Primary mixture** | **33.79** | **30.95** | **30.75** |
| Direct plus separate estimates | 33.91 | 31.20 | 30.65 |
| Best possible with reference | 39.67 | 37.18 | 35.51 |

Against always latest the primary gained **3.13** [2.10, 3.93] points with search and **0.79** [0.21, 1.30] with supplied sources. With competitor reselection among the 15 earlier alternatives the respective differences were +0.067 [−0.781, 0.668] and −0.157 [−0.524, 0.138]. Against the 20 expanded alternatives they were **−0.127** [−0.781, −0.048] and **−0.254** [−0.532, −0.121]. The four-comparison simultaneous limits are in the [full table](../results/lily_effects.csv). These are 20,000 paired book resamples of frozen out-of-work predictions. Reselecting the strongest rival inside each resample differs from testing a single named policy. Against the separate mixture alone, the search comparison includes zero. This panel has been studied repeatedly.

## What breaks and what survives

- With search, mean primary F1 rose 29.97 → 32.29 → 33.79. A decline at some point affected 17.64% of trajectories, versus 47.07% with the latest answer. An exact match was subsequently lost on 0.81%, versus 3.81%. A polarity cue disappeared on 3.00%, versus 8.05%. Losing a cue is a warning, with no entailment verdict attached.
- With all orders of supplied evidence, F1 rose 13.25 → 20.42 → 26.35 → 30.95. At least one fall occurred on 38.78% versus 54.01%. Cue losses fell from 12.19% to 9.94%. Requiring a predicted improvement of ten points to switch cut falls to 6.34% but final F1 fell to 28.77. In [book order alone](../results/lily_scores.csv) the primary lost to the older pairwise estimator, 30.75 versus 30.83.
- In the [diagnostic with true moments](../results/lily_audit.csv), six coordinates gave mean absolute score errors of 0.000184 and 0.000122 at the two final steps, with zero grade regret including any ties. With predictions those errors reached 0.1777 and 0.1367. The pure moment selector then missed a strictly better candidate on 31.19% and 37.54%. This identifies a statistical obstacle even when the numerical approximation suffices.
- Every policy pays all observations. The underlying recorded generation totals averaged 14.476 and 10.118 seconds per trajectory. The new fits used [276 seconds](../results/lily_found_models.csv) and [3,608 seconds](../results/lily_given_models.csv), with [separate scoring and choice checks](../results/lily_timings.csv). These are replay costs and training charges. No speed or service claim follows.

During preparation we fixed a one-dimensional array shape before the first completed build. While loading the committed fits we also corrected the CSV reader to consume its generator once. The second fix affected only validation, before selection or grading. The original prediction files and individual excluded-work hashes were reverified in full. All grades are for complete submitted answers. Ordering of words and who did what remain invisible to the token statistic.
