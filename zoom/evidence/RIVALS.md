# A better decision with the same observations

[Hypothesis](../RIVALS.md) · [Fit and comparisons](../RIVALS-FIT.md) · [Decision equation](../THEORY.md#297-an-exact-ranking-calculation-under-a-fitted-law) · [Inputs](RADIUS.md) · [Selected rules](../output/rivals.json)

**The field recovered 161 exact matches. The rule using just the latest score recovered 160.** Both changes are against the original ranker with identical purchases. On human references the field helped 140 questions and hurt 192. Increasing agreement with an expensive reader is an ambiguous success.

We retained earlier purchases and charged them again in a masked replay. The observed outputs are candidate triples of source, beginning and end. The system can use a prior locator and any purchased replies. A complete reply rules out other endpoints at the same address. Among completely read passages only the winner on their observed scores can still win overall. This exact screen also keeps just one representative of an identical tuple at a fully observed address. The [audit](../experiments/rivals_eval.py) checked that every old decision could be reproduced, all block costs matched their limits, and the screen left every acquired winning triple available.

## An equation for visible and unseen rivals

The fitted model gives each address a distribution of final scores and three possible states for the final boundaries. The full boundaries may be present now, present only in an earlier answer, or missing. A complete observed answer is a point mass. At each score in a sweep, multiply the local mass by the probability that every other address would lose. Integrating gives each visible answer its probability of winning, subject to a conditional independence approximation. The competing direct model learns to decide based on visible results and the strongest rival. A matched predictor sees just local features. [Training](../experiments/rivals_fit.py) used 3,072 examples, random purchase sets and the earlier fixed proposals.

| [Same 10,570 questions](../results/rivals_test.csv) at 160 tokens | Delivered of 9,714 acquired | Missed after acquisition | F1 | Source hit |
|---|---:|---:|---:|---:|
| Original copy score | 9,349 | 365 | 84.16 | 89.89 |
| Original after consistency screen | 9,414 | 300 | 84.12 | 89.76 |
| New independent visible predictor | 9,390 | 324 | 84.00 | 89.60 |
| New predictor with competitors | 9,505 | 209 | 83.81 | 89.37 |
| Highest latest visible score | 9,509 | 205 | 83.74 | 89.33 |
| One score bin, selected on development | 9,504 | 210 | 83.71 | 89.27 |
| **Sixteen score bins** | **9,510** | **204** | **83.76** | **89.29** |
| Half field, half direct, supplemental | 9,521 | 193 | 83.83 | 89.38 |
| Direct with human credit target | 9,453 | 261 | 84.25 | 89.92 |

There were 1,691,099 paid input tokens and 14,978 actual lookups of earlier replies for every row. None of these methods accessed new replies. The number of correct selections at one, two, four, eight and sixteen score bins was 9,504, 9,500, 9,504, 9,507 and 9,510. The one-bin model retains the predicted endpoint probabilities and mean strength per address. The apparent benefit of more numerical resolution was tiny.

## Two preselected contrasts

1. **Fitted field versus the earlier screened copy score.** Sixteen bins gained 96 choices or 0.91 points, with an adjusted 97.5% article interval of +0.53 to +1.31 points. Human F1 fell 0.36 points with an ordinary 95% interval of −0.57 to −0.15. The direct predictor gained 1.09 agreement points [0.76, 1.40] from seeing competitors. The field's difference against that predictor was +0.05 [−0.11, +0.23].
2. **Variable versus fixed widths, each given access to improved ranking.** Among the new methods the development selector chose one bin for the variable-width arm. The fixed control chose the latest-score rule from all alternatives. They returned 9,504 and 9,538 correct choices. The [adjusted difference](../results/rivals_diff_test.csv) was −0.32 points [−0.85, +0.18]. Giving the full-only alternative the same first action as the variable arm resulted in 9,609 matches. The new selector lost 0.99 points [−1.52, −0.47] in that comparison.

For the 3,000 [adversarial requests](../results/rivals_adv.csv), the field at sixteen bins again improved agreement over the screened copy score by 0.97 points. The strengthened variable and fixed arms delivered 1,692 and 1,756 correct replies respectively, a [difference](../results/rivals_diff_adv.csv) of −2.13 points [−3.57, −0.99] using ordinary 95% intervals. The adjusted inference above was designed for the two ordinary contrasts. Test and adversarial inputs have been used in prior investigations. We do not present either as independent confirmation.

**Interpretation.** Exact screening and comparative scoring both helped agreement. Full-width reads answer a second question cheaply. They reveal which alternatives are impossible. The original acquisition objective never valued that effect. At a fixed allowance, the relevant utility of a purchase is the improvement in the best *decision* conditional on its outcome. An increase in the chance of possessing some good reply alone can buy many indistinguishable competitors. This is the motivation for the next experiment on selecting quotations. These are replay scores. There is no measured saving of inference time from this change.
