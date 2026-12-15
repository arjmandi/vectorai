# Can we price the risk of replacing a correct answer?

[Intervention](../DISPLACEMENT.md) · [Decision rule](../DISPLACEMENT-PRICE.md) · [Locked comparison](../DISPLACEMENT-LOCK.md) · [Derivation, §§365–367](../THEORY.md) · [The lower bound that prompted it](INVOICE.md)

**Yes on recorded answers. The main forecast did not protect rare cases reliably.** A reader can answer a question correctly, then change its mind after another passage. Measure the effect of this intervention by letting every other available passage be read with probability $t$. How does the final credit change when this particular passage joins the set? Integrate that marginal effect from $t=0$ to $1$. A negative value means harm. This can happen even when the new passage looked promising in isolation.

## Exactly how much resolution?

With eight possible purchases, conditioning on a single purchase leaves seven independent switches. The derivative of expected credit on the diagonal is a polynomial of degree at most seven. **Four** Gauss–Legendre nodes integrate it exactly in exact arithmetic. Sorting replies in each possible state of the opener lets one calculate the derivative by rank. No model is asked to render an image. The labels use actual frozen reader outputs on training examples only. During replay the model must forecast the effect before a reply is bought.

| Nodes | Largest difference from four | Largest error in sum of contributions |
|---:|---:|---:|
| 1 | 0.137500 | 0.937500 |
| 2 | 0.030093 | 0.240741 |
| 3 | 0.001250 | 0.010000 |
| 4 | reference | 1.23 × 10⁻¹⁵ or less |
| 8 | 4.45 × 10⁻¹⁶ or less | 8.89 × 10⁻¹⁶ or less |

[All resolutions and widths](../results/displacement_precision.csv). There were 15,360 complete paths on 3,072 training questions. Of the 122,880 nominal marginal effects, 24,360 exceeded 10⁻¹⁰ in magnitude and 20,054 were negative. A free proposal has to give way to a paid answer under this particular reader. That case alone contributes 19,164 negative effects. Among the four paid openings 890 of 2,216 nonzero effects were negative. This is a property of the decision procedure, not a population frequency of misleading passages.

[Sixteen fits](../results/displacement_fit.csv) took a summed 80.46 seconds and 1,798,272 bytes of model files. The [screen](../results/displacement_screen.csv) considered 65,100 choices followed by [34,272 rerankings](../results/displacement_final.csv). A separate [selection sample](../results/displacement_check.csv) of 3,072 contained 60 hard and 131 late cases. The signed rule first cleared four one-point floors at an average allowance of 224 tokens per question. [Frozen choices](../output/displacement.json) were used unchanged on the two familiar evaluation collections. Treat this as an exploratory follow-up.

## What changes when we spend the money?

| On 10,570 ordinary questions | Tokens | Paid calls | F1 | Source | Late F1 | Hard F1 |
|---|---:|---:|---:|---:|---:|---:|
| Read all eight | 1,492.61 | 8.00 | 83.44 | 88.23 | 58.47 | 42.26 |
| Signed prices for means only | 159.93 | 1.21 | 83.86 | 89.54 | 51.97 | 17.04 |
| Protect both groups at 128 | 127.87 | 1.31 | 82.16 | 88.69 | 61.55 | 29.35 |
| **Protect both groups at 224** | **223.96** | **1.55** | **83.53** | **88.60** | **61.17** | **41.11** |
| Same settings, drop harm | 223.96 | 1.56 | 83.33 | 88.34 | 60.99 | 43.47 |
| Same settings, derivative at zero | 223.95 | 1.55 | 83.55 | 88.58 | 61.26 | 39.31 |
| Earlier forecast, tuned separately | 223.97 | 1.55 | 83.39 | 88.47 | 56.74 | 39.09 |

[All results](../results/displacement_test.csv). Late means the marked passage came fourth through eighth in retrieval (440 questions). Hard means it came fourth through eighth under the cheap locator (153). The groups overlap. The **1.15-point loss** on hard questions misses the declared one-point floor. At 128 tokens optimizing just the means left hard F1 at 16.78. [The independent callback audit](../results/displacement_test_audit.csv) reproduced the protected policy's 16,407 calls in 83 blocks, including 278 paid second looks at the same passage. The 2,367,214 token charge is not a wall-clock measurement.

| Main F1 advantage at 224 | Points | Four-comparison interval |
|---|---:|---:|
| Against eight | +0.09 | −0.46 to +0.71 |
| Against the best fixed mix at its actual token bill | +0.73 | +0.17 to +1.10 |
| Against the same rule dropping the loss term | +0.21 | +0.04 to +0.39 |
| Against the independently selected earlier forecast | +0.14 | −0.21 to +0.53 |

[Paired comparisons](../results/displacement_test_pairs.csv) and [frontiers](../results/displacement_test_front.csv) use 5,000 resamples of articles. Re-solve the best mixture of the free opener and 128 fixed readers in each draw. With an equal number of calls instead of equal tokens the F1 difference was +0.49 points with an adjusted lower limit just under zero. The same-token margin in hard F1 was +10.60 points over a static mixture optimized for hard F1. The simpler rule dropping harm did better on hard F1 than the signed rule, and the difference in mean F1 against the derivative at zero was only −0.01 points. Integration has no demonstrated independent advantage here.

## What still fails

[Intervention audit](../results/displacement_test_cost.csv). At 224 tokens, 354 final answers improved on the initial **source-weighted** utility and 250 worsened. Of 5,971 proposed additional reads, 566 had positive and 543 negative integrated effects in retrospect. The remainder were effectively zero by this test. The mean absolute discrepancy between the sum of forecast effects and the true path change was **0.1204** for a utility on a 0–1 scale. This is substantially larger than the four-node numerical error. Credit for an intervention averaged over other possible purchases can also differ from the credit given the particular set the service eventually buys.

On the [3,000 adversarial questions](../results/displacement_adv.csv), F1 was 24.80 against 24.98, source hit 58.20 against 54.23, late F1 15.81 against 14.66 and hard F1 11.03 against 16.12. The last [difference](../results/displacement_adv_pairs.csv) was −5.09 points over 174 questions. More resolution in the integral cannot repair a missing candidate, a bad answer or a poorly predicted effect. The next useful evidence is an independent signal about which plausible answer is about to be displaced.
