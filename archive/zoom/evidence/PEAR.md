# Can an adaptive reader spend less at each purchased address?

[Fixed plan](../PEAR.md) · [Cost model](../THEORY.md#882-the-probability-of-keeping-a-legal-answer) · [Charges](../results/pear_summary.csv) · [Paired uncertainty](../results/pear_paired.csv) · [Mixture bounds](../results/pear_mixtures.csv)

**Spend fell to 65.37% of the original queue, but answer F1 was 83.90 against a required 85.15.** The smaller reader met the requirements on paragraph selection and the two difficult groups. It missed the overall answer target. No qualifying halving of neural work was demonstrated.

## Decision and accounting

The original queue determines which passage to inspect, when to look again and which answer to return. The new decision chooses the number of layers spent on the words of the next passage. It estimates the joint probability of retaining both endpoints of an admissible answer and its supporting context, then subtracts a price proportional to work. A separate [calculation](../THEORY.md#883-price-monotonicity-on-one-passage) proves monotonicity on one fixed candidate. An altered reply can change future purchases.

The first development queue contains 2,048 questions. We tried 795 policies, including 780 with a choice of layouts and the same number of settings in each of three families. The [four selected choices](../results/pear_choice.csv) were sealed before the next 2,048 questions. On each replay a decision could inspect only the initial forecasts, its own orders and the answers to them. We counted actual unpadded position visits across layers. Neither operating the queue nor running the forecast is free in practice. These ratios leave both out. A real time comparison must include them.

## Second queue

| Policy | Relative work | Answer F1 | Right paragraph | Low retrieval F1 | Low locator F1 |
|---|---:|---:|---:|---:|---:|
| Eight original reads | 8.387 | 86.15 | 92.24 | 59.29 | 51.72 |
| Minimum quality | — | 85.15 | 91.24 | 58.29 | 50.72 |
| Single fixed purchase | 0.990 | 85.50 | 91.75 | 50.19 | 21.83 |
| Earlier selective control | 1.004 | 85.63 | 92.63 | 67.76 | 62.69 |
| Original queue | 1.000 | 85.51 | 92.58 | 67.38 | 66.39 |
| Adapted full, selected fixed choice | 0.995 | 85.08 | 92.97 | 65.47 | 70.24 |
| Fixed half with heat | 0.544 | 83.65 | 92.97 | 64.59 | 64.00 |
| **Legal endpoints and influence** | **0.654** | **83.90** | **92.14** | **63.12** | **65.98** |
| Legal endpoints and attention | 0.769 | 83.97 | 91.80 | 62.60 | 60.38 |
| Independent endpoints and influence | 0.620 | 83.25 | 92.09 | 63.20 | 62.51 |

The primary policy bought 541 original full passages, 1,499 half heat readings, two quarter heat readings and six half readings at uniform depth. Its total pairwise attention work fell to 48.86% of the original queue. The target concerned work across layers, for which it fell short. No number here represents wall-clock speed.

Relative to all eight reads the primary answer score lost **2.24 points** with a 95% paired article interval from −3.37 to −1.09. Relative to the original queue the deficit was 1.61 points [0.70, 2.53]. Its difference against the selected attention route was −0.07 [−0.80, 0.62]. Correct paragraph rate was close to the reference, so improving location alone is unlikely to remove the answer deficit. [A diagnostic on all eight candidates](ASH.md) also finds that lost endpoints explain only some differences.

## The cheaper fixed competitor

On the second queue the least expensive hypothetical mixture of the eleven fixed substitutions uses **90.63%** of the original queue's work. It assigns 79.43% to the original and the rest to a half-length uniform-depth reader. Allowing all extra controls reduces that figure to **88.62%**. These [mixtures](../results/pear_shares.csv) use observed grades to set their weights. Linear-programming primal and dual values agree within $2\times10^{-14}$ in the recorded calculations. This bounds what a question-independent mixture can attain in expectation on the observed sample. It cannot certify transfer.

On the first queue, the best fixed mixture instead failed its low-locator target by 2.70 points. This group contained only 26 questions in the first queue and 27 in the second. Its denominator is too small to resolve one-point differences reliably. It stayed in every quality screen. The primary dynamic rule passed all four there at 65.42% of the original work. Its failure at nearly identical cost on the second queue indicates the need to predict human answer loss directly, including the effect of replacing context on words that survive.
