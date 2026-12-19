# Can another question make a better use of the next read?

**A new queue earned 84.61 F1 with 1,536 paid reads on 2,048 questions.** The best fixed mixture at that cost earned 81.68. The gain of 2.93 points [1.91, 3.49] survived rebuilding each queue and selecting the competitor again. The required answer score was 85.15. Giving the policy 128 additional reads cleared four average targets on this queue, reducing its counted advantage to 1.85×. Hard cases on the first queue still failed.

[Plan](../LYCHEE.md) · [Derivation](../THEORY.md#982-a-price-for-opening-a-request-and-an-exact-random-assignment-check) · [Rescheduling](GUAVA.md) · [Earlier cap](PAPAYA.md) · [Costs](../results/papaya_check_costs.csv)

## What changes during reading?

The reader estimates the value of opening a question, allowing for the possibility that it needs a group of passages. After each reply the next passage must compete with all unopened questions. A bid considers the chance of beating the current answer when the next address is correct and the risk of replacing a correct answer when that address is wrong. The primary reduces the multiplier fourfold after each follow-up.

In the second queue 772 questions used a compact reply, 1,030 received one read, 232 two and 14 three. Of 1,536 purchases, 260 went beyond the first. The earlier order without a cap used 855 repeat calls. A sequential implementation matched the compiled evaluator on 458,752 intermediate decisions in both development queues, including every selected address, winning location and numeric bid. Paid calls to the primary processed 3,126,888 token positions across layers and 597,436,872 attention pairs. The shared compact models and routing are extra. This is a count experiment and cannot establish the service-time goal.

## What did another 128 calls buy?

| Second queue | Reads | F1 | Source % | Low search F1 | Low locator F1 | F1 gain vs best mixture, 95% |
|---|---:|---:|---:|---:|---:|---:|
| Eight-read reference | 16,384 | 86.15 | 92.24 | 59.29 | 51.72 | — |
| One-point requirement | — | 85.15 | 91.24 | 58.29 | 50.72 | — |
| Primary | 1,536 | 84.61 | 92.29 | 61.25 | 51.47 | +2.93 [1.91, 3.49] |
| Same rule | 1,664 | 85.30 | 92.48 | 61.25 | 51.47 | +2.66 [1.49, 3.09] |
| Same rule | 1,760 | 85.50 | 92.63 | 62.85 | 55.17 | +2.15 [1.14, 2.71] |
| Tuning choice at 1,536 | 1,536 | 84.52 | 91.02 | 64.15 | 49.92 | +2.84 [1.72, 3.32] |
| One-step choice at 2,048 | 2,048 | 86.16 | 92.82 | 63.82 | 52.81 | +0.66 [−0.53, 1.24] |

The cheapest qualifying fixed mixtures among 54,516 entries cost 1.5016 reads at one-point tolerance and 1.7445 without loss. At 1,536 purchases the primary would have met the **count** condition if it had retained another 0.54 points of answer quality. At 1,664 the ratio was 1.848. One reported variant reached the four strict averages, with a ratio of only 1.744 and an uncertain gain. No reported choice cleared the combined targets at either tolerance.

## Is adaptive assignment doing useful work?

Uniformly shuffling the 1,536 calls' final depth assignments would give **79.03 F1** in expectation. The gain was +5.57 [4.80, 6.36]. This integrates over every permutation of the exact depths within each draw. Shuffling opening bids and allowing each recipient to make its own follow-up offers gave 81.48, a gain of +3.12 [2.24, 4.29]. The best fixed mixture was stronger than either. Compared to the earlier cap of two the new gain was only +0.23 [−0.35, 1.31]. Replacing the equilibrium forecast with one step gave +0.14 [−0.29, 0.44] relative to the primary, so the comparisons do not attribute an advantage to solving the equation.

The primary on the first queue earned 84.99 versus 82.39 for the matched fixed mixture, a gain of +2.61 [1.74, 3.26]. It scored 57.09 on the 26 low-locator cases against a required 66.20. None of the 53 reported settings cleared all four one-point limits there. On the second queue the 27 low-locator cases had a difference of −0.25 [−21.18, 20.13] versus eight reads. A stronger forecast of the actual words and the reliability of a reply is still needed. The planning estimates used 12,600 configurations at seven budgets only on the first queue. All comparisons are exploratory with 10,000 paired article draws.

[First scores](../results/lychee_tune_scores.csv) · [Second scores](../results/lychee_check_scores.csv) · [Paid counts](../results/lychee_check_allocation.csv) · [First intervals](../results/lychee_tune_paired.csv) · [Second intervals](../results/lychee_check_paired.csv) · [Policies](../src/lychee.py) · [Tests](../tests/test_lychee.py)
