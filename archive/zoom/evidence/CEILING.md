# Can we prove that it is time to stop reading?

**In an exact synthetic test the new calculation certified 879 of 1,092 situations where stopping was optimal.** It never declared a stop when continuing was better. A simpler lower bound on prices certified 747. At 4,194,304 addresses we computed a sufficient stopping threshold in 4.01 seconds and checked it independently in 1.17 seconds. Neither result measures the quality of an answer from a book.

[Plan](../CEILING.md) · [Test settings](../CEILING-TEST.md) · [Proofs](../CEILING-PROOF.md) · [Exact results](../results/ceiling_exact.csv) · [Grid experiment](../results/ceiling_grid.csv.gz) · [Scale](../results/ceiling_scale.csv) · [Reproduce](../REPRODUCE.md#hc-certify-when-more-reading-cannot-help-under-the-model)

## An answer has to win after we find it

The [adversarial transfer](CROSSING.md) paid for the correct passage 2,150 times but returned its answer only 1,687 times. A reward for simply buying that passage cannot distinguish those outcomes. The new calculation prices the best answer available at the **end**. It keeps a cheap proposal from each unread address available. An observation can raise or lower the credibility of an existing answer.

Imagine two locations with probabilities 2/3 and 1/3. Under an auxiliary distribution used for computation, a check of the first gives a strength of 1/3 or 1. Checking the second gives 0 or 2/3. The four combinations have equal probability under this distribution. Each starting strength is its average. With no check the best is 2/3. Checking only one leaves that average unchanged, whichever one we choose. Checking both gives 3/4. At a price of 1/32 per check, even buying both unconditionally is worth $3/4-2/32=11/16$, above 2/3. A stopping test based solely on the next answer could miss it.

The [exact model](../CEILING-PROOF.md#1-which-two-numbers-survive-a-purchase) assigns some probability to finding no source in the list. For each unanswered location the prior and the distributions of positive and negative responses are known. With one hidden source and conditional independence, the continuing decision needs the list of unseen locations and two numbers. These are the strength of the best observed answer and the total mass that normalizes the current probabilities. The derivative of the transformed value in the mass direction gives the cost of the optimal remaining observations under the auxiliary distribution. The derivative along the other axis gives the chance the current incumbent survives. A large number of possible lists remains.

## A sufficient check and its price

We grant the reader an advantage. Even if more evidence discredits the leading answer, it can still claim its old value as a fallback. We also replace the varying future inspection bill by a lower bound. That cost accounts for which addresses can reduce later fees. Even the most favorable future program has no positive value when its optimally capped alternatives cannot beat the fallback. The [derivation](../CEILING-PROOF.md#3-a-tighter-upper-bound-that-handles-competition) identifies the tightest choice within this family of independent prices. It gives each address a threshold and verifies the sums on tight groups.

We computed the exact optimal search twice. One implementation normalized the true posterior at every possible history. One used the two numbers above. The value and full set of optimal first decisions agreed on every one of 3,072 problems with two to five addresses, two or three possible replies, six prices and equal or unequal fees. For 1,073 problems stopping was the unique optimum, and for another 19 it was tied. All comparisons used rational arithmetic.

| Upper calculation | Correctly certified stops | Average gap to optimum |
|---|---:|---:|
| Make inspection free, keeping the favorable fallback | 0 | 0.14745 |
| Charge a separate irreducible price for each item | 747 | 0.05976 |
| Optimize the joint cost but add the possible gains | 879 | 0.06165 |
| **Joint cost and competition between replies** | **879** | **0.04792** |

The optimum itself averaged 0.54459 in reward units. The last upper value equaled it 1,308 times and improved on the simple independent price bound 1,662 times. The final two tests have the same zero condition. Accounting for competition helps estimate how much remains when the upper bound is positive. None of these fractions estimates how often a model would make a correct decision on real questions.

## What higher resolution bought

Use a coordinate that measures the remaining sum of individually promising outcomes. [The ratio](../CEILING-PROOF.md#4-recover-a-field-from-one-dimensional-excess-calculations) of expected gain after competition to total gain has a monotonicity property. It gives two integrals that bracket the new upper estimate at any requested resolution. Direct integration on the finite breakpoints gives the comparison value.

| Equal intervals | Mean interval width | Mean absolute midpoint error |
|---:|---:|---:|
| 1 | 0.030008 | 0.005987 |
| 4 | 0.007502 | 0.001365 |
| 16 | 0.001876 | 0.000346 |
| 64 | 0.000469 | 0.000080 |
| 256 | 0.000117 | 0.000022 |

All 21,504 intervals covered the exact integral. At 256 intervals the gap between the integral and the true sequential optimum was larger than the entire numerical interval in 1,739 cases. There is a simple reason. Suppose the only remaining candidate has probability 1/3 and an inspection reports either zero or 2/3 under the auxiliary measure. Its initial value is 1/3. There is no rival. Paying 1/12 to learn more about the only possible answer cannot improve it. The upper calculation grants the old 1/3 even in the unfavorable outcome. It gives 5/12. Integrating more finely will never remove that extra 1/12.

## What reached four million candidates?

At a fixed incumbent, and with equal fees, a [sorted tree](../CEILING-PROOF.md#5-all-cardinalities-and-every-current-density-in-one-scan) computes the best excess at **every possible number of purchases**. Each new item adds one entry and shifts a suffix. The output is a permutation and successive differences. It gives the entire dependence of the sufficient test on current mass. Exhaustive enumeration, a quadratic implementation and direct greedy construction agreed on all 66,429 small inputs over a three-value alphabet. Tests include negative linear coefficients, tie handling and corrupted outputs.

| Addresses | Simulated replies | Tree, ms | Independent check, ms | Quadratic, ms |
|---:|---:|---:|---:|---:|
| 64 | 1,024 | 0.010 | 0.007 | 0.003 |
| 512 | 8,192 | 0.087 | 0.040 | 0.093 |
| 4,096 | 65,536 | 0.825 | 0.354 | 5.327 |
| 32,768 | 524,288 | 9.611 | 3.424 | 342.648 |
| 262,144 | 4,194,304 | 121.57 | 38.79 | — |
| 1,048,576 | 16,777,216 | 711.45 | 239.26 | — |
| 4,194,304 | 67,108,864 | 4,005.10 | 1,165.85 | — |

The 32,768-item tree was 35.65× as fast as the quadratic recurrence before checking. At 64 the recurrence won. The four-million-item input took a further 127.95 ms to generate, streaming 16 responses per address. The largest tree and its inputs and outputs used 256 MiB of array payload. The separate checker needed about 240 MiB including the same inputs and outputs. Neither figure estimates total process memory. The tree height was 26. The resulting critical mass was 2.921875. At the specified mass of one, the upper excess remained positive at 0.02093. We could **not** certify stopping on this large example.

The first six sizes have three repetitions, with medians shown. The largest two were single measurements. The device was also running the separate story evaluation. These are low-priority, single-CPU-thread observations. The [implementation](../native/ceiling.cpp) uses guarded integer inputs and wider arithmetic for ratio comparisons. Its independent check reverses the insertions with a list and a tree of counts and weights. No millions of passages were actually read. The large case computes one threshold slice of an upper value, and says nothing on its own about how much information can be decoded from a differential equation.
