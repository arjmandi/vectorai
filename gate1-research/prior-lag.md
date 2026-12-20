# Does the field pay for carrying an old prior?

The [causal forecast](sign-refresh.md) spent 18.90 more ideal bits per version than a single conditional update. Two mechanisms could explain the gap.

* **Old information lingers.** The equation relaxes toward a conditional forecast. One update immediately adopts the whole forecast. If the explicit old-prior term explains the complete deficit, removing that term should eliminate it. Retaining it in a one-update reference should reproduce the deficit.
* **Changing the message itself adds cost.** Repeating an uncertain guess can sharpen the wrong alternative. If there is no contribution from recomputing messages, live and frozen messages should have the same prices once the carry coefficient is matched. An effect on sites with no other occurrence of their region cannot come exclusively from immediate recurrence counts.

This is an exploratory test on exactly the [same development measurements](sign-forecast.json). No new question or reserved cohort enters. A shift in ideal length alone is insufficient for a claim about a finite record, an accurate endpoint or a recovered relationship.

## Separate two changes

Let $F(z,L)$ be the [centered log count plus attention](sign_refresh.py). A unit interval has fixed accumulated evidence $L$. For $z'=F(z,L)-z$ the exact homogeneous coefficient is $e^{-1}$. The integrating factor gives
$$
z(1)=e^{-1}z(0)+\int_0^1 e^{s-1}F(z(s),L)\,ds.
$$
In the deployed two-step RK4 program, the coefficient on the input with all stage forcings held fixed is instead
$$
r=\left(1-h+h^2/2-h^3/6+h^4/24\right)^2,\quad h=1/2.
$$
This follows by applying one step to the homogeneous equation and composing it twice. The affine recurrence for fixed stage values is linear in those values and the starting point. For a constant force it fixes the equilibrium, so the sum of all force coefficients is $1-r$. Define $M=(z_{\rm out}-r z_{\rm in})/(1-r)$. The exact solution uses a positive exponential weighting. For the numerical program this definition extracts the normalized forcing of the actual stages. The intermediate stages still depend on the input. The intervention removes only the explicit homogeneous term.

| Log prior passed on | Entry message only | Messages recomputed on the trajectory |
|---|---|---|
| Replace outright | $A=F(z,L)$, one update | $C=M$, extracted force |
| Carry a fraction | $B=r z+(1-r)F(z,L)$ | $D=z_{\rm out}$, original field |

Each program recursively forecasts from its own previous output. All programs see identical region bytes and identical earlier observations. A changed output therefore affects following blocks. Measure the average effect of inserting the carry over both orders as $[(B-A)+(D-C)]/2$, using the corresponding **bit costs** in place of each letter. The complementary effect of recomputation is $[(C-A)+(D-B)]/2$. These add to $D-A$ for every document, subset of observations and paired draw. Report $D-B-C+A$ as the interaction. This identity does not require the loss to be linear in probabilities.

The frozen, tied, reset and phase references have homogeneous factor $e^{-1}$. For the phase rule the factors telescope from $n/(n+e-1)$ through $(n+(n-1)(e-1))/(n+n(e-1))$. Reset uses the public initial prior for the old term. Single and full stack replace outright. The matched one-update method uses the numerical $r$ above. The [tests](test_prior_lag.py) check all constant-force identities, replay the previous block costs, change the last measurements to check causality and verify the cost partitions.

## First measurement and added control

On [the first original excerpt](prior-lag-pilot.json), $A,B,C,D$ cost 1,002.39, 1,026.19, 1,007.37 and 1,018.50 ideal bits. Removing the explicit carry was insufficient. Repeated regions cost $C$ 7.37 more bits than $A$ while other regions saved 2.40. Resetting the tied direct prior before extracting its forcing cost only 993.41. After seeing this result we added the corresponding reset versions for the field, single update and other direct references **before** the full comparison. Each restart clears the log prior while retaining the entire paid likelihood history. The effect of removal of the explicit term and the effect of this restart therefore have different meanings.

## Twenty versions

[Methods](prior_lag.py) · [Block costs](prior-lag.json) · [Summary](prior-lag-summary.csv) · [Analysis](prior_report.py) · [Paired contrasts](prior-lag-comparisons.csv)

**Neither intervention in isolation fixed the field. Together they saved 61.30 ideal bits per version.** Every forecast was causal. All 160 previously priced combinations were recomputed and matched every prior block cost. No new parameters were trained. The 400 price evaluations took 124.68 seconds in total, peak process RSS 714,997,760 B, on the shared M1 Pro CPU. The first 256 signs make up the initial block.

| Program | First block | Later blocks | Total bits per version |
|---|---:|---:|---:|
| A, one direct update | 205.91 | 909.80 | 1,115.71 |
| B, matched carry | 215.50 | 910.97 | 1,126.46 |
| C, extract forcing | 203.75 | 931.08 | 1,134.83 |
| D, original field | 211.89 | 922.72 | 1,134.61 |
| D with restart | 211.89 | 922.59 | 1,134.48 |
| A with restart | 205.91 | 888.00 | 1,093.91 |
| C with restart | 203.75 | 869.55 | **1,073.31** |
| Tied direct, restart and extract | 203.87 | 870.76 | 1,074.63 |
| Phase direct, restart and extract | 203.88 | 870.90 | 1,074.78 |

For the original recursive programs the carry accounted for 5.26 of 18.90 additional bits and recomputation 13.64. The interaction was −10.97 [−15.31, −6.64]. This interaction compares the choice of *forcing* and the explicit carry, without the later restart intervention. Removing the explicit term alone cost 0.22 bits [−6.74, 7.17]. The first block improved by 8.14 but following blocks worsened by 8.36. Recomputing saved an average 1.69 bits on unique regions and cost 15.32 on repeated regions. This association does not isolate the recurrence path from attention. A region can occur twice with different intended words.

The combined restart and extraction beat the best of 16 direct programs on every one of the 20 versions, by **1.32 ideal bits** [0.41, 2.50] per record, simultaneously [0.27, 3.17]. Eight tied direct updates with the same two interventions were the strongest direct method on every version. Results use 10,000 paired draws of five sources, all four versions together, seed 645531 and 90 exploratory contrasts. The rival is reselected on every draw. Near-duplicate versions, few sources and the development origin make the intervals descriptive.

Only 16/20 paths fit the ideal estimate with a 32-byte header at 448 B for both of these methods. For the third source with left words exchanged, the field still exceeded the available bits by 125.77. A one-bit advantage can disappear when the stream is rounded and a record must occupy whole bytes. No semantic result follows. The next steps are to strengthen the direct message architecture and check the physical prices.
