# How large can a field of possible phrases get?

[Scaling protocol](../BIND-TRIAL.md) · [All measured sizes](../results/bind_sizes.csv) · [Real book results](BIND.md) · [Proof and precedents](../THEORY.md#799-a-bound-on-the-depth-of-the-exact-price-decomposition)

**One million weighted phrases on a line of two trillion units** took 0.437 to 0.631 seconds to solve at all reading prices. Verification with a separate allocation algorithm took another 0.175 to 0.837 seconds. The coordinate range here is synthetic. We created one million intervals, end positions and integer weights. We did not encode, model or generate two trillion words. The measurements cover a field computed from predictions already in memory.

## What determines the amount of work?

Identical membership in every possible phrase makes positions between consecutive endpoints interchangeable for the price calculation. Keep one cell with a length instead of one variable for every source word. Sort the endpoints once. At a fixed price the best final run of text can be found by comparing possible starts. As each positive-weight phrase closes, every start early enough to cover it earns the same additional reward. A start already dominated by an earlier one can never recover. A disjoint-set data structure skips these discarded starts. [Algorithm](../native/bind.cpp) · [Proof](../THEORY.md#800-one-price-in-almost-linear-work-even-for-long-overlapping-phrases).

Each solve either gives one price or splits the remaining cells at their average reward per unit of cost. In a node with integer total cost $C$ and reward $W$, let $H$ be the best profit at price $W/C$. The potential $P=CH$ is an integer. It is at least one whenever a further split is needed. A child can reduce it slowly. [Every grandchild has potential at most one quarter of its grandparent's](../THEORY.md#799-a-bound-on-the-depth-of-the-exact-price-decomposition). This bounds depth even for very unequal splits.

For $m$ positive intervals the price computation uses linear storage, one initial sort and $O(m\,\alpha(2m+1)\min(m,1+\log(CW)))$ additional unit-cost arithmetic, where $\alpha$ is the inverse Ackermann function. The implementation uses bounded integer inputs and exact wider products. The separate hard-budget calculation has an additional dependence on the numerical budget. The price result gives no constant-time guarantee for arbitrary constrained selection.

## Timing a hard overlap case and an easy one

Every trial started with one interval per start in the first half of a line. Short intervals cover up to 16 sites. In the crossing pattern, every interval extends into the other half. The opening charge is seven. The same positive weights are used for both. In the enlarged trials we multiply all coordinates and the charge by one million. The ordering is required to remain identical and the entry prices scale inversely. Every homogeneity check passed.

| Input | Intervals | End coordinate | Exact price groups | Solver | Independent check |
|---|---:|---:|---:|---:|---:|
| Short | 6,144 | 12,288 | 51 | 2.19 ms | 0.79 ms |
| Crossing | 6,144 | 12,288 | 1 | 1.07 ms | 1.70 ms |
| Short | 98,304 | 196,608 | 563 | 48.53 ms | 14.75 ms |
| Crossing | 98,304 | 196,608 | 2 | 30.88 ms | 41.32 ms |
| Short | 1,000,000 | 2,000,000 | 5,699 | 636 ms | 172 ms |
| Short, enlarged | 1,000,000 | 2,000,000,000,000 | 5,699 | 631 ms | 175 ms |
| Crossing | 1,000,000 | 2,000,000 | 1 | 460 ms | 791 ms |
| Crossing, enlarged | 1,000,000 | 2,000,000,000,000 | 1 | 437 ms | 837 ms |

At 6,144 crossings an earlier compiled moving-window implementation took 96.82 ms and a direct quadratic calculation about 87.96 ms. Here the exact method was **90.31×** and **82.05×** faster, respectively. A single price sufficed for this case. Short intervals favor the specialized moving window, which took only 1.74 ms at 6,144 and about half the new solver's time at 98,304. That implementation used floating point and separated an exact tie in the 98,304 case. We do not extrapolate ratios to the skipped quadratic runs. The two largest sizes are capacity checks with one measurement per condition. For smaller sizes see the median, range and repeat count in the [full table](../results/bind_sizes.csv).

## Independent verification

Treat each phrase as work that must be assigned entirely inside its interval. A cell of length $c_i$ with claimed entry price $u_i$ must receive exactly $c_i u_i$ units, and every donation from a phrase must go to a lowest-price cell of that phrase. This verifies the equilibrium of the scalar field. The [checker](../native/bind_audit.cpp) sweeps in address order, assigning work from the earliest deadline first. Two monotone stacks identify lower rates on either side. The [argument](../THEORY.md#801-checking-all-prices-without-the-pricing-algorithm) connects this schedule to the gradient condition. The energy formulation has precedents in optimization and scheduling. We make no priority claim. All 18 cases passed their exact checks, including depth, tie and independent allocation tests where applicable.

The useful scaling property is that *empty space* is cheap. More meaningful phrase hypotheses still require prediction, storage, sorting and verification. More endpoint positions on an already solved field add no new evidence. [Reproduction](../REPRODUCE.md#iy-price-a-jump-between-excerpts).
