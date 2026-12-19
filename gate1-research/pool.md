# Four bytes recover “along”, and a direct rule ties

**Same development story, original and edit.** Reassigning just four bytes of the 1,280-byte record produced **zero** embedding error and literal recovery of all 16 windows at each width. The earlier uniform pair allocation had recovered no windows. The new field, a direct greedy cover and damped belief propagation all attained this result. A single parallel update missed “along” and predicted “across”. The common encoding helps. The comparison rejects the need for integration on this example.

[Plan](pool-plan.md) · [Earlier selection failure](selective.md) · [Every allocation](pool-pilot.json) · [Isolated scores and wording](pool-trial.json) · [Numerical audit and ambiguity](pool-audit.json)

## Observation

The [previous row reader](surface.md) preferred “across” with 99.78% model probability. That site was 211th in uncertainty order. The correct direction was second, as it was for all three errors in each version. Could the writer expose a sparse pattern of mistakes without identifying those locations one at a time?

After reserving $B$ bits, recompute the shorter individual sketch. Both ends know the two highest-scoring candidate directions $a_i,b_i$ from this prefix. The writer takes the same 65/35 mixture $x_i$ of state-derived directions as before. It measures

$$
z_i=\frac{x_i^\top (a_i-b_i)}{\frac12\|a_i-b_i\|^2}.
$$

With unit directions, $z_i$ is +1 at $a_i$ and −1 at $b_i$. Four public balanced partitions assign each site to four groups, with $B/4$ groups per partition. The [wire](pool_wire.py) pays one bit for each group $G$ indicating $\min_{i\in G}z_i<0$. These bits communicate the OR of unusual signs. **This is a sparse binary correction code.** There are no original text, word IDs, locations, embeddings or answer arrays attached, but this lexical measurement can still transfer essentially all identities. The public partition depends on lengths and a fixed seed. A separate direct competitor uses $B$ individual signs at the most uncertain positions. A smooth sum of $\frac12(1-\tanh(4z_i))$ followed by a threshold at 0.5 produced exactly the same group bits on all 22 pilot cases.

The 32-bit case costs 32 header bytes, 634 bytes for ordered regions, 4,880 individual bits and 32 pooled bits. At 64 and 160 bits, the individual count falls to 4,848 and 4,752. No spare bytes. These small reallocations change the prefix and thus also the pool targets. Four corrections were needed at 32 bits and ten at 64 bits. All 691 true choices per version were in the first two alternatives across the pilot budgets. That favorable property deserves a separate transfer test.

## Evolution and a direct solution

For each incidence $i\in G$ evolve a log odds message $m_{Gi}$ from zero. Let $b_j$ be the runner-up minus the leading local log score clipped below at −12. The probability assigned to a negative sign at $j$, excluding evidence from $G$, is

$$
q_{j\setminus G}=\sigma\left(b_j+\sum_{F\ni j,F\ne G}m_{Fj}\right),\qquad
A_{Gi}=\prod_{j\in G\setminus i}(1-q_{j\setminus G}).
$$

Set $\epsilon=10^{-5}$ and $p_{Gi}=1-\epsilon-(1-2\epsilon)A_{Gi}$. For a positive group replace the message with $T_{Gi}=\log((1-\epsilon)/p_{Gi})$. For a negative group use $T_{Gi}=\log(\epsilon/(1-p_{Gi}))$. The [ODE](pool_field.py) is $\dot m=T(m)-m$ to depth eight. Bounded finite products, bounded sigmoid derivatives and a positive likelihood floor make the right-hand side globally Lipschitz on this finite graph. Its interactions are asymmetric. In the 32-bit original the derivative audit found a forward entry of −0.414 and reverse zero. RK4 with 16 steps changed zero winners against 128 steps in all six deployment cases. The largest relative log odds difference was below 0.000008.

The direct competitors include one update, 16 full updates, 32 half updates and a greedy cover. The cover first eliminates every position in a negative group, then includes sites uniquely required by a positive group. It covers remaining positives by descending number of uncovered groups, using the local prior for ties. This adapts established [group testing rules](https://arxiv.org/abs/1306.6438). [Belief propagation schedules](https://arxiv.org/abs/2110.10110) are an important comparison because a parallel update can behave differently from a damped one. These are local implementations on text-derived measurements. No published language benchmark is reproduced by that comparison.

**Exact binary criterion.** Let $V$ be the surviving sites after all negative groups. An observation is feasible exactly when $V$ intersects every positive group. Any mask consistent with the results is a subset of $V$ and must include a site whenever it is the only survivor in a positive group. Conversely, if $i$ has no such witness, both $V$ and $V\setminus\{i\}$ remain feasible. Thus the binary answer is unique exactly when every member has a witness, assuming feasibility. A static scan suffices in that case. The statement concerns the sign observations and does not guarantee that the two directions cover all words.

* At 32 bits, the original had 20 possible sites and the edit 23. Neither had any individually forced site. Enumerating all compatible masks of size at most four gave **22 and 14** respectively, all of size four. Selecting by best local prior among these masks recovered the true pattern. This bounded enumeration inspects a known error count and is diagnostic only. At least 34 bits would be required to distinguish every length-691 mask with up to four errors for a fixed prefix.
* At 160 bits both versions had exactly ten possible sites and all ten were mandatory. A direct scan certifies the same solution.
* Increasing to 192 bits removed uniqueness on the original. These are new measurement groups. The prefixes are not nested. There is no monotonicity guarantee.

## All isolated deployments

The new [reader](pool_reader.py) saw one serialized packet and eight fresh questions in a temporary directory with only public assets and code. The comparison uses the [same cased model, shared costs and window definition](surface.md). State error pools the squared norms across both versions. All rows verified **16/16** answers and **6/6** changed pairs. The strengths and losses show up in the rest of the text. One seen source gives no population interval. The deployments were chosen after the [full diagnostic](pool-pilot.json), which retains every budget tested.

| Pooled budget and method | State error | Correct of 1,382 pieces | Literal windows of 16 at 48 / 112 / 224 words |
|---|---:|---:|---:|
| 32 bits, field / greedy cover / damped BP | 0% | 1,382 | 16 / 16 / 16 |
| 32 bits, parallel BP | 2.802% | 1,380 | 14 / 12 / 10 |
| 32 bits, one update | 1.651% | 1,380 | 16 / 12 / 10 |
| 64 bits, field / parallel or damped BP | 3.203% | 1,378 | 16 / 11 / 10 |
| 64 bits, greedy cover | 6.211% | 1,372 | 14 / 5 / 2 |
| 64 bits, one update | 2.913% | 1,377 | 15 / 10 / 10 |
| 160 bits, all five pooled methods | 0% | 1,382 | 16 / 16 / 16 |
| Individual contrasts, each of the three budgets | 1.651% | 1,380 | 16 / 12 / 10 |

At 64 bits the field changed “minutes” to “hours”, “along” to “across” and two periods to colons in the original. The individual competitor lost only “along” in each version. This is a genuine regression despite paying twice as many bits for pools.

The 32-bit field took 0.709 / 0.656 s to write and 3.679 / 3.491 s to read. The cover took 0.709 / 0.656 s and 3.484 / 3.459 s. The common encoder cost 0.070 / 0.061 s. The field's message updates alone took 7.1 / 6.3 ms and the greedy step took about 0.2 / 0.1 ms. The public model dominates total time. Peak writer and worker memory reached 1,195,442,176 and 1,504,018,432 B. These are exploratory shared-machine measurements, with no speedup claim. [Runner](pool_trial.py) · [Tests](test_pool.py) · [External split](drop-data.md).
