# Why “each” became “not”

**One measured sign at the affected position repaired a false negation.** The field had kept the original word already. One direct attention update had done so too. Reassigning eight bits over 14 records fixed both occurrences for a simpler recurrence reader. The records stayed at **768 bytes apiece**. This repairs a development case and tests a writing policy. It supplies no evidence yet of a transferable benefit for evolution.

[Original discrepancy](counter-modes.md) · [Log odds and every substitution](polarity-probe.json) · [Original counts](polarity-counts.csv) · [Nominal ambiguity](polarity-screen.csv)

## Was the word missing or was the decoder misled?

On the second development collection, both orders have the fragment “dominant cities on each coast of the” near position 159. The recurrence reader chose “not”. A missing direction would have made the target unavailable even with perfect inference on this region. A misleading prior instead predicts the correct direction will be present and will need help from neighboring evidence.

The paid region is 331. Three measured half-spaces admit **whatever**, **each** and **not** under the nominal projection model. The real-valued sign log likelihood differs by only −0.01035 between *each* and *not*. The correct direction remains possible. The following contrasts are natural log odds of *each* over *not* on the original version. A positive value favors the source.

| Terms in a single evaluation at the initial state | Log odds |
|---|---:|
| Signs and local prior | −2.00841 |
| Signs and leave-one-out counts | −0.84771 |
| Signs, local prior and content attention | −0.98449 |
| Signs, counts and content attention | +0.17622 |

At that state the attention term adds 1.02392 to the log odds. The counts replace the local prior term of −1.99807 with −0.83736. Neither contribution alone reverses the order. The joint single update gives probabilities 0.5423 and 0.4547 for *each* and *not*. The evolving field gives 0.5271 and 0.4690. Separate count-only and attention-only evolutions choose *not*. This is a distinction recovered by **combining two kinds of evidence**. The first joint evaluation suffices.

## A paid repair

[Implementation](polarity_wire.py) · [Writer receipts](polarity-fit.json) · [Fresh isolated reads](polarity-reads.csv) · [Changed pieces](polarity-changes.json) · [Tests](test_polarity.py)

Define a shared list of twelve literal markers including *not*, *no*, *never* and *without*. A token qualifies by case-folding and stripping the decoded standalone piece. This narrow proxy includes ambiguous uses and misses multi-piece negations. The acquisition rule sees the public labels of proposed directions, never the source label. After the usual ordered regions and sign measurements, check every direction that agrees with all observed signs. Across the two versions of seven collections, 858 of 7,288 positions had a marker in their region and only eight still admitted both classes. Together they contributed 20 opposite-class candidate pairs.

A position with $a$ compatible markers and $b$ other choices has $ab$ opposite-class pairs. For an unused plane, let $(a_+,b_+)$ and $(a_-,b_-)$ be its split. Whichever sign comes back, the reduction in this ambiguity is at least

$$
ab-\max(a_+b_+,a_-b_-).
$$

Choose the largest such reduction over all exposed sites and unused axes at offsets zero or ±0.375. Break ties by greatest minimum nominal distance from the plane, then stable position, axis and threshold order. Nominal centers use a $2^{-20}$ grid. The bit itself is measured from the continuous projected embedding. This separation is a guarantee about the nominal direction set only. No such claim follows if the true candidate is absent or the noisy observation disagrees with its nominal side.

The writer tries replacing zero through four trailing signs, taking the smallest suffix that achieves the lowest remaining pair count. Charge the replacement count in the existing header. The reader recomputes the locations and thresholds from the prefix and prior observations. Unused suffix bits must be zero. No locations or exception list accompany the packet. At the failed position the new measurement used axis 35 with offset −0.375. The reader had no access to the other version, the intervention site or the empirical target.

## Result on the same seven development pairs

[Summary](polarity-summary.csv) · [Paired uncertainty](polarity-checks.csv) · [Grade script](polarity_grade.py)

| First-choice score | Coupled | Strongest direct | Gain in points, paired 95% | Simultaneous 95% |
|---|---:|---:|---:|---:|
| Original words | 7,180/7,288 | 7,203/7,288 six updates | −0.316 [−0.773, −0.096] | [−0.895, −0.069] |
| Reassigned words | 7,180/7,288 | 7,205/7,288 six updates | −0.343 [−0.794, −0.096] | [−0.911, −0.069] |
| Original marker status | 7,288/7,288 | 7,288/7,288 one update | 0 [0, 0] | [0, 0] |
| Reassigned marker status | 7,288/7,288 | 7,288/7,288 local | 0 [0, 0] | [0, 0] |

These are six representative readers of a fixed sign allocation. The 10,000 paired draws keep all observations from a collection together and reselect the best of five direct rules. The four checks describe seen inputs. The paired spread at saturation gives no population guarantee.

The original six-update rule preserved all 18 true markers but inserted two. They are the **same occurrence** in two orders. The new allocation removed both, with no correct word lost by any of the six tested readers. One existing error changed from *amen* to *iss* where the required continuation was *als*. All rules kept all 124 transposed pieces. Eight signs changed purpose, across six affected records. Every marker-versus-other conflict disappeared. The new schedule uses the same 448 header bytes, 5,612 region bytes and 37,536 sign bits across the 14 records. The marker list, fixed axes, public codebooks and [shared weights](relation-price.json) are document independent.

Full contextual encoding took 1.28 seconds. Creating the original observations took 12.94 seconds, plus 2.86 seconds for reallocating them. The 14 new first-choice reads took 3.85 seconds with evolution and 2.59 seconds with six recurrence updates. Parent and worker peaks were 1,149,124,608 and 808,812,544 bytes separately. The [isolated reader](polarity_reader.py) stops before the contextual lift and QA. Its initial test stopped when NumPy tried to load its random module after the file guard was active. Initializing the public module before the guard fixed that error. The full read comparison restarted from the beginning with the guard intact.

A fresh test should change the scope of a denial and require the answer with evidence in both versions. Keep the [reserved date protocol](counter-registered.md) unchanged.
