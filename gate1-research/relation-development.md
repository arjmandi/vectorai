# Spending the order savings

**Development, before the held comparison.** The previous collection lost its publisher spelling despite having the correct public direction and five correct signs. Two possible causes were missing phonetic or syntactic information and insufficient bits to discriminate similar projections. The [context probe](relation-law.md) changed the name to a different error. Here we change the number and placement of signs under the same cap.

## Order is compressible

[Public fit and byte counts](relation-order.json) · [Causal coder](relation_order.py) · [All measured variants](relation-measure.json)

The 1,275 positions of the first bundle required 1,594 B of fixed-width regions. The best frequency-only version took 1,220 B. A causal range code with a shared transition prior and suffix contexts up to three symbols long uses **1,077 B** for exactly the same ordered regions. Its model tag is in the existing header. No prompt, document boundary hint or suffix counts are needed. Both sides start with public counts and update from the paid prefix using integer arithmetic. The fit uses the first 229,376 NewsQA positions, 99,837 B compressed on disk and 8,396,800 B for the shared array in memory. All 13 coder choices round-tripped exactly.

At fixed 2,048 B the extra 143 B buys 1,144 signs. Hold the 70% inverse correction, one rotation, gain 12 and slope 12 fixed. With 6,368 signs, 329 positions had multiple sign-compatible centers including the truth. At 7,512 signs this fell to 185. Disagreements between the true center and at least one sign **increased** from 28 to 34. Stronger allocation can uncover noisy measurements.

| On this single bundle, before the final lift | Independent | One attention update | Four updates | Evolving attention |
|---|---:|---:|---:|---:|
| Frequency-only order | 1,205 | 1,228 | 1,234 | 1,233 |
| Causal order | 1,258 | 1,264 | 1,263 | 1,264 |

All four with the new order code recover “Hodder & Stoughton”. The joint change in name recovery cannot be attributed to evolution. These counts compare specific packets, with no uncertainty estimate from a single source.

## Compressing the prior can help and hurt

[48 trials](relation-balance.json) · [Driver](relation_balance.py). In these trials, the initial mass for allocating signs is proportional to one plus the observed training count, the rounded square root of that quantity, or a constant. These are respectively active, broad and uniform mass. Later updates use only the paid signs. The observation likelihood at readout remains separate.

With the broad profile and 90% correction on the same rotation, gain and slope, 1,256 of 1,275 sites had exactly one matching center, equal to the true direction. Three had the true direction among multiple possibilities. Sixteen had a sign disagreement. The field missed four positions, the independent reader four, one update two and four updates four. The uniform profile cost the field 24 errors. The same broad setting under 1,792 B gave 100 field errors, compared with 95 for active. The new [writer menu](relation_design.py) allows the same four settings per reader and cap. It includes alternatives for lower rates.

## How much generalizes within development?

[Per-source choices](relation-development/) · [All 70 rows](relation-development.csv) · [Paired checks](relation-development-checks.csv) · [Timing and rates](relation-development-cost.json)

Screen the first-stage choices only on all 14 development bundles. Each reader selects a setting with minimum disagreement against the contextual inverse, then minimum mean negative log mass of that inverse. The inverse itself misses two of 17,716 positions. This is a diagnostic of the first choice, **before** the contextual lift and the separate question head. No original word identity enters the selector.

| Correct of 17,716 | 2,048 B each | 1,792 B each |
|---|---:|---:|
| Independent | 17,600 | 16,157 |
| One recurrence update | 17,603 | 16,412 |
| Larger frequency prior | 17,604 | 16,279 |
| One attention update | 17,618 | 16,676 |
| Frozen forcing | **17,620** | 16,672 |
| Four direct updates | 17,608 | 16,680 |
| Evolving attention | 17,610 | **16,687** |

Against the best direct selection at each rate the differences were −0.056 percentage points [−0.102, −0.017] and +0.040 [−0.107, +0.091]. These are 10,000 paired whole-document draws with the rival reselected each time. The simultaneous limits across eight exploratory checks were [−0.119, −0.006] and [−0.178, +0.119]. No complete document was exact. At the lower rate, attention helped relative to the best local prior by 2.303 points [1.610, 3.006]. A full direct test needs more than a local prior. The lower-rate direction of effect is unresolved.

Fourteen headers use 448 B and the regions use 14,874 B at both rates. The total sign counts are 106,800 and 78,128. Screening took 71.1 and 68.8 s. The field took 21.8 and 21.6 s after common preparation, compared with 1.85 s at both rates for frozen forcing. These times exclude the final read and QA. No application speed claim follows.
