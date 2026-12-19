# Does allowing a larger equation help?

**Exploratory follow-ups.** With three times the bytes, the first coupled equation reduced its four-book attention reconstruction error from 12.68% to 6.81%. A static model used the same increase to go from 7.04% to 4.55%. Expanding a record and computing the same record more precisely are different interventions. All results here change the record.

## Attention functions of four books

| Bytes allowed per book | First equation error ↓ | Original best static error ↓ |
|---:|---:|---:|
| 16,384 | 12.677% | 7.039% |
| 32,768 | 8.722% | 5.324% |
| 49,152 | 6.811% | 4.550% |

These pooled errors cover 10,912 question-token directions for each book. They measure responses from a virtual attention layer. The scores do not grade reader answers or exact words. [Full results](results/attention.csv) · [Paired uncertainty](results/comparisons.csv) · [Records](results/records.csv)

## Controlled statements

| Task | Rate relative to source | Equation state error ↓ | Best static error ↓ | Equation answers ↑ | Best static answers ↑ |
|---|---:|---:|---:|---:|---:|
| Roles | 2% | 94.16% | 63.10% | 28.8% | 33.9% |
| Roles | 4% | 90.57% | 3.91% | 29.7% | 99.8% |
| Roles | 8% | 85.22% | 1.35% | 38.6% | 99.8% |
| Negation | 2% | 88.91% | 63.39% | 57.2% | 57.2% |
| Negation | 4% | 84.71% | 2.14% | 55.5% | 100% |
| Negation | 8% | 78.81% | 0.02% | 55.7% | 100% |
| Composition | 2% | 91.50% | 57.16% | 16.4% | 25.5% |
| Composition | 4% | 87.94% | 3.34% | 18.2% | 100% |
| Composition | 8% | 81.43% | 0.69% | 22.9% | 100% |

This table keeps the initial competitor set for rate comparisons. Each static column selects its own best method for each outcome. The later [specialized transfer result](PARTITION-RESULTS.md) already reaches 99.8% at 2%. Repeated clause types allow a training-only codebook to work very well. The shared table also has a cost. Increasing width in this fixed Fourier-input equation did little for abrupt statement changes. On negation it reduced squared error while ordinary answer accuracy declined.

[All story metrics](results/semantics.csv) · [Question and state comparisons](results/comparisons.csv) · [Boundaries of the first evaluation](REPORT.md)

## A better equation and a better static competitor

Differentiating a softmax-weighted mean along a ray gives a covariance for its slope and a higher moment for its curvature. A [coupled equation with hidden curvature channels](MOMENTS.md) uses that structure. The direct control uses the same fitted low-rank factors in a static nonlinearity. Also compare six-bit optimized keys and values and an alternating least-squares and quasi-Newton fit inspired by [KVSculpt](https://arxiv.org/abs/2603.27819). The [implementation differences](MOMENTS-FIT.md) matter. The local task fits one layer's response under a fixed byte cap.

| Direction sample | Coupled curvature | Six-bit KV | Alternating KV | Matched direct curvature | Gap to strongest, points |
|---|---:|---:|---:|---:|---:|
| Question tokens | 4.240% | 5.072% | 3.671% | **3.573%** | 0.667 [0.639, 0.697] |
| Prose tokens | 4.137% | 5.312% | 3.973% | **3.625%** | 0.512 [0.487, 0.539] |
| Prose queries multiplied by 1.5 | 15.089% | 16.554% | **12.752%** | 13.624% | 2.337 [2.209, 2.467] |

All models receive 32,768 bytes per book. All entries are errors or error excesses, with smaller better. The paired 95% intervals are descriptive. The two prose books supply 4,096 new directions evaluated against the same four source records. The last row stresses extrapolation. Stronger query vectors change how sharply attention concentrates.

A new equation beating the **old** 5.324% comparator would be a misleading stopping point. Once the same insight about the target's curvature is available to a direct model, the direct model wins at ordinary strength. Reading the ODE with a more accurate numerical reference changes 4.24035% to 4.24034% on questions. The useful discovery is structure in the response function. There is still no measured advantage for the continuous dynamics themselves.

[Scores](results/moments-scores.csv) · [Paired comparisons](results/moments-comparisons.csv) · [Audits](results/moments-audit.csv) · [Charged bytes](results/moments-records.csv) · [Alternating fits](results/moments-alternation.csv)
