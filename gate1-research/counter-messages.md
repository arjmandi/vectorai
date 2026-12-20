# Two useful signals can jointly reverse a date

On collection 26, position 12 of the edited passage, the measured signs favored suffix **75** over **76** by 2.506 log units. The public frequency prior added 0.383. Evidence from other members of the same region subtracted 2.615. The attention response subtracted another 2.040. Each influence alone left the correct candidate ahead. Together they reversed it. The field chose **76**, even though **75** was the unique nominal match.

Both ablations were actually rerun. Holding the paid measurements fixed, either removing the counts or removing the attention term recovered **75** after evolution. A single combined update already preferred **76**. This failure occurs before lifting the probabilities to contextual embeddings or requesting an answer.

[Definitions](relation_law.py) · [Ablations](counter_messages.py) · [All sites](counter-held-768-messages.csv) · [Error margins](counter-held-768-message-errors.json) · [Totals](counter-held-768-message-summary.csv) · [Intervals](counter-held-768-message-limits.csv) · [Resampling](message_limits.py)

## What is compared

Reuse each of the two independently fitted measurement plans for all 34 scored date pairs at 768 bytes per version. Prices include the original method code, ordered regions, thresholds and signs. The two versions were written independently. This is a retrospective experiment on the same passages as the [plan analysis](counter-angles.md). No question was used. Replaying the original plan and law reproduced every original edit flag and first-choice count.

For the wrong direction $b$ chosen by the field and the true candidate $a$, measure the log ratio of **the next update** at state $q$. Write $\Delta h=h_a-h_b$ and let $P(q)$ be the smoothed leave-one-out counts. Then

$$
\log\frac{F_a(q)}{F_b(q)}
= \Delta\ell+\Delta\log p^0
 +\Delta(\log P(q)-\log p^0)+0.7\,\Delta M(q).
$$

The observation $\ell$ and local frequency $p^0$ are fixed. Counts and attention $M$ use evolving states. This identity concerns the softmax target $F$. For the continuous equation the probability difference at depth $T$ equals its initial difference times $e^{-T}$ plus $\int_0^T e^{s-T}(F_a(q(s))-F_b(q(s)))\,ds$. A positive final update alone does not force the endpoint to agree. On the prior plan, collection 22 site 286, the next-update margin for **2017** over **2007** went from −1.273 to +0.210. The numerical endpoint still chose **2007**. The two measured margins provide no bound between samples.

## Retain all errors

On the field plan the field missed 20 of the 476 edited positions. In 11 cases the observation plus frequency already ranked the truth below the field's eventual choice. After one combined update the pairwise margin was negative in all 20. It was still negative in all 20 at the endpoint. Removing the contextual terms altogether recovered eight of these 20 and broke nine other positions. Removing only the counts recovered three and broke two. Removing only attention recovered four and broke nine.

The other uniquely compatible true direction overruled on this plan was **87** at collection 5, site 367. Observation plus frequency gave +0.897 against **82**, count effect was below 0.00001 in magnitude and attention gave −1.283. Keeping counts alone recovered **87**. That intervention failed at collection 20 site 391. There, **1928** and **1929** had tiny positive local margins against **1930** and **1880**. Counts alone reversed both. Removing counts also failed because attention alone chose **1908** and **1880**. The local rule got both right.

| Plan | Reader | Correct / 476 | Both versions / 238 | Both targeted versions / 124 |
|---|---|---:|---:|---:|
| Field | Local prior | 455 | 219 | 113 |
| Field | Counts only | 451 | 216 | 109 |
| Field | Attention only | 457 | 223 | 115 |
| Field | One combined update | 453 | 219 | 111 |
| Field | Sixteen direct fractional updates | 456 | 222 | 113 |
| Field | Coupled field | 456 | 222 | 113 |
| Prior | Local prior | 475 | 237 | 124 |
| Prior | Counts only | 475 | 237 | 124 |
| Prior | Attention only | 474 | 236 | 123 |
| Prior | Sixteen direct fractional updates | 474 | 236 | 123 |
| Prior | Coupled field | 474 | 236 | 123 |

Counts only and attention only each use the integrator. The direct competitors in this particular comparison are the local prior, one update, a frozen message, four full updates and sixteen fractional updates. The strongest direct count is reselected among these five in 10,000 paired resamples of the 34 sources, seed 740311. Simultaneous limits cover 36 exploratory contrasts across two rates.

| Paired first-choice margin, both versions | Difference, points | Paired 95% | Simultaneous 95% |
|---|---:|---:|---:|
| Field plan versus strongest direct | 0 | [−2.016, 0] | [−3.927, 0] |
| Prior plan versus strongest direct | −0.420 | [−1.293, 0] | [−2.119, 0] |
| Field plan versus counts alone | +2.521 | [0, 5.285] | [−1.304, 7.324] |
| Field plan versus attention alone | −0.420 | [−2.155, 1.293] | [−3.432, 2.621] |

The sixteen-update direct reader and field agree on correctness at every edited site under both plans. None of the 18 contrasts at this rate has a positive simultaneous lower bound. Computing all ablations from the saved records took 76.75 seconds with peak RSS 802,783,232 bytes. The [full crossed reads](counter-cross.md) include later stages and have different denominators.

**Decision.** A global deletion of either influence creates new errors. Test the [writer objective](numbers.md) on development pairs and distinguish errors in the direction estimate, inadequate measurement and decisions reversed by a message. The example predicts a useful separate test of a local constraint on the combined update. Give any such constraint equally to direct readers.
