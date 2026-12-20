# Which event happened in which year at 768 bytes?

**The field answered 136 of 263 questions in both versions. A direct frequency prior answered 152, including every field success.** The field reconstructed 364 more pieces across the two orders than that prior and still lost 16 paired answers. Those 16 correspond to only six distinct date sites in six collections. The strongest direct state reconstruction also beat the field. None of seven primary comparisons passes.

[Registration](counter-registered.md) · [Frozen inputs and code](counter-lock.json) · [Receipts](counter-held/) · [Audit](counter-held-768-audit.json) · [All methods](counter-held-768-summary.csv) · [Source totals](counter-held-768-pairs.csv) · [Contrasts](counter-held-768-comparisons.csv)

## An event the field lost

Collection 20, question 6 asks “when did television come out in the us”. The source excerpts at position 391 read “States began on July 2 , **1928** , fifteen months before the United” and “States began on July 2 , **1929** , fifteen months before the United”. Only the year is changed in this excerpt. Each full paragraph has two years exchanged, keeping its entire piece histogram fixed. Truth here means following the supplied version.

| Read | Before | After |
|---|---|---|
| Full states and direct prior | 1928 at 391 | 1929 at 391 |
| Field at the required position | 1930 | 1880 |
| Field answer | 1930 at 391 | August 2 , 1880 at 388–391 |

The field made 45 and 44 errors across the respective records. The prior made 51 in each. Fewer errors across a passage can coexist with both target facts missing. The question and annotation enter grading after two independent writes. No source-specific tokens or unpriced alignment maps pass to the decoder.

## Paired results

All 34 reserved collections completed. They contain 119 paragraphs from 113 source components, 17,154 positions per version and 116 distinct normalized prompts. The repeated questions stay in the denominator. Identical prompts with conflicting required positions make [at least 11 pairs impossible](counter-prompt-ceiling.json) for this deterministic reader. Even full states verify only 151 pairs.

| Primary outcome | Field | Strongest direct | Gain in points | Paired 95% | Simultaneous 95% |
|---|---:|---:|---:|---:|---:|
| Centered state error ↓ | 15.509% | 15.138% selector | −0.371 | [−0.517, −0.236] | [−0.584, −0.169] |
| Verified in both / 263 | 136 | 152 prior | −6.084 | [−11.236, −2.542] | [−13.978, −1.194] |
| Edited sites in both / 238 | 222 | 237 prior | −6.303 | [−10.504, −2.586] | [−12.705, −1.314] |
| 48 exact words in both / 263 | 82 | 84 selector | −0.760 | [−4.529, 1.515] | [−6.640, 2.823] |
| 112 exact words in both / 263 | 75 | 83 selector | −3.042 | [−9.486, 0] | [−13.944, 0] |
| 224 exact words in both / 263 | 75 | 83 selector | −3.042 | [−9.486, 0] | [−13.944, 0] |
| Mean zoom | 29.404% | 31.686% selector | −2.281 | [−7.703, 0.481] | [−11.386, 0.927] |

Positive favors the field, reversing the sign on error. Each of 10,000 paired draws resamples all 34 whole collections with replacement and reselects the strongest eligible direct arm per outcome. Seed 701228. The simultaneous limits cover 14 primary comparisons across two registered caps. The nominal rule and row model tie the prior on paired answers and edited sites. The selector used the prior in 38 of 68 writes and verified 138 pairs. The field verified 153 before and 146 after, compared with 159 each for the prior. The latter had 21.212% state error. Four direct updates alone reached 15.289% and 145 pairs. The best generic state codec had 86.090% error. The relevant comparison includes the closer direct rivals with the same measurements and fitting opportunities.

## What failed

[Every question](counter-held-768-questions.csv) · [Examples and partition](counter-held-768-failures.json) · [Grading code](counter_failures.py)

* On both versions the field retained 113/124 targeted year sites, compared with 124/124 for the prior. It recovered 33,690/34,308 total pieces and the prior 33,326. Both reconstructed 19 of 34 entire pairs exactly.
* Of the field's 127 failed pairs, 21 lacked the required year in at least one version. A further 60 kept the year while some other wording differed. The remaining 46 failed with **all words and states exact**. Fixing the equation alone cannot resolve those 46 while preserving exact reconstruction and the same deterministic question head.
* Of the 16 failures that the prior recovered, 11 concern five missing years. The other five all point to site 196 in collection 33. Those year pieces survived. Repeated prompts amplify the cost of a single failure. These are counts of associated errors and require an intervention for causal attribution.
* The field lost 15 full-state successes and gained none. The prior lost two and gained three. A net increase of one over the uncompressed reader includes changed answers on imperfect reconstructions. For example, on collection 5 the field and the prior both correctly said 1986 for the band question but cited position 25 instead of 152. Neither gets credit.

## Cost and decision

All 1,360 independently written packets passed validation. One policy pays 68 × 768 = **52,224 bytes** for both orders of 160,814 source bytes. The field and prior each spend 2,176 bytes on headers, 27,482 on ordered regions and 180,528 bits on signs, without padding. Each record is capped separately. The [frozen shared files](relation-price.json) occupy 550,912,384 reader bytes and 560,743,048 distinct bytes across both processes. There was no training on the reserved texts. Public pretraining may overlap.

[Measured costs](counter-held-768-costs.csv) across 68 records include 5.76 s of common encoding. The field took 213.33 s to fit and 128.59 s for reader calls, including 23.15 s of reconstruction, 48.25 s of lexical work and 56.96 s of QA. The prior took 170.11 s and 133.93 s. Selection cost 967.74 s with shared work or 2,503.96 s summed separately, followed by 133.85 s of reading. Peak process RSS was 2,178,564,096 bytes for the writer and 1,803,468,800 for the reader. Peak MLX allocations were 1,218,443,100 and 1,220,589,404 bytes respectively and may overlap RSS. Jobs shared the machine and some work was [resumed](restart.md). These are accumulated timing diagnostics, without a speed claim.

**Next test.** A lost year might be absent from the paid measurements, or contextual evolution might reverse a valid local choice. Change the reader on each saved payload while preserving its sign schedule and lift. Check both the initial year and the actual final answer. This follow-up on seen inputs is exploratory. The second registered rate stays fixed.

[First-choice interventions](counter-angles.md) recovered all 16 missing edited sites and lost two others by keeping the field and using the other measurement plan. Those 16 are edited sites, distinct from the 16-question difference in the original comparison.
