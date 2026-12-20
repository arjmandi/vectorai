# Losing the chain at ten bits per position

On the 36 reserved MuSiQue-Ans contexts the coupled field verified **9 of 78 steps and no complete chain**. Four direct updates matched the same nine steps. Of the 13 steps the QA head had verified on the original wording but the field missed, all 13 had damaged answer neighborhoods. Most other failures predated any compression. The field also had measurably higher state error than the direct selector. No gate passed.

[Trial contract](hop-registered.md) · [Frozen cohort](hop-lock.json) · [Audit](hop-held-floor-audit.json) · [Receipts ending in -floor](hop-held/) · [All readers at this cap](hop-held-floor-summary.csv) · [By source](hop-held-floor-sources.csv) · [Paired comparisons](hop-held-floor-comparisons.csv)

## Complete lower rate

The document budget is $32+\lceil 10n/8\rceil$ bytes for $n$ pieces. For lengths 1,043 to 1,531 this gave 1,336 to 1,946 bytes. All 576 physical records passed verification. The selector preserved one direct packet per question set, chosen by squared state error alone. It chose one update 17 times, the eight fractional updates nine times, a four-layer stack five times, frozen messages twice, sixteen fractional updates twice and 32 fractional updates once. The field selected endpoint settings by the same state error objective. The question and any decomposition arrived afterward.

Larger gains in points favor the field. The 10,000 paired draws resampled all 19 overlap components with replacement and reselected the best direct method for each outcome and draw. Seed 160378. The simultaneous limits use Bonferroni over both rates and 11 outcomes. Zero of 11 passed at this rate and [zero of 11 at 2,048 bytes](hop-held-fixed.md). Zero-width limits denote sample ties.

| Outcome | Field | Strongest direct | Gain | Paired 95% | Simultaneous 95% |
|---|---:|---:|---:|---:|---:|
| Centered state error | 26.2613% | 25.6575% selector | −0.6038 | [−1.1244, −0.1872] | [−1.4402, −0.0981] |
| Correct pieces / 49,566 | 47,089 | 47,177 selector | −0.1775 | [−0.3393, −0.0474] | [−0.4399, −0.0214] |
| Original questions / 36 | 2 | 2 stack | 0 | [0, 0] | [0, 0] |
| Verified steps / 78 | 9 | 9 stack | 0 | [0, 0] | [0, 0] |
| Complete chains / 36 | 0 | 0 single | 0 | [0, 0] | [0, 0] |
| All step neighborhoods / 36 | 16 | 16 single | 0 | [−7.3193, 0] | [−11.1111, 0] |
| All supporting paragraphs / 36 | 11 | 12 single | −2.7778 | [−6.8182, 0] | [−8.7719, 0] |
| Verified, exact 48-word view / 78 | 5 | 5 single | 0 | [0, 0] | [0, 0] |
| Nested 112 words / 78 | 3 | 3 single | 0 | [0, 0] | [0, 0] |
| Nested 224 words / 78 | 3 | 3 single | 0 | [0, 0] | [0, 0] |
| Mean nested step rate | 4.7009% | 4.7009% single | 0 | [0, 0] | [0, 0] |

The single update verified seven steps and one original. It shows a two-step deficit that disappears with the stronger direct choices. The direct neural state codec recovered 15,172 pieces and no verified steps, with 86.8357% centered error. The large improvement over this narrower comparator is also available to direct methods using the identical discrete measurements.

## What failed

[Every event](hop-held-floor-events.csv) · [Failure counts](hop-held-floor-partition.csv) · [Examples and overlaps](hop-held-floor-failures.json)

| Field outcome | Originals / 36 | Structured steps / 78 |
|---|---:|---:|
| Verified | 2 | 9 |
| Missed despite every piece correct | 5 | 8 |
| Missed with full support paragraph intact and damage elsewhere | 7 | 14 |
| Missed with neighborhood intact and paragraph damaged | 8 | 14 |
| Missed with no intact neighborhood | 14 | 33 |

All five exact state matrices still missed the original question. Among the 36 failed chains, five had every piece correct, six more had every supporting paragraph intact and another five had all the required neighborhoods. The remaining 20 were missing at least one neighborhood. A failed earlier step accompanied 32 later failures in 36 dependent steps with a parent miss. [Intervening on the history](hop-cascade.md) at the higher rate showed why this association is insufficient to identify propagation.

On item 335 the field gave **Hawk Nelson** for the artist who released *Live Life Loud*. The answer and location were right but the evidence failed. Asked for the record label, the original question returned the same artist name instead of **Fair Trade Services**, even on raw words. Preserving everything would repair the evidence for the artist and still leave a wrong answer to the original question. On item 276 the field reproduced every piece, yet the original response remained **1915** instead of **1065**.

## Accounts

[Component costs](hop-held-floor-costs.csv) · [Public assets](relation-price.json) · [Input and training details](hop-registered.md)

All arms paid 63,123 bytes for the same 208,592 UTF-8 bytes and 49,566 target rows. The field used 1,152 bytes for headers, 34,893 for region sequences and 216,624 sign bits (27,078 bytes). The stack and selector paid the same totals. Region identity and signs can carry substantial lexical information. These are measurements of the reconstructed directions with a large shared decoder. They have no general language compression guarantee.

| Method | Write seconds | Read seconds | Of which field or map | Of which word projection | Of which questions |
|---|---:|---:|---:|---:|---:|
| Field | 223.00 | 265.18 | 94.38 | 64.59 | 106.21 |
| Stack | 154.04 | 188.99 | 27.38 | 61.55 | 100.07 |
| Direct selector | 457.02 | 191.46 | 28.88 | 60.40 | 102.18 |

Shared encoding took 7.25 s. Fitting every direct option independently costs 1,687.01 s for the selector before sharing work. The union of public model files is 560,743,048 bytes, including 550,912,384 for reading. Host and reader high water marks were 2,154,905,600 and 1,914,978,304 bytes. These clocks include concurrent work on the first Mac. They cannot establish a service speedup.

## Is the lost evidence mainly in the final word projection?

**No. All 69 wrong pieces in the damaged step neighborhoods were already wrong at the first choice.** The final projection retained all 69. Restoring those neighborhoods requires an improvement earlier in the read, or a different projection able to correct these early errors.

[Replays](hop-held-floor-witness.json) · [Reader audit](hop_witness.py) · [Distinct errors and paired changes](hop-damage.json) · [Accounting code](hop_damage.py)

We replayed every field step lacking an intact answer neighborhood. These 33 steps spanned 20 documents. The field, the best fixed direct method for verified steps (four updates) and the writer's direct selector needed 57 distinct packet reads after accounting for overlaps. Each reproduced its registered decision. Only the packet, shared assets and prompts went to the isolated process. The grader compared the before and after choices at all valid answer locations. This subset is selected by **field** failure. It is not a new unconditional method ranking.

* All 33 supported neighborhoods were obtainable with full states. The QA head on raw wording had verified 13 of these 33. Those are exactly the 13 verified steps lost to compression. In eight of the 33 the field still produced the right answer at a legal location but lacked its evidence.
* Across all eligible occurrences there were 69 distinct damaged positions in the field and the same count in the stack. Each position belonged to a single step in this sample. Of the 69, **67** had both the true and inferred direction compatible with the paid region and signs. Four had no sign measurement. The direct selector left 65 damaged positions and restored three of the neighborhoods, without verifying any of those three answers.
* The other two cases have different causes. In item 350, step 2, position 84, six signs uniquely admitted the suffix **isc**, excluding the required **umb**. The true piece was in the paid region. In item 738, step 2, position 557, two signs left eight alternatives, including **and**. The predicted **He** violated at least one of the signs.
* Item 335 shows one ambiguous choice. Three signs left four matching directions at position 536. Both **from** and the predicted **in** fit. This was the only defect in [532, 550), four positions before the correct answer at [540, 542). The labels give this location only to the grader.

A deterministic rule using only local compatibility cannot distinguish two compatible directions without some further input. That input could be a contextual prior or another observation. The count 67 is **not** an information-theoretic lower bound on extra bits. In particular signs can share a code, and multiple valid answer locations offer alternative repairs. Even a perfect repair need not change what the question head chooses.

The replay took 385.97 s. Peak RSS reached 789,217,280 bytes in the host and 1,735,901,184 in the isolated process.

## Raising the cap by a total of 10,605 bytes

These secondary contrasts compare the same field on both rates. The field gets 10,605 more bytes over 36 documents. Each record is refitted separately. These are not nested code paths. Resample 19 components 10,000 times at seed 160385 and adjust for seven contrasts. Gains are higher-cap minus lower-cap percentages. All denominators, gains and regressions are in the [paired ledger](hop-damage.json).

| Outcome | Lower → higher | Gained · lost | Gain in points | Paired 95% | Simultaneous 95% |
|---|---:|---:|---:|---:|---:|
| Original questions / 36 | 2 → 2 | 0 · 0 | 0 | [0, 0] | [0, 0] |
| Evidence available / 78 | 45 → 75 | 30 · 0 | +38.46 | [21.43, 57.81] | [16.26, 63.67] |
| Step answer and interval before context check / 78 | 17 → 22 | 6 · 1 | +6.41 | [0, 16.07] | [−2.39, 20.69] |
| Verified step / 78 | 9 → 21 | 12 · 0 | +15.38 | [5.77, 29.31] | [3.01, 35.87] |
| Full step paragraph / 78 | 26 → 69 | 43 · 0 | +55.13 | [35.00, 75.71] | [28.82, 80.30] |
| All step paragraphs / 36 | 11 → 29 | 18 · 0 | +50.00 | [30.61, 72.73] | [25.00, 79.41] |
| Complete verified chain / 36 | 0 → 5 | 5 · 0 | +13.89 | [4.17, 29.63] | [1.68, 37.04] |

Extra storage helped structured reading. At the higher rate one direct update also verified 21 steps and five chains. The original questions did not benefit. A mechanism worth testing next should discriminate competing directions with the measurements already bought, or change which measurements are bought. A larger state readout alone has to explain why it would recover mistakes that started before the last projection.
