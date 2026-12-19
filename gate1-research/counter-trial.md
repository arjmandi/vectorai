# Full inverse fit on one seen date swap

**Six of seven answers in both orders for every sign-based reader at both rates.** A tighter record and an exact one both failed on the same question. The strongest direct state reconstruction in the tighter comparison missed a date untested by any question. Other eligible direct policies preserved that date.

[Plan](counter-registered.md) · [Earlier common record](counter-pilot.md) · [Tighter source](counter-dev/00-768.json) · [Larger source](counter-dev/00-896.json) · [Tighter totals](counter-dev-768-summary.csv) · [Larger totals](counter-dev-896-summary.csv)

Each version has 522 positions. The independent inverse fits have eight profile and lift choices each. The 14 sign-based direct policies also get a selector across their fits. Compare the 20 stored records including the field and the five general state codecs on each side per cap. Both independent writes finish before either list of questions is given to the reader. These are development results on **one collection**. No interval from resampling one source would be informative.

| Record per order | Outcome | Coupled | Strongest direct for this outcome |
|---|---|---:|---:|
| 768 B | Centered state error | 12.527% | 9.655% one update, frozen, once and selector |
| 768 B | Verified in both orders | 6/7 | 6/7 all sign methods |
| 768 B | Changed positions recovered in both orders | 8/8 | 8/8 including the local prior |
| 768 B | Correct pieces | 1,032/1,044 | 1,037/1,044 |
| 768 B | Paired literal 48, 112 and 224 | 5, 0, 0 | 6, 5, 0 four updates |
| 896 B | Centered state error | 0% | 0% |
| 896 B | Verified in both orders | 6/7 | 6/7 |
| 896 B | Changed positions and pieces | 8/8 and 1,044/1,044 | 8/8 and 1,044/1,044 |
| 896 B | Paired literal 48, 112 and 224 | 6, 6, 6 | 6, 6, 6 |

The [prior pilot](counter-pilot.md) used a shared hard lift. Allowing separate fits lowered the 768-byte field's error from 20.308% to 12.527% and the best direct error from 14.443% to 9.655%. The field chose a weighted lift on both sides. The selector chose one direct joint update on both sides. That policy still got all four targeted positions right. Full states and all the sign approaches selected the four pieces for “2001 -- 2002 season” instead of just “2002”, with the same overrun when the dates trade places. The five general state codecs each verified zero pairs at both rates.

## One missed year

On the original side the direct selector read **2018** at position 433 where **2015** was required. The field correctly read **2015**. After swapping with position 457 both read **2018** at 433. This distinction disappears from the question total because the annotation only targets 457 of these two sites. A direct prior at the same rate kept both years. The direct selector selects for state loss and initial-choice disagreement across the entire document. It cannot observe the target spans.

### Does evolution explain that difference?

The [crossed diagnostic](counter-miss.json) holds each observed body fixed, then replays the prior, one joint update, the ODE and the two channel ablations in double precision before the final contextual lift. If more iterations alone recover the year, the ODE should restore 2015 on the direct body. If the observations suffice, one update should keep 2015 on the field body.

| Writer's observation schedule | Signs at 433 | Local log odds of 2015 over 2018 | Count contribution | Attention contribution | After one update | After evolution |
|---|---:|---:|---:|---:|---|---|
| Broad, centered, chosen by one update | 6 | +3.845 | −5.416 | +0.132 | 2018 | 2018 |
| Broad, translated, chosen by field | 7 | +12.289 | −5.419 | +0.145 | 2015 | 2015 |

**The observations decided the winner.** On the first body, dropping attention leaves 2018. Dropping the count term restores 2015 with mass 0.977. Two other sites, 457 and 498, supply a total of 1.995 local probability for 2018. Even removing either one separately leaves the one-step log odds below −0.74. The signs match only one public alternative, 2015, but the likelihood allows sign errors. The nominal direct control would enforce that unique match. The [Hester example](rates-hester.md) shows why the signs cannot always be trusted.

A precise [single-update limit](counter_miss.py) follows from scaling the incoming counts by $w$. Let $a,b$ be the two positive prior masses times four, $x,y$ their incoming counts, and $L$ the log likelihood ratio plus the context contrast. With the initial posteriors fixed, 2015 outranks 2018 exactly when

$
(e^L a-b)+w(e^L x-y)>0.
$

On the first body the crossing is at $w=0.233733$ to six decimals. The required year loses this contest at the deployed $w=1$. The second body's odds stay positive throughout $[0,1]$. This concerns two candidates and one update. It does not prescribe a universal damping factor or constrain later changes in context.

## Cost and reproducibility

[768-byte ledger](counter-dev-768-costs.csv) · [896-byte ledger](counter-dev-896-costs.csv) · [768-byte audit](counter-dev-768-audit.json) · [896-byte audit](counter-dev-896-audit.json)

At each rate a policy paid 64 header bytes and 808 region bytes across the two records. The remaining 5,312 or 7,360 sign bits fit without padding. At 768 bytes, the field spent 5.19 seconds writing and 3.21 reading both versions. One joint update used 4.64 and 3.45 seconds. The selector spent 23.72 seconds writing with common setup, or 65.07 with separate setup. At 896 bytes the corresponding field costs were 5.81 and 3.29 seconds, the selector's 22.54 and 4.45. Shared encoding took 0.18 and 0.14 seconds. The complete comparison used 95.67 and 97.45 seconds on a shared machine. Writer and reader peak RSS reached 1,864,187,904 and 1,522,679,808 bytes. Peak MLX allocations were 1,192,736,732 and 1,221,654,492 bytes respectively and may overlap with RSS.

A [fresh restore](counter-restored.json) from the three calibrated public bundles reproduced all 80 packet digests, targets, selections, state errors, changed-site outcomes, teacher and compressed question traces. To repeat use the [paired date instructions](REPLAY.md#paired-dates), then run `counter_miss.py` in the same research environment. The first-choice analysis needs the locally regenerated packets.

The [34 reserved pairs](counter-registered.md) remain the independent test. Keep their two budgets, the impossible repeat cases, all target and nontarget edits and the seven outcomes at each rate fixed.
