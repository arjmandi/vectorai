# Can stronger interactions rescue every missing word?

**No, given these paid regions and the first-choice readout.** In the [earlier development test](scope-pilot.md) 52 of 6,400 correct pieces were outside their paid candidate regions at both rates. Another 12 in-region targets were inconsistent with the observed signs. On the [date examples](counter-screen.md) every target was in its region, but 24 true pieces still violated signs at 896 bytes. Enforcing every observed sign as an exact constraint would discard correct answers to a representation problem that had already been solved on those examples.

[Per-record census](cone-census.csv) · [Diagnostic radii](cone-census.json) · [Exact exclusions](region-ceiling.json) · [Grader](cone_census.py) · [Tests](test_cone.py)

## Two different limits

Let $A_i$ be the set of public directions in the paid region at site $i$. If the readout must return an element of $A_i$, a true public direction outside $A_i$ forces an error at that position, regardless of latent state dimension, message range, nonlinearity or integration time. The same is true with any further restriction of $A_i$. This says nothing about a new writer that changes the regions or the later contextual lift and lexical head, which may change the answer again.

[Checking the exclusions](region_ceiling.py) gives a specific cause. On one excerpt all four versions exclude *complication* at position zero. On another, each version excludes 12 correct pieces. Eleven are fragments of six right single quotation marks (’), and one is an adjoining *s*. At positions 2 and 3, for instance, the recorded regions are 507 and 734 while the required regions are 726 and 727. Decoding the pieces in isolation shows replacement characters. The smallest complete UTF-8 substring is one quotation mark. The two budgets use identical regions on every version. More signs **within** a wrong region cannot recover the excluded first choice.

## The distance to the observed sides

The [integer calculation](cone_metric.py) measures a separate discrepancy. In rotated coordinates let $z_{iam}$ be the public center of candidate $a$ on axis $m$, $c_{im}$ a decoded threshold, and $s_{im}$ the observed sign, zero if absent. For the closed set $S_i$ of all vectors satisfying $s_{im}(u_m-c_{im})\ge0$, the squared Euclidean distance of the candidate to $S_i$ is

$$
D_{ia}=\sum_m \min(0,s_{im}(z_{iam}-c_{im}))^2.
$$

Each measured coordinate can be projected to its nearest permitted value independently. An already admissible coordinate contributes zero. Otherwise the threshold is nearest. This proves the formula. Distinct axes occur only once per row. The real measurement uses a strict inequality for a negative sign, so equality on that face gives an infimum. The closed test is conservative. The computation uses units of $1/1024$ and exact signed integers. At most 48 terms of magnitude at most $2{,}000{,}000$ before squaring fit safely in signed 64 bits.

If a paid radius $r$ really bounds the difference from a desired center to the measured vector on these coordinates, then $D_{ia}\le r^2$ is necessary. A zero radius for all rows can be too restrictive. To measure this effect, the **grader only** uses the actual targets to find radii that admit all the in-region targets. It rounds each required radius upward to a multiple of 16 grid units, with the last of 64 codes admitting all alternatives. It tests one radius for the whole record, then five radii grouping sites with at most three, four, five, six or at least seven signs. The latter requires 30 bits in a deployed format. These are source-informed diagnostics. An eligible writer would have to derive every radius from embeddings alone, serialize the choice and repeat all controls. No score here receives credit for such a writer.

| Seen inputs | Pieces | Outside region | True direction matches every sign | Unique nominal match, correct or wrong | Wrong unique | Unique surviving with one diagnostic radius | Unique with five |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dates, 768 B | 7,288 | 0 | 7,268 | 6,172 | 0 | 6,175 | 6,188 |
| Dates, 896 B | 7,288 | 0 | 7,264 | 7,258 | 0 | 7,180 | 7,282 |
| Adverb swaps, 448 B | 6,400 | 52 | 6,336 | 3,247 | 4 | 2,851 | 3,119 |
| Adverb swaps, 512 B | 6,400 | 52 | 6,336 | 5,812 | 26 | 4,769 | 5,426 |

The nominal match uses the exact sign convention. A singleton under this rule can be wrong. The last two columns count guaranteed singletons for **in-region targets in the diagnostic**, with excluded sites still in the denominator. The row counts across rates are paired and the four versions share most words. These are deterministic counts on 14 date records and 20 adverb records per rate, before any question. No population inference is intended. The [date miss](counter-trial.md) shows a useful case for constraining recurrence. Conversely the [one-sign intervention](rates-hester.md) shows how a single measurement can point away from the correct direction.

## Which inverse step lost the direction?

The [diagnostic](region_probe.py) recomputes the original two affected development inputs. The [full check](region-probe.json) verifies the same excluded positions. Of the 13 exclusions across the two originals, **12 have no member of the correct region among the five trials**. No change in weighting among those five can select the right region in those cases. The other exclusion, *s* at position 4, ranked second. Its simulated squared error with approximate neighbors was 40.924 against 40.412 for the wrong choice. Another error, position 257, stayed in the correct region and is outside this count of 13.

* The true *complication* direction ranked 114th by linear inverse similarity. Inserting that candidate alone into the conditional test gives 0.626 squared error against 22.190 for the best trial.
* The eleven excluded quotation-mark pieces ranked sixth to 21st. With the original approximate neighbors, inserting the true direction individually gives lower error than the five existing trials at just **seven of eleven** sites. At position 2 its loss was 106.776 against 97.874. Widening the trial set alone cannot make the correct option the minimum at this site with these neighbors.
* Supplying all true neighbors as a separate oracle diagnostic reduces whole-excerpt conditional squared errors to less than $3.4\times10^{-8}$ on both excerpts. This used 7.38 seconds and 975,650,816 bytes peak RSS. No true neighbor or target choice is available to a deployed fit.

The next development test should use the frozen encoder's response to a simultaneous change of several neighboring directions. It must derive any proposal from the contextual input, check its full forward error, and charge the region stream again before testing direct and coupled readers. The region exclusions and the five-trial failure remain part of the evidence.
