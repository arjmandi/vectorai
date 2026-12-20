# Can a different endpoint recover split words?

**One part of the failure was a retained prior. The rest of the high-rate errors disappeared under an exact direct constraint.** At 512 bytes, seven readers including the field and the single update recover 6,400/6,400 first choices. At 448 bytes the field still misreads denials. These are development results on the same five excerpts and their four independently written orders, before the final contextual lift.

[Pilot](string-pilot.json) · [Readouts](string-dev.csv) · [Paired uncertainty](string-dev-comparisons.csv) · [All 1,760 observations](string-dev.json) · [Writer and starting error](front.md)

## Two separate predictions

The [earlier trace](front-trace.json) showed that a positive suggestion could leave the evolving probability on the wrong side of a tie. For a law $\dot q=R(q)-q$ of depth $T$, the exponentially weighted forcing average is $(q(T)-e^{-T}q(0))/(1-e^{-T})$. In a discrete update use the coefficient actually retained. For exponential mixing with fixed depth increments the product is $e^{-T}$. In the uniform-phase cascade the factors telescope to the same value. For classical RK4 with $n=8$ and $h=T/n=3/8$ the retained coefficient is
$$
\rho=\left(1-h+h^2/2-h^3/6+h^4/24\right)^n .
$$
To see this, treat the four evaluated target distributions as fixed in the final expansion of a step. Their coefficients are $h(1/6-h/6+h^2/12-h^3/24)$, $h(1/3-h/6+h^2/12)$, $h(1/3-h/6)$ and $h/6$. They are nonnegative at this step size and sum to one minus the single-step retention. The weighted average is therefore a probability vector in exact arithmetic. The [implementation](string_wire.py) checks stochasticity and only clips within numerical tolerance. There is no explicit initialization term to subtract for full replacements. [Tests](test_string_wire.py) verify the coefficient and an example where a hard decision changes.

On the one previously diagnosed 512-byte record the average recovered exactly the expected one of four wrong pieces. The field rose from 316 to 317 correct. The eight-stage direct cascade made the same change. One direct update already had 317. The other three misses insert a hyphen before an orphaned UTF-8 continuation. This led to a separate prediction.

## A public path constraint

The [eight-state machine](text_constraint.py) gives each public byte piece a partial transition. Its states count pending continuations and restrict the second byte after E0, ED, F0 and F4. Either edge of a cropped excerpt may lie inside a character. A path is admissible if some valid start state reaches a valid end state without an illegal interior transition. This is weaker than demanding a complete UTF-8 file. A covered string can still be factually wrong.

For each state retain the maximum sum of log scores among prefixes reaching it. Since future feasibility depends only on the current state, a lower-scoring prefix cannot improve any continuation. This proves the dynamic program is exact for this additive criterion. Ties use fixed public order. A valid rowwise maximum can be returned immediately. The log floor is $10^{-30}$ and illegal transitions are excluded. If no path exists the code records failure and returns the unconstrained choices. [Tests](test_text_constraint.py) compare with strict decoding, clipped boundaries and exhaustive small paths. The table occupies 402,120 shared bytes derived from the tokenizer. It is the same for all sources.

For the pilot, even the positionwise prior rose from 316 to 320 under this rule. The [complete screen](string_screen.py) charges one of 44 method and readout choices in the existing header. No body bits change and there is no location list. It shares computations across the four endpoint variants of a fixed method. The pilot also independently decoded all 16 pilot packets through the record-only interface and checked equality. The complete screen is a diagnostic within the evaluator process.

## Full development comparison

| B per version | Field endpoint | Field pieces | Best direct pieces | Paired field gain in points, 95% | Simultaneous 95% |
|---|---|---:|---:|---:|---:|
| 448 | Original | 5,705 | 5,762 | −0.891 [−2.016, −0.250] | [−2.594, −0.156] |
| 448 | Average | 5,705 | 5,762 | −0.891 [−2.031, −0.219] | [−2.594, −0.188] |
| 448 | Valid | 5,705 | 5,768 | −0.984 [−2.188, −0.250] | [−2.781, −0.156] |
| 448 | Both | 5,705 | 5,768 | −0.984 [−2.219, −0.219] | [−2.781, −0.188] |
| 512 | Original | 6,384 | 6,388 | −0.063 [−0.188, 0] | [−0.250, 0] |
| 512 | Average | 6,388 | 6,388 | 0 [0, 0] | [0, 0] |
| 512 | Valid or both | 6,400 | 6,400 | 0 [0, 0] | [0, 0] |

One direct update attains all the listed direct scores. Each denominator is 6,400. The [source-level comparison](scope_stage.py) recomputes the strongest of ten direct scores in each of 10,000 paired draws of the five sources. Seed 198805 and 32-way simultaneous limits cover the four endpoints, two caps and four metrics. These intervals describe a small, selected sample.

At 448 bytes the path constraint removes invalid interior byte sequences on all eight affected versions without moving the total field piece count. Both supports survive in 15/20 field reads versus 20/20 for direct count propagation, a −25 point difference [−55, 0], simultaneous [−70, 0]. Removing the initial mass reduces this field count to 14. The example “are not film-safe” can still become “are easy film-safe”. The mechanism that repairs a broken quote cannot distinguish those two valid strings.

With validity alone the 20 conditional reads took 5.54 versus 2.02 seconds at 448 bytes and 5.99 versus 2.50 seconds at 512, field then single. Peak process RSS was 799,391,744 bytes. These include the common observation parser, posterior and endpoint rule. The [checked writer](front.md) took 25.70 and 26.65 seconds. No shared fitting changed. Neither this diagnostic nor the saturated result establishes a speed or compression advantage for evolution.
