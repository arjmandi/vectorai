# Can an equation preserve the difference between two books?

**Training the keys with derivatives helped.** At 128 entries per head, the chosen field reduced ordinary response error from 7.30% to 6.64%. More importantly, error in the difference between *Alice* and *Oz* fell from 11.82% to 10.94%. Both comparisons also favored the field on unusually strong queries. Keeping the learned keys and fitting only the responses at the last step improved the first number further, to **6.19%**. The first experiment supports using derivatives to design a compact query function. It gives no reason by itself to integrate that function numerically at read time.

[Before the comparison](../TANGENTS.md) · [Fitting rules](../TANGENTS-FIT.md) · [Input inventory](../results/tangent_inputs.csv) · [All 5,184 validation choices](../results/tangent_rows.csv) · [Chosen readers](../results/tangent_winners.csv) · [Derivation](../THEORY.md#405-a-potential-for-attention-and-a-trajectory-for-a-stronger-query)

## What information is actually in the equation?

The original encoder reads each short passage once. Keep its final attention layer's projected keys and values for all 36,219 token positions in *Alice* and 48,546 in *Oz*. Allow the 12 heads to attend to every position of the same book. This **virtual** operation permits questions about a book after its projections have been discarded. It differs from running the original transformer on an entire novel at once. New natural-language questions still need a query encoder.

In one head the learned equation stores 128 key vectors, 128 log weights and 128 value vectors. For a supplied query $q$ its potential is

$$
\Phi(q,a)=\log\sum_i\exp(b_i+q^\top k_i/\sqrt{32}+a^\top v_i).
$$

The gradient with respect to the auxiliary vector $a$ at zero gives the 32 output coordinates. The value of the potential itself at $a=0$ gives the log mass, needed when combining books. Increasing query strength changes the strength-weighted average of the values. Its rate of change is a covariance. We trained a smaller potential both on the responses and on that rate. These labels cost extra work during writing. After fitting, all the candidate readers have the same direct calculation.

We selected a reader separately for each book and head. At both capacities, the direct family had 38 candidates, the derivative family 62 and eight more were reserved for matched diagnostics. The training sample was 1,024 random positions of *The Call of the Wild* at two strengths, 1 and 1.5. We used 512 positions of *Through the Looking-Glass* at those strengths to select readers. The two test novels supply their keys and values to the writer. No test question or answer entered the fit.

## What held up across the questions?

Every one of the 847 token queries from 72 questions was applied to **both books**. We sum squared errors over both books, tokens and heads, divide by the sum of squared reference responses and take the square root. For the second measurement we first subtract each response for *Oz* from its counterpart for *Alice* and repeat the calculation. A reader returning the same answer for both books would score 100% error on this second measure, even if its ordinary response errors looked small.

| Query and measure | Best direct | Field | Reduction in error, points | Adjusted interval |
|---|---:|---:|---:|---:|
| Ordinary, response | 7.30% | 6.64% | 0.66 | 0.59 to 0.74 |
| Ordinary, difference | 11.82% | 10.94% | 0.88 | 0.75 to 1.03 |
| Doubled, response | 18.83% | 17.00% | 1.84 | 1.68 to 1.99 |
| Doubled, difference | 23.07% | 21.34% | 1.73 | 1.54 to 1.92 |

[Four paired contrasts](../results/tangent_pairs.csv) · [Strength sweep and both-book mixtures](../results/tangent_questions.csv)

The intervals use 10,000 paired resamples of complete questions, with Bonferroni adjustment for these four comparisons. The file reports field minus direct. The table changes the sign to display error reductions. The old two-book results were known and motivated the stress test. Resampling questions cannot support uncertainty claims about unseen books.

**What improved?** All 24 selected 128-entry direct readers used the full 256-step training run followed by an output refit. All 24 selected fields used the analogous derivative training followed by response and derivative fitting. Keeping the direct keys and fitting values with the derivative loss raised ordinary error from 7.30% to 7.58%. Keeping the field keys and fitting only the outputs reduced it from 6.64% to 6.19%. Both of these checks held the key arrays and log weights fixed, with ridge chosen independently. The improvement was concentrated in learning the keys and their weights. The response-only refit on field keys also had 17.04% doubled error, close to the field's 17.00%. This particular combination was a diagnostic outside the primary contest.

**What became worse?** Ordinary log mass RMSE rose from 0.0968 to 0.1075. Combining both books with their estimated masses still lowered relative error from 6.24% to 5.69%. The field's relative velocity error was 13.90% at ordinary strength and 43.28% at double strength. At 2.5 times strength its response error reached 25.49%. A small ordinary error is a poor certificate of the entire function.

## Was there a stronger alternative?

| Reader | Positions per head | Ordinary error | Doubled error |
|---|---:|---:|---:|
| Principal-axis means | 128 | 19.14% | 44.07% |
| Same keys with learned values | 128 | 9.86% | 23.86% |
| Attention Matching, highest attention | 128 | 15.87% | 27.52% |
| Batched pursuit with fallback | 128 | 17.26% | 26.76% |
| KV-Surgeon adaptation | 128 | 13.44% | 22.99% |
| Positive, relative-mass pursuit | 128 | 11.32% | 23.64% |
| Matched derivative keys, output fit | 128 | **6.19%** | **17.04%** |
| Direct selection | 512 | 4.56% | 14.40% |
| Derivative selection | 512 | 4.38% | 13.01% |
| Matched derivative keys, output fit | 512 | 3.93% | **12.98%** |
| Earlier fit with 8,192 ordinary directions | 512 | **2.15%** | 18.93% |

The earlier reader is a strong counterexample to a universal claim. Its larger set of ordinary queries did much better on the ordinary test. The new reader improved the response farther from those examples. The [four-book replication](../RAYS.md) addresses both the extra observations and the competing uses of a fixed storage budget.

We adapted [Attention Matching](https://arxiv.org/html/2602.16284v1) and [KV-Surgeon](https://arxiv.org/html/2610.25933v1) to the same unmasked MiniLM projections, available question directions, and our coefficient format. These comparisons do not run the authors' full language-model applications. The logarithmic weight limits matter here. A bias cap of 3 limits 128 positive weights to a total of roughly 2,571 at a zero query, well below either population. Our wider relative-mass versions remove this obstacle. The 128-entry KV-Surgeon variant then improved to 12.88% at ordinary strength but deteriorated to 29.41% at double.

**A failed pursuit assumption.** In the [batched implementation](../src/tangent_remove.py), clamping unconstrained least squares produced too many negligible weights. Within the fixed allowance we had to [restore discarded positions](../results/tangent_heads.csv) for every head, 90 to 109 at 128 and 439 to 492 at 512. We therefore also included a separate [positive, regularized pursuit](../TANGENTS-PINS.md) using true nonnegative fits with no restoration. It performed much better. Neither version establishes a limit on the original pursuit algorithm.

## Can we preserve some queries exactly?

Yes. With unconstrained real-valued parameters, **at most four entries per chosen query** suffice to preserve its response, mass and their two strength derivatives. Reserve a column basis for recovering the values, preserve the remaining mass with a positive sparse sum, then solve for the value coordinates. The [proof](../THEORY.md#407-a-finite-set-of-observations-can-be-matched-exactly) also explains why this construction cannot generally retain the entire continuous function with fewer entries than distinct keys.

For 32 chosen probes we needed 110 to 127 entries per head. The [observed largest coordinate error](../results/tangent_pins_precision.csv) across the four outputs was below $3.3\times10^{-13}$ before rounding and below $7.4\times10^{-7}$ after binary32 storage. Yet ordinary question error was **30.28%**, rising to **117.20%** at double strength. The fitted values reached 218 in magnitude versus less than six in the originals. Using the remaining free dimensions to fit more directions without breaking the equalities improved the two errors to 12.96% and 47.11%. Releasing the output equalities and retaining the same weights and keys improved them to 9.03% and 20.82%. This is a practical cost of demanding perfect recall at a few known points.

[Support, conditioning and work](../results/tangent_pins.csv) · [All calibration alternatives](../results/tangent_pins_candidates.csv) · [Coefficient sizes and extremes](../results/tangent_inventory.csv)

## How much information did the equation save?

The 128-entry reader takes 399,360 coefficient bytes per book across the 12 heads. The original binary16 keys and values occupied 55,632,384 and 74,566,656 bytes. This is a **139× and 187×** reduction in this particular stored operation. It excludes text, shared parameters, source addresses, calibration and query encoding. The 512-entry alternative requires 1,597,440 coefficient bytes. The [complete candidate searches](../results/tangent_timing.csv) for the smaller allowance took 49.58 seconds on *Alice* and 60.87 on *Oz*, on one CPU thread with other jobs present. The larger searches took 127.81 and 162.64 seconds. These include the discarded choices. Additional experiments with finite exact calibration and positive pursuit took their own 151.43 and 195.03 seconds.

## Did the equation help locate the right passage?

**Only three of the 72 questions** had a marked source among the first three passages of the 128-entry field. The full virtual attention computation found four. Pooling the encoder's original hidden states found **42**, using the same address list, averaging and cosine search. The 512-entry field recovered all three source addresses of the full reader as an unordered set on 63 questions, including many on which the full reader was wrong.

| Reader | Token error on *Alice* | Token error on *Oz* | Same three as full reader | Any marked source in three |
|---|---:|---:|---:|---:|
| Full virtual attention | 0 | 0 | 72 | 4 |
| Direct, 128 | 7.46% | 6.58% | 55 | 3 |
| Field, 128 | 7.00% | 6.26% | 58 | 3 |
| Field keys, output fit, 128 | 6.47% | 5.68% | 57 | 3 |
| Field, 512 | 4.87% | 4.12% | 63 | 4 |
| Earlier fit, 512 | 2.46% | 2.04% | 65 | 4 |
| Original hidden states | — | — | 0 | 42 |

[All 84,765 token positions](../results/tangent_novel.csv) · [Stable rankings and centering check](../results/tangent_retrieval.csv)

This diagnostic uses each passage's mean response to its own token queries and the corresponding mean of the question rows. Ranking the two means by cosine is a specific choice. The test says that reproducing the teacher under **this** rule cannot fix its weak citation behavior. It does not show that no decoder could use the equation. Even an exact query function leaves the ordering of its key-value pairs unobservable under a joint permutation.

## How far does numerical resolution help?

We integrated the equation of the selected 128-entry field on every token query of both books, or 20,328 head-level calculations per strength. Its unnormalized weights satisfy a diagonal linear differential equation. With equal steps the fourth-order Runge–Kutta solution can be computed by powering one polynomial. One step can severely distort the probabilities. The analytic formula, direct softmax, is available throughout.

| Equal steps | Ordinary, solver error | Ordinary, source error | Doubled, solver error | Doubled, source error |
|---:|---:|---:|---:|---:|
| 1 | 174.86% | 174.66% | 133.48% | 132.38% |
| 4 | 6.29% | 9.06% | 159.30% | 158.02% |
| 8 | 0.0894% | 6.63% | 2.03% | 17.12% |
| 16 | 0.0042% | 6.64% | 0.0130% | 17.00% |
| 32 | 0.00023% | 6.64% | 0.00069% | 17.00% |
| 256 | below 0.000001% | 6.64% | below 0.000001% | 17.00% |
| Direct | 0 | 6.64% | 0 | 17.00% |

[Resolution measurements](../results/tangent_resolution.csv) · [Proof of the adaptive bound](../THEORY.md#410-a-stopping-test-for-numerical-resolution-using-the-computed-probabilities) · [Implementation](../src/tangent_grid.py)

Solver error compares to the exact calculation on the compact coefficients. Source error compares to the full book's original attention. At ordinary strength eight steps happened to offset a little model error. By 32 steps the solver almost disappeared as a source of error. Increasing the grid all the way to 256 added no meaningful accuracy against the source.

**Adaptation had a price.** A bound on probability error let the solver stop at different resolutions for different queries. For a total variation tolerance of 0.001 it stopped at 8.17 steps on average for ordinary queries and 13.63 for doubled queries. The largest observed discrepancy was below 0.00075 in each case, with no fallbacks. Generating every attempted grid took 5.98 and 8.82 repeated squarings per row respectively. A fixed 16-step calculation needed four, and its upper bound stayed below 0.001 on both panels. The extra control was useful for certifying the decision. It did not save arithmetic against this good fixed choice.

## What did a second read cost?

We supplied 10,000 distinct **token query vectors** from each book to each of 40 readers. These queries come from the novels themselves. They differ from the 847 tokens of the 72 questions above. All 12 heads produce a fresh output. No passage retrieval, natural-language question encoding or answer generation is included. This is a timing comparison for one operation, starting with original key and value arrays available.

| Representation | *Alice* ready | *Oz* ready | *Alice* with fit | *Oz* with fit | Error on *Alice* | Error on *Oz* |
|---|---:|---:|---:|---:|---:|---:|
| Original projection arrays | 6.238 s | 8.605 s | 6.26 s | 8.62 s | 0 | 0 |
| Direct fit, 128 | 0.0317 s | 0.0332 s | 49.61 s | 60.90 s | 7.42% | 6.58% |
| Derivative fit, 128 | 0.0316 s | 0.0316 s | 49.61 s | 60.90 s | **6.97%** | **6.27%** |
| Same coefficients, 32 numerical steps | 0.0451 s | 0.0451 s | 49.62 s | 60.91 s | 6.97% | 6.27% |
| Derivative fit, 512 | 0.0966 s | 0.0961 s | 127.91 s | 162.74 s | 4.85% | 4.11% |

Once prepared, the 128-entry derivative reader evaluated the 10,000 positions **197×** as fast as the original arrays for *Alice* and **272×** for *Oz*. Direct fits had nearly the same speed. Both use a small attention calculation. The independently timed 32-step solver added about 43% to the derivative reader's batched time. For one position at a time the corresponding median was 97.7 versus 24.3 microseconds on *Alice* and 95.3 versus 25.4 on *Oz*.

**Would writing the book have paid for itself?** Charging each compact reader the entire recorded capacity search, including discarded fits, favors the original at 10,000 positions. Linear extrapolation from batched rates predicts a crossover at **79,855** positions for *Alice* and **70,972** for *Oz* for the 128-entry derivative reader. At 512 the thresholds rise to 208,096 and 191,122. Model selection was measured separately under other load. A single chosen fit could cost less. The [full run](../results/tangent_clock.csv) used one numerical thread and blocks of 256. [Short batches](../results/tangent_blocks.csv) used seven rotations. These are operation counts for deciding whether to reuse the book, with no evidence of equal answer quality from the compressed coefficients alone. [Measurement plan](../TANGENTS-READ.md)
