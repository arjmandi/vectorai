# How to fit a compact address function

[Question and tests](COMPASS.md) · [Reader to be compressed](BEARINGS.md)

**15 December, before the first fit.** We checked token counts and the space left at a fixed budget after zlib compression of the normalized 16-bit WordPieces. The other procedure is still constructing the full four-book rankings. No results of the four-book address comparison are available yet. Do not select any of the following options using a question from the four books.

## What readers share

Normalize each original V row to unit length across all 384 coordinates. Treat truly zero vectors as zero. For each token type in *Wild* and *Glass* estimate its mean unit V. For a type with few or no examples, fit a regression from the unit input word vector to this mean. Center both tables and solve ridge with unit penalty, giving identical weight to every observed type. Combine the observed sum and one copy of the regression estimate, then normalize the result. Store this dictionary in binary16. It contains every vocabulary row including unused types. Charge the whole dictionary as shared storage even for a four-book workload. Derive a common orthogonal basis by diagonalizing the uncentered second moment of unit V in *Wild*. Scale each principal coordinate in the query by its root mean square, with a floor of $10^{-4}$. Store the resulting analysis and synthesis transforms in binary32. Use deterministic signs with the largest coordinate positive. The basis and table are fit once. Observe the input encoder separately.

Obtain 2,048 fitting directions from *Wild* and 512 selection directions from *Glass*, using prefixes of independent random permutations of positions with seeds 41164 and 41165. The training probe count exceeds every possible fitted dimension. The shared type table uses both books. The selection rows are unused in per-title regression. Use the same strength for probes and reads, with unit directions, without applying question weights to the probes. The 72 question responses of *Alice* and *Oz* are available only for diagnosing the pipeline. Fix all candidate families now, making no further global choices on these questions.

## What each volume pays for

Permit at most 399,360 bytes per record. Include a header with a version, dimensions, score type and digests of the shared and variable data, plus a bounded description of the layout. Store each passage index implicitly by its position, in full source order. The lexical format also stores the compressed token IDs in order, and the length of every paragraph as an unsigned 16-bit number. It reconstructs inverse document frequencies from those IDs. A pure vector format instead stores compressed 16-bit document frequencies over the whole vocabulary. No title-specific parameter or codebook lives outside the record. The original source word stream and the shared question encoder are separate costs for all readers.

Each record may also store one slope weight and a bias per passage, both binary16. Reserve one binary16 quantization scale per row. At 2, 4, 8 and 16 bits choose the largest coordinate count that fits, in whole groups of eight up to 384, separately for the pure and lexical formats. For 16 bits store floating point coefficients. Otherwise rotate the retained coefficients by an orthogonal cosine transform after deterministic signs to distribute large coordinates. Fit a separate scale per row with symmetric uniformly spaced levels and nearest rounding, with one refinement by least squares or more. Record which representation won and the exact byte count. Also evaluate lexical-only readers and the actual unrounded functions.

## Fixed fitting menu

In the chosen coordinates let $X$ be the matrix of standardized training projections, with a constant column, and $y$ the vector of reference log-mean-exponential scores for one passage. All means and maxima over tokens use the same normalized vectors. Define $l$ separately using type average, maximum and finite strength. Fit corrections by

$$
\min_{c,\lambda}\ \frac{\|y-Xc-\lambda l\|^2}{2048}
+\rho\|c\|^2+10^{-5}(\lambda-1)^2 .
$$

Penalize the intercept too. Try $\rho$ equal to 0.001 and 0.05. Use fixed $\lambda=0$ in the pure vector fit. With each lexical version include $\lambda=1$ and the optimum on $[0,2]$. At every precision include the pure vector initial slope and the analytic finite-strength slope match, both without a bias. For the latter also try the ratio of the two within-passage mean squared centered vector norms as the coefficient of the lexical term, clipped to $[0,2]$. Take one when the denominator vanishes. Use $z_g=\bar v_g-\lambda_g\bar m_g$. The match of the average second moment holds before projection only where the ratio does not clip and the reference variance is attainable. Independently include each lexical reader with no fitted correction.

For each of three groups separately choose the lowest **centered error plus half the loss of top-eight overlap** on the 512 selection directions, using the deployed precision. Break ties in alphabetical order of the stored candidate names. The groups are pure vectors, mean or maximum with optional correction, and the finite-strength lexical statistic with a correction. For a diagnostic, group the two slope constructions separately and record their best quantization. No access to questions for the four-volume evaluation of this study before freezing every selection. Bound tests separately from the other ongoing experiments, which can read the original questions to produce their own previously specified measurements.

## Reporting rules

The [six comparisons](COMPASS.md) use the actual serialized records after loading. Keep source-specific fits and question scores private. Report agreement with a binary16-source reference evaluated in wide arithmetic, plus the number of discrepancies with the earlier blockwise float32 addresses. The main teacher uses the score formula here. At read time evaluate the finite-strength lexical term from a table of weights indexed by token code, with no source-token projections. Use explicit comparisons with a dense expansion on small arrays. Read the full teacher on every question. Reusing its scores as input to a deployed reader is prohibited. Include work beyond the final retained fit, any probes and encoding of the book, and construction of the shared table. A separate service test is required to compare throughput.
