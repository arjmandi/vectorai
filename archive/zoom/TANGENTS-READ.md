# Can we choose numerical resolution without rereading the book?

[Study](TANGENTS.md) · [Fitting](TANGENTS-FIT.md) · [Exact calibration](TANGENTS-PINS.md)

**15 December, after the two fitting pilots, before evaluating the new fits on question or novel queries.** Keep the main paired comparison unchanged. Two additional checks distinguish reading a compact equation faster from predicting a full reader better. All cost comparisons are local measurements for a virtual last-layer operation. A question encoder and a decoder from answers to language are separate costs.

## Solve the same equation at changing resolution

The probability trajectory has an equivalent linear system of unnormalized weights. Subtract the largest query logit from each logit, and start with the positive multiplicities. Apply classical fourth-order Runge–Kutta over the interval from zero to one. Use equal step counts 1, 2, 4, …, 256. Evaluate powers of the one-step map by repeated squaring. Normalize at the end. Use binary64 in the numerical study.

For each query position and head also choose the first of these grids to bound total variation error by 0.01, 0.001, 0.0001 or 0.00001 under the analytic remainder calculation. If none qualifies, use direct evaluation and report it. Record the actual discrepancy to exact evaluation of the same coefficients, the original-source error, the error bound, step counts, work for successive trials and the mean cost in squarings. Test the selected 128-entry field of each novel at the natural and doubled strength of **all** question vectors. This tests solver precision. Our test of known sources continues to use the original single strength, pooling and citation metric. No result here can certify that a finer grid reveals a semantic detail or guarantees a correct citation.

## Time the service on supplied queries

Use one CPU thread. Start from the original projection arrays for the 12 heads of the supplied book, with no neural encoding of a new source included on either side. Use standard binary32 PyTorch scaled dot product attention for all direct reads, with no attention mask on the source, broadcast log weights for the compact readers and no causal mask. The finite interpolation controls may have unequal lengths for different heads. For their timings pad to the largest head with a log weight of negative infinity and charge that memory. Time the 128-entry field using the same fixed numerical update at 32 steps as a separate arm.

Choose 10,000 distinct supplied input vectors without replacement from each novel's natural queries, using seed 5199 for Alice and 5200 for Oz. Keep the same rows and order for all readers on that book. Include the whole 12-head output and its return as a contiguous matrix. Time warmed inputs of sizes one, 16 and 256 with seven rotations, and process the full 10,000 positions in blocks of 256 for each reader. Validate each service against the mathematical formula on a separate small sample of these same rows. Report time with and without parameter conversion, and storage of source and compact coefficients separately.

The compiler times reflect the actual searches on this machine with other jobs present. Include a conservative comparison charging the complete original capacity search, including discarded fits, to each selected reader. Report the first integer number of requests that would amortize that search if steady per-row read costs and the observed writing costs persist. Negative or zero savings do not imply a finite crossover. Distinct supplied queries still differ from 10,000 independent natural-language questions with answers and sources. Reusing the whole calculation for unchanged queries is excluded.
