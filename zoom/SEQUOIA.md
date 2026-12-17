# Can we recover the arithmetic lost to padding?

[Last transmissions](POPLAR.md) · [Earlier grouping proof](THEORY.md#577-optimal-execution-groups-for-unequal-lengths)

At seven sixteenths of passage work, updating fewer words and sending a last message at each transition used 48.53% of the original full reader's dense multiply-adds. Rounding each group of 32 to its widest request, then to the next multiple of eight, raised this to 61.72%. That is too large to ignore.

## Fixed computation

Use the original 1,024 development requests in each of two groups, giving 2,048 passage pairs per group. Preserve the selected original positions and the two transmissions. Use the influence forecast with diffusion at all six earlier fractions. No answer or reference labels are required. The unit of information here is a row of the reader at a particular layer. Let $n,h,k$ denote the actual input, early and late position counts, including the question and all special symbols. These form a decreasing sequence within each pair. The order across pairs need not be the same at different depths.

## Schedules

- Reuse the earlier grouping by input length with a single order throughout the network.
- Permit a single regrouping after layer six, with separate early and late orders. Compare simple deterministic sort orders as well as a local exchange rule. Include lower bounds that hold over *all* rectangular groupings, including ones we do not try.
- Permit dense projections and feedforward computations on the actual rows, with only attention products rounded to the rectangular shapes. Keep account of the costs of both transition layers, including projected keys at words that depart. Include an ideal unpadded control. Treat data movement, temporary storage and time separately.
- Vary group cardinality over 4, 8, 16, 32, 64 and 128. Vary width alignment over 1, 8 and 16. Compare to the full input under the corresponding alignment, cardinality and dense-row convention. Also report the ideal full cost to avoid an artificially expensive denominator.

## Verification and threshold

The primary setting uses seven sixteenths on the second group at cardinality 32 and alignment eight. Test whether a concrete schedule reaches half the arithmetic of the corresponding full reader. Report the comparison to unpadded full reading regardless of the result. Prove the lower bounds, check them against exhaustive small partitions, reconstruct the earlier costs exactly and verify that no required pair changes. Keep each group size fixed and divisible into the study size. Every recorded search setting is a diagnostic on these same requests. A schedule needs actual device timing, preparation costs and an accuracy comparison to support any service claim. A numerical operation count is an intermediate result.
