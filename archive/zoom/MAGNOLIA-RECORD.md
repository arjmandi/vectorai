# Record a likelihood field without the source words

[Model and objective](MAGNOLIA.md) · [Measured quadrature](results/magnolia_integrals.csv) · [Independent check](results/magnolia_probe.csv)

Eight Gauss–Legendre exposures were the first checked rule with both unchanged highest signed word and zero word sign disagreements against the 64-point calculation across all 24 initial fitting examples. Its mean absolute discrepancy from the total log probability difference was 0.00905 nats per target token. The check is small. This is a practical choice, not a promised tolerance. Use eight on all reads. Report the full residual distribution. Keep the end point as a measured derivative and as the source of the conventional features. Obtain the no-memory probability independently. Do not recover it from the integral.

Use every input in the [frozen inventory](results/magnolia_inputs.csv). No word is dropped or shared. Count unknown symbols, including repetitions of a question over its eight sources. Limit temporary storage. Keep per layer and head, with the following features summed over a whitespace word's subword keys.

1. Direct signals use mean attention across live question receivers and the largest attention over those receivers. Include a 32-coordinate fixed signed projection of the encoder representation and the entire per-target log probability vector. These remain available to the direct comparison.
2. At full exposure, retain signed derivative and the sum of absolute contributions by receiver before cancellation. 
3. For the integrated representation, keep the signed key and signed value contributions separately, plus integrated absolute response across receivers. Cancellation between different layers, heads or positions can hide a strong reaction. Record the signed sum across **all** rows including prompt and end symbol to check completeness.

Store the word table in binary16 after aggregation and record the rounding discrepancy. Keep likelihoods in binary32. Use the same observed question at every resolution. Check within each batch that blocked keys have zero weight and derivative, the memory derivative matches the sum over edges, sign-independent terms are nonnegative and all terms are finite. Keep all books, cases and missing references. No selection on held-out outcomes.
