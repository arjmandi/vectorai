# Can a denser field compensate for a smaller set of possible answers?

[Problem](SEAM.md) · [Derivation](THEORY.md#583-a-memory-where-the-last-omitted-location-matters)

Use three independent checks.

1. With one scalar response, outside values in $[-1,1]$ and a replacement mass four times too large, compare preserving the initial response 1 with the robust displacement and the response minimizing average squared error under a uniform external fraction. Round the two alternative responses once to six decimal places and report rational brackets for their worst errors. Check a vector example too. Give both the risk for uniformly distributed external shares with mean-zero unit-variance outside values and the actual risk if the user never adds a word.
2. Build small numerical fields of 4, 16, 64 and 128 addresses, one probe per address. The special address receives .99 plus its uniform share of the remaining .01. Try one, one fourth, one half, all but one, and all addresses, deduplicating. Optimize the greatest mixture-weight error over all outside strengths using a linear program. Compare with the exact formula. Then discard the restriction to original keys and build the unrestricted solution from scratch. Verify the logits, normalizing masses and Euclidean errors. Explicitly record the size of the replacement values.
3. For $n=2^{10},2^{20},2^{30}$, compute the **analytic bounds only** for these same fractions and for the minimum number of addresses needed to reach a worst error of .01. These are large examples of a mathematical family. Do not describe those matrices as physically created or timed.
