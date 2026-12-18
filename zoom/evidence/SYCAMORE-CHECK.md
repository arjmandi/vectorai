# Can we grow a quotation beyond what the model saw?

**Yes, as a source operation.** In the 24 fitting books the measured excerpts contain 487 of the 720 required quotations. With the answer key, growing a single proposed interval from an observed region into the same underlying passage permits 539 complete quotations at 224 words. Whether a reader can choose the right extension is a different question.

[Design](../SYCAMORE.md) · [Census plan](../SYCAMORE-CHECK.md) · [Books](../results/sycamore_supply.csv) · [Arithmetic](../results/sycamore_probe.csv)

## How much information is available?

Of 720 requests, 583 have an exact match somewhere. The eight sampled neighborhoods include 520 beginnings and 497 last words. On 488 requests both occur, including one where a gap removes intervening words. Of the 583 matches, 505 start at a recognized sentence boundary and 444 finish at one. Only 396 do both. The median match length is 32 words. The 137 missing cases count as failures.

The punctuation proposals are contiguous intervals of the original passage, addressed by the block that contains their midpoint. They can extend beyond the model input. The table counts a request when a **single** such candidate contains the required target after closing all touched cue-bearing sentences and fits the limit. The answer key chooses the candidate. A display can also join touching candidates and recover a phrase that no one candidate covers.

| Permitted choice | 48 words | 112 words | 224 words |
|---|---:|---:|---:|
| Exact target with cue protection anywhere | 426 | 565 | 582 |
| Proposal in any of the 32 retrieved blocks | 401 | 538 | 561 |
| Proposal in the actual midpoint block among the 32 | 400 | 530 | 547 |
| Proposal in any of the eight observed blocks | 378 | 512 | 539 |

Only 505 matching midpoints were in the eight observed blocks. A neighboring block can extend into the target even when it misses the midpoint. This is a reason to compare the cost of requiring the midpoint against the cost of allowing more candidates. The 539 and 487 counts concern different operations. Subtracting them does not establish a measured gain for a reader.

## Can we train on every placement?

[Sections 991 and 992](../THEORY.md#991-learn-a-nonnegative-measure-through-complete-inclusion) derive the complete-inclusion field and its adjoint. A numerical offset used only in the logarithm would bias the fitted optimum. The [preflight correction](../SYCAMORE-CHECK.md) moved the offset to both sides before training. The corrected calculation passed synthetic, rare-event and finite-difference tests.

On one question in each fitting book, at three widths, the [independent calculation](../experiments/sycamore_check.py) compared every placement to summing over changes in the indicator of coverage. There were 26,094 positions in the direct scan and 2,077 compressed coordinates including sentinels. Both implementations processed the candidate intervals as well. The maximum absolute discrepancies were $8.66\times10^{-15}$ in the score and $2.22\times10^{-12}$ in the probability derivative. The maximum absolute discrepancy along a logit perturbation against finite differences was below $1.35\times10^{-10}$. No speed or quality comparison follows from this arithmetic check.
