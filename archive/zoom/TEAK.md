# Can rectangular batches alone reach half the arithmetic?

[Earlier schedule](SEQUOIA.md) · [Stage cost](THEORY.md#910-paying-for-two-widths-at-a-time)

A grouping of 32 items with widths aligned to eight used 50.11% of the original full reader's arithmetic on the second group. The first lower bound left room for a different grouping to squeeze just under 50%. The compact implementation changes the operation and already passes the arithmetic test. Can we resolve the rectangular question itself?

Fix the exact same 2,048 input pairs, the influence selector with diffusion, the seven-sixteenths passage rate and both final transmissions. The earlier order, the two separate stage widths and arithmetic ledger stay fixed. For each stage one rectangular group has exactly 32 items. Only its two maxima matter. Allow arbitrary grouping between stages with no extra charge in the arithmetic objective. Compare against half the full reader's own minimum charge at that alignment and group size. The second group is primary. Repeat on the first group. Also test the compact-row alternative separately.

Construct a stronger lower bound from the count of requests that can only fit into a given set of rectangles. Check its validity, supply a separation algorithm for this family and verify it on small cases by enumeration. If the bound matches a concrete partition, supply the grouping and a certificate that another calculation can check without trusting optimization software. If only bounds on the optimum are available, report those and indicate whether they settle the question. No inference-time speed claim is possible from this calculation.
