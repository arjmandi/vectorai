# Can we afford to inspect the long tail?

**16 December 2026 in Berlin.** [Original panel](ROLES.md) · [Earlier review](INFLUENCE.md) · [Changing the value of a decision](evidence/BIDS.md)

In [the 64-review experiment](results/influence_test_outcomes.csv) almost none of the delivered evidence came from paragraphs without a paid second opinion. In the [diagnostic predictions](results/influence_test_forecasts.csv) the uninspected group still contains about 0.38 relevant paragraphs per question. If the second reader can recognize those missing sources, a purchase outside the first 64 might change the display. This is a new empirical question. The earlier evaluation used the same novels, and there is no new blind test set here.

## Collect responses before deciding which to use

Keep the same 512 first-stage nominees and the same frozen winner-trained model. Use **only** the raw question, the requested title's document tape and the exact binary16 GPU reader used in the previous experiment. The first 96 observations are already present and will be preserved exactly for matched comparisons. Score every remaining question and candidate pair once with the same service in groups of up to 32 questions and physical batches of up to 32 pairs sorted by input length. Record actual unpadded and padded purchases. Check the pairing against independent tokenization on a sample of each physical group of requests and record overlap with the earlier results by reprocessing the first 16 reviews of the first arriving question in each group separately. This repeated audit work is additional to the 512-way outcome.

The private score ledgers are numerical traces, unavailable to the first reader. They are collected before the purchase algorithms so that alternative decisions at the same prices can be measured. A policy must have an explicit boundary at which observations for addresses it did not inspect are inaccessible. Test that changing hidden scores leaves the request unchanged. Do not equate trace simulations with speedups. Keep the 1,024-word single view and four nested sizes, 19-work groups, and full eligibility and omission accounting of [the preceding study](INFLUENCE-FIT.md).

Before training any updated scores on the eight development titles or grading any new decisions define these comparisons.

1. Does a model trained to interpret a rare strong score among hundreds of weak competitors recover more sources than a model trained only on the prefix? Compare to the previous 64 and 96 choices.
2. Holding that interpretation fixed, how close can an inexpensive prediction of a passage's influence come to the full 512-observation display? Include fixed rank, cost-aware rank and adaptive purchase controls with matching allowances. Measure changes in complete evidence, especially the 480 four-source requests, and in coverage.
3. How much improvement can be attributed to an equation that couples observations? A fitted score and a strong simple alternative receiving the same responses are necessary. Check both decision quality and the extra work of the coupling itself.

Keep model fitting within the development titles with paired held-out editions, then refit. Never use final test labels to determine a threshold or a purchase. Freeze final decisions before opening any new test grades. A credible service claim requires measured end-to-end response and book construction costs, the one-point quality tolerance on both measures versus contextual 96 and a twofold reduction against the best qualifying control.
