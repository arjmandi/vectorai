# Can we save the cost of proposals we discard?

**The predictor avoided 11,398 proposals at the price of 502 more full reads.** At the stated price of 5% of a full read per proposal, the net saving is just 67.9 full-read equivalents across 30,000 questions before extra overhead. Four lower quality estimates passed on this pooled sample. The price advantage over the earlier adaptive method is uncertain. We can prove that this intervention alone cannot reach one read per question.

[Design](../PLEDGE.md) · [Decision model](../THEORY.md#724-how-valuable-can-one-preliminary-answer-be) · [Unchanged reader](DIVIDEND.md) · [Fit](../results/pledge_fit.csv) · [Rebuild](../REPRODUCE.md)

## A decision before the first answer

The earlier rule first checked for a strong reason to buy full evaluations elsewhere. If the remaining opportunity was uncertain, it asked the [small field model](FEATHER.md) to quote one paragraph. It often discarded that answer and switched to full reading. This study asks which of those requests can go straight to full reading. All subsequent decisions are fixed. We issued requests separately for 27 policies on six panels and verified their receipts before grading replies.

For opening price $\lambda$ and realized decision score $R$, the primary model forecasts the average of $\max(0,1-R/\lambda)$ before requesting a quotation. A second model predicts the probability of avoiding full reading. We trained each on 9,792 examples using the previous policy's behavior as supervision. Both use 81 observable features and 192 trees. Their inputs include earlier model predictions fitted on this tuning set. On the separate 3,072 design requests the first forecast had mean square error 0.0090 against 0.0153 for using the older quotation and 0.0430 for the best constant in hindsight. The probability model's error was 0.0509 against 0.1703 for a constant.

[First-stage forecasts](../results/pledge_calibration.csv) · [Design performance](../results/pledge_design.csv) · [Receipts](../results/pledge_actions.csv)

## How much remains after charging for proposals?

Use the original 30,000 questions. In the last column a proposal is assumed to cost 0.05 full reads. This is a cost model. It excludes any difference in other work. The exact fixed minimum for four quality constraints on the sample means was 2.2704 full reads, as in the previous comparison. The following alternatives are all adaptive.

| Decision | New proposals | Full reads | Word F1 | Modeled cost per question |
|---|---:|---:|---:|---:|
| [Earlier adaptive reader](RESCUE.md) | 0 | 32,275 | 84.94 | 1.07583 |
| Always buy once, then adapt | 0 | 37,838 | 85.55 | 1.26127 |
| [Unchanged opening](DIVIDEND.md) | 19,542 | 31,273 | 84.83 | 1.07500 |
| Certified skips only | 19,517 | 31,273 | 84.83 | 1.07496 |
| **Primary, predicted surplus above 5%** | **8,144** | **31,775** | **84.92** | **1.07274** |
| Probability, same number of proposals | 8,144 | 31,745 | 84.92 | 1.07174 |
| Direct old estimate, same number of proposals | 8,144 | 32,799 | 85.09 | 1.10687 |
| Probability above 5% | 11,845 | 31,354 | 84.85 | 1.06488 |
| Hindsight minimum in this class | 6,562 | 31,273 | 84.83 | 1.05337 |

The main rule sent 500 of the previous 6,562 unpaid replies to the paid reader. Two of the additional reads came after the first. Of its 8,144 proposals, 2,082 were discarded. Compared with the unchanged rule, answer F1 **gained 0.090 points [0.060, 0.122]**. Compared with the earlier adaptive reader, it changed by −0.024 [−0.103, 0.052]. The reference for the four quality tests is full reading at all eight locations.

For the main rule to lower cost against both references at once, each proposal must cost between **4.40% and 6.14%** of one full read under equal overhead. Below the first price, asking more often saves more. Above the second price, the added model costs too much. At the modeled 5% price the primary saved 0.00226 [0.00050, 0.00404] per question relative to the unchanged opening and 0.00309 [−0.00057, 0.00681] relative to the earlier adaptive reader.

Predicting just the probability of stopping at the same 5% threshold gave larger savings of 0.01013 [0.00934, 0.01093] and 0.01096 [0.00714, 0.01468]. It sent only 81 more requests to the full reader. This is a secondary comparison on previously examined questions. The intervals use 10,000 paired article resamples without adjustment for looking at several alternatives. Neither the favorable price assumption nor an elapsed time advantage is established by this experiment. Applying the primary forecast in isolation took about 27 milliseconds in total over 30,000 precomputed inputs. The underlying models, feature preparation and scheduling cost extra.

[Counts and accuracy](../results/pledge_summary.csv) · [All prices](../results/pledge_costs.csv) · [Changes and break-even prices](../results/pledge_effects.csv) · [Paired changes](../results/pledge_paired.csv)

## Two useful limits

A policy that can only skip a proposal and start the same paid search **cannot spend fewer full reads** than the earlier rule. No paid reply can become unpaid. With full knowledge of which proposals the old rule will keep, request precisely those 6,562 proposals and save the other 12,980. This is optimal at all proposal prices from zero to one full read. Even then the mean full work remains 1.0424. A policy below one has to change the decision to accept an answer, the paid search or the evidence available.

We also [bounded every compatible leaf](../THEORY.md#726-certifying-the-purchase-before-running-the-quotation-network) of the previous score predictors without seeing the new reply. This saved only **25 of 19,542 calls**. It preserved every full evaluation, order and answer. The independent extrema are conservative and many are mutually incompatible. Computing this bound alone took 0.172 seconds on the original pool. The [checks on all six panels](../results/pledge_bounds.csv) verified every numerical bound on the realized observations.

## What about other questions?

On the original pool the primary rule's four lower estimates were −0.81 points for answer F1, −0.09 for source, +2.86 on late retrieval and +0.35 on low locator. The 99th percentile for work was 1.1091. The advantage over fixed mixtures at equal full-read count was **+0.75 F1 points [0.49, 1.00]**. Only the second of the three original blocks passed all four lower quality tests separately.

On SQuAD development, the rule used 1.1877 full reads and 2,759 proposals on 10,570 questions. The difference against fixed choices at equal full work was −0.04 [−0.59, 0.44]. On AdversarialQA it used 2.3183 full reads and 126 proposals on 3,000 questions. There it lost 1.32 points [0.86, 1.85] at equal work. Neither transfer set passed all four lower tests. The strongest comparison therefore remains the one on the familiar distribution.

[Full uncertainty](../results/pledge_intervals.csv) · [Equal work](../results/pledge_envelope.csv) · [Checks](../results/pledge_decision.csv) · [Public replay](../experiments/pledge_report.py)
