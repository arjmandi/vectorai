# Gate 1 final summary

20 December 2026 · `research/gate1-2026-12-19` · Research stopped

**The coupled field won 0 of 64 completed primary comparisons.** For verbatim text in these tests, wrapping one-bit token projections in a continuous belief-propagation ODE added no demonstrated accuracy or byte savings over direct readers of those measurements. The best direct result tied the field on 28 outcomes and beat it on 36 by point estimate. Gate 1 failed for this design. Solver development stayed closed.

## Final held-back scorecard

Each panel link opens the primary results and paired confidence limits. Answer counts require the correct answer and the specified source evidence. Each state-error cell gives field / best direct, lower is better. The best direct method can differ by outcome. The named reader is a leader on verified answers, including ties.

| Panel | Budget per record | Verified field | Verified best direct | State error, field / direct | Primary wins |
|---|---|---:|---|---:|---:|
| [Textbook](qa-test-1280-comparisons.csv) | 1,280 B | 298/1,436 | 299/1,436 · selector | 18.048% / 18.008% | 0/2 |
| [Textbook](qa-test-2048-comparisons.csv) | 2,048 B | 346/1,436 | 346/1,436 · one update | 1.938% / 1.880% | 0/2 |
| [DROP, case-sensitive](turn-held-12-comparisons.csv) | 32 B + 12 bits/position | 337/1,297 | 338/1,297 · fast | 22.811% / 22.348% | 0/6 |
| [DROP, case-sensitive](turn-held-13-comparisons.csv) | 32 B + 13 bits/position | 396/1,297 | 399/1,297 · selector | 8.842% / 7.995% | 0/6 |
| [DROP, case-sensitive](turn-held-16-comparisons.csv) | 32 B + 16 bits/position | 406/1,297 | 406/1,297 · row | 0.570% / 0.349% | 0/6 |
| [Natural relations](relation-held-2048-comparisons.csv) | 2,048 B/collection | 1,515/2,362 | 1,519/2,362 · stack | 4.837% / 4.174% | 0/6 |
| [Date swap](counter-held-768-comparisons.csv) | 768 B/version | 136/263 | 152/263 · prior | 15.509% / 15.138% | 0/7 |
| [Date swap](counter-held-896-comparisons.csv) | 896 B/version | 151/263 | 151/263 · prior | 0% / 0% | 0/7 |
| [MuSiQue-Ans](hop-held-floor-comparisons.csv) | 32 B + 10 bits/position | 2/36 | 2/36 · stack | 26.261% / 25.657% | 0/11 |
| [MuSiQue-Ans](hop-held-fixed-comparisons.csv) | 2,048 B | 2/36 | 2/36 · one update | 5.835% / 5.683% | 0/11 |
| **Total** | **10 complete panel–budget pairs** | | | | **0/64** |

Position-based payloads round up to whole bytes. State errors use total energy for textbook and centered energy elsewhere. Date swap requires success on both versions. MuSiQue shows original questions. On explicit steps, field and best direct tied at [9/78 with 0/36 complete chains](hop-held-floor-summary.csv) and [21/78 with 5/36 chains](hop-held-fixed-summary.csv), respectively.

The total counts registered outcomes, including state error, verified answers, and the specified wording, edit and chain measures. It excludes secondary contrasts, development trials and every unfinished rate. Each study used 10,000 paired source-group resamples, reselected the strongest eligible rival in each draw and required a positive simultaneous lower bound. Of the 36 negative point estimates, 16 had simultaneous intervals strictly favoring the direct method. Ties on the sample do not establish population equivalence.

## What the evidence settles

* **Storage.** Ordered region codes, signs, headers and padding all cost bytes. The field and direct methods could fit their packets independently under the same cap. A [separate variable-length development check](feed.md#isolated-verification-of-580-variable-length-packets) encoded the same measurements for 20 versions from five sources. The field averaged 399.90 B and direct selection 399.40 B. The field used 0.50 B more, paired 95% interval 0.35 to 0.65 B. This check is outside the 64 held comparisons.
* **Exact reconstruction.** At [896 B on date swap](counter-held-896.md), both approaches recovered all 34,308 pieces and the exact contextual states. The uncompressed reader also missed the same 112 question pairs. On [16-bit DROP](turn-held-16.md), 874 of the 891 field failures already had exact states and wording. Those failures lie in the question reader or ambiguity in the required evidence. Additional storage cannot repair them with that readout fixed.
* **Scope.** The branch tested related coupled readers with different update laws, including [categorical updates](qa_law.py), [repeated directions](repeat_law.py), [attention and counts](relation_law.py) and [directed messages](cavity_law.py). The result applies to this family of one-bit projection readers, including the approach in [surface_field.py](surface_field.py). It does not rule out other differential-equation representations.

## Shutdown record

All experiment workers stopped on both machines. No further runs or hourly checkpoints are queued. Counts below are completed receipts at shutdown. Partial runs contributed no scores.

| Interrupted run | Completed |
|---|---:|
| Natural relations, 1,792 B | 45/52 collections |
| Film transfer, 2,048 B | 43/202 passages |
| Negation and binding, 448 B and 512 B | 10/20 and 9/20 collections |
| Date swap, 896 B, supplementary hard/soft reconstruction check | 28/34 pairs |

The [lower-budget MuSiQue audit](hop-held-floor-audit.json) had already verified all 576 records for 36 contexts. It is included above. The primary 896 B date panel was also complete. Film at 1,280 B and the 416 B follow-up read were left unstarted.

**Verification.** All 572 tests passed in a clean checkout of [the last research commit](https://github.com/arjmandi/vectorai/commit/94eddd9645d44177d401c26bf65bf684d713c891). The 30 audit, summary and comparison files for these ten rows matched that commit byte for byte. The closing commit adds only this report.
