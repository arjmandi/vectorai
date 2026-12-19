# Can we turn fewer neural reads into lower response time?

[Plan](../GUTEN-TIMING.md) · [Task](GUTEN.md) · [Stopping proof and its limits](GUTEN-INSPECTION.md) · [Full timing](../results/guten_live_summary.csv) · [Primary criteria](../results/guten_live_limits.csv)

**3.72× faster than running the same bounded model on all 32 candidates. Only 1.08× faster than the quickest qualifying fixed competitor.** The 2× challenge against both readers failed. This was an actual timed service for displaying evidence, with models running locally. Each reader answered 30 questions at once per book. Per-request figures below measure throughput. A reader waiting for one answer may see a different delay.

## All ten implementations, one measurement on each book

| Reader | Regions scored | Complete hits / 5,400 | Within 1 point | Warm seconds |
|---|---:|---:|:---:|---:|
| One adaptive choice at a time | 10,313 | 2,736 | Yes | **61.06** |
| All currently relevant choices together | 12,457 | 2,736 | Yes | 64.45 |
| Exhaustive bounded model | 57,600 | 2,736 | Yes | 227.01 |
| Original fixed 32 | 57,600 | 2,734 | Yes | 225.75 |
| Original fixed 8 | 14,400 | 2,683 | Yes | **65.95** |
| Original fixed 4 | 7,200 | 2,559 | No | 39.49 |
| Original fixed 2 | 3,600 | 2,445 | No | 25.88 |
| Initial syntax only | 0 | 2,399 | No | 50.99 |
| Six by predicted relevance, fill the rest | 10,800 | 2,713 | Yes | 85.94 |
| Three by predicted relevance, fill the rest | 5,400 | 2,649 | No | 69.96 |

The model with one adaptive choice per unfinished request found 669, 947 and 1,120 complete phrases at 48, 112 and 224 words. Relative to the fixed eight, 85 screens gained a complete phrase and 32 lost it. The resulting **0.98 percentage point** gain [0.50, 1.50] explains why eight still qualifies. The threshold is inclusive at 2,682. The fixed eight clears it by just **one hit**. The adaptive reader does not have a twofold lead even over the slower six-choice competitor. All test books had distinct questions. Question embeddings, scores, decisions, displayed positions and actual strings were computed afresh within each measured service. We balanced the order of ten services across sixty books.

The ratio against all 32 was 3.72 [3.61, 3.83]. Against eight it was **1.080** [1.049, 1.113]. Reselecting the fastest qualifying fixed competitor inside each paired resample gave [1.053, 1.445]. The eight-choice method won 54.92% of these comparisons, and the six-choice method 44.06%. These are 10,000 resamples of the observed books, seed 201221. They represent variation across books conditional on the elapsed times. We did not rerun each timing 10,000 times. [Comparisons](../results/guten_live_comparisons.csv) · [Reselection](../results/guten_live_alternatives.csv).

## Why a 5.61-fold reduction in input was insufficient

The adaptive computation paid for **1,609,967 tokens** including repeated questions versus 9,029,010 for 32, or 1,863,400 versus 9,308,328 after padding. The sequential policy needed 1,267 batches versus 620 for eight. Spending more tokens to reduce batch count to 906 under the parallel rule increased total time. The ordinary fixed eight used only 2,255,011 input positions to begin with.

| Cost for the adaptive reader | Seconds |
|---|---:|
| Embed 1,800 new questions | 7.018 |
| Search the book | 4.132 |
| Joint inference including input preparation and transfer | 38.352 |
| Compute predictive features and forecasts | 10.683 |
| Decide which scores to buy | 0.773 |
| Prepare the three actual quotations | 0.020 |

The device model inside joint inference took 34.875 seconds. The solver is already a small share of the total. Halving 65.954 seconds requires 32.977. Holding everything except the model time fixed leaves approximately 6.80 seconds for the model. That requires **5.13×** acceleration at unchanged quality. Removing **all** decision costs would save less than one second. These are isolated-component requirements under fixed other times, inferred from the [measured components](../results/guten_live_breakdown.csv). Improving several components together is possible.

Asking for three neural predictions while assigning syntax predictions to all other regions cost 41.36 seconds in host feature and forecast computation alone. A cheaper model can move work onto a slower part of the system. Avoid expanding the punctuation hypotheses in every unpromising region. Test this on the competing fixed readers as well.

## The cost of the book is real

Indexing the already embedded test books took 13.08 seconds. Preparing their passage and region embeddings was an additional 3,720.75 seconds. The resulting **total for the adaptive reader was 3,794.88 seconds** for the first 30 questions per book, versus 3,799.78 for eight and 3,960.84 for exhaustive evaluation. The warm 1.080× advantage over eight becomes 1.066× with index preparation and **1.0013×** including book embeddings. Even infinite reuse under these per-batch times can only approach the warm ratio. The original LLM segmentation, acquisition of model weights and training costs are separate upstream inputs. This test does not meet the broader target of halving cost on 10,000 requests with answers.

## Why the positions moved

In a [fixed bank of observations](GUTEN-INSPECTION.md) the two calculations agreed exactly on all 1,800 questions. In real inference, changing the shape of the work changed some floating-point results. We [saved all deliveries before grading](../GUTEN-LIVE-DELIVERIES.sha256). The single-step reader certified 1,800 choices under the numbers it actually observed. Compared with the independent live all-32 run, scores differed on 282 questions. Ten start positions changed on eight questions. None of those changes altered complete phrase recovery. This is measured agreement on one outcome. Exact device-level reproducibility would require controlling the numerical path as well.

[Drift accounting](../results/guten_live_origin.csv) · [Device checks](../results/guten_live_checks.csv) · [Public replay](../REPRODUCE.md#iw-inspect-evidence-by-word-window-and-neural-input).
