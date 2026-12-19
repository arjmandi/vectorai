# Can a reader use 20 books without rescanning all of them?

**Decision.** Yes for a precise but limited task. A trained score over books and paragraphs recovers **44.49%** of complete marked sets at 32 addresses when the title is hidden. It beats BM25 plus BGE rank fusion by **6.45 points** [5.15, 7.93]. We can reproduce its own exhaustive decisions in about a quarter of the repeated service time. A much simpler bounded score ties it in both recovery and speed. There is no demonstrated twofold gain over the best competitive method.

[Design](../LIBRARY.md) · [Service contract](../LIBRARY-SERVICE.md) · [Stronger control](../LIBRARY-DIRECT.md) · [Proofs §§168–170](../THEORY.md) · [Replay AF–AG](../REPRODUCE.md)

## 1. Science

We hide the identity of the source edition in the same library used by the [continuous-time experiment](CLOCK.md). There are 92,372 paragraphs, 4,696,379 words and 1,953 requests. The main 1,861 requests have aligned evidence in 19 distinct, correctly attributed books. All 20 book labels incur cost. The [edition inventory](../results/volume_inventory.csv) documents alignment. These are familiar generated questions, not a new random sample of library patrons. Each question targets one book, an important assumption for cross-book reasoning.

Estimate the probability of each title and a distribution over how many passages are needed. Inside each book, the relative weight of a set of a given size is the product of its members' positive weights. Evidence for the whole answer is the probability that a subset of the displayed passages is the hidden marked set. Every member must be present. With a fixed number of positions per book, selecting that book's strongest items is optimal for the forecast. A dynamic program assigns positions across books. The development choice puts full weight on recovery of the complete set. There is no reward for unsupported fluent text.

An unopened book cannot give three different required passages in two slots. This yields a joint upper curve for its possible utility at **every** budget. The maximum possible contribution of the remaining books is priced against what would have to be removed from open ones. Stop as soon as the best possible alternative cannot beat the visible answer. With the same directed ordering and integer tie rule this reproduces the fully open optimizer. See the [implementation](../src/library_dp.py) and [small-instance checks](../tests/test_library_dp.py).

![Complete marked evidence as the allowed count rises, and performance by number of supports](figures/library.png)

| Passages | BM25 | BM25 + BGE fusion | Only highest-ranked book | Adaptive all-title search | Given title, same local reader |
|---:|---:|---:|---:|---:|---:|
| 1 | 9.94% | 11.50% | 14.51% | 15.15% | 17.19% |
| 8 | 20.85% | 25.85% | 30.04% | 32.51% | 34.39% |
| 32 | 31.06% | 38.04% | 40.68% | **44.49%** | 45.94% |
| 128 | 43.96% | 51.75% | 57.44% | 61.69% | 63.62% |
| 512 | 60.51% | 67.97% | 74.10% | 79.64% | 81.14% |

The last entry in the supplied-title column is the ceiling imposed by the 512 candidates of the dense local method, even if an oracle reordered them. The [earlier known-title study](FRAGMENTS.md) uses different candidate sources and more expensive features. The [later first-support study](ORIGIN.md) uses 512 of its candidates, with an 83.77% ceiling. A comparison of search with and without a title must change only the title hint. See [all views](../results/library_test_quality.csv) and [paired differences](../results/library_test_diff.csv).

At 32 passages, mean marked share is 71.22%. Complete recovery is 89.54%, 59.83%, 22.44% and **7.71%** as the number of supporting passages goes from one through four. Even a supplied title leaves the last figure at 37 of 480. Restricting the labels to strict alignment gives 44.91% across 1,817 questions. The all-request result is 43.47%. Each difference interval here uses 5,000 paired book resamples with questions weighted equally, unlike the equal-title primary in several earlier known-book tables.

## 2. Architecture

A learned router uses compiled word statistics. Queries are mixed across the collection. Open a book, compute lexical and semantic features and keep the first 512 proposals from a fixed blend. A small tree model ranks those. Its context inputs use two solutions of $s'=(u-s)/r$, forward and backward across nearby passages at scales 1, 8 and 64. Its [direct recurrence](../src/library_search.py) is exact for the piecewise-constant drive. Removing the contextual solution costs 0.59 points at 32, with an interval of [−0.38, 1.51]. That is inconclusive.

A second field changes the book probabilities. The largest estimated title stays the same through the tested grids. The sets of paragraphs still change. With one Euler step, 236 lists at 32 differ from the analytic answer and complete recovery is 42.67%. At 64 steps, 46 lists differ despite identical aggregate scores. At 4,096 and 1,048,576 steps every tested set agrees. [Resolution audit](../results/library_test_grid.csv). Grid refinement fixes a numerical discrepancy without adding new source information.

The eight and 32 positions are optimized separately. One of 1,953 questions drops four earlier passages in the larger view. The [locked word sequence](../results/library_test_quality.csv) starts from the selected 32 and never retracts. Complete recovery at 256, 512, 1,024 and 1,536 words is 20.69%, 26.87%, 31.97% and 35.63%. At 1,024 words an independent view reaches 32.62%. Thus a commitment made early can still cost later evidence. [Membership changes](../results/library_test_changes.csv).

**A failure under stress.** A deterministic mask removes likely names, also removing useful terms and occasionally false matches to that rule. Correct title at rank one falls from 90.42% to 28.06% on 1,953 requests. At 32 paragraphs on the 1,861 primary questions, complete recovery falls to 19.45%, below adding log book probability to the local score at 20.10% by 0.64 points [−1.23, −0.05]. Fusion gets 13.49%, a supplied title 29.93%. On average the proof opens 13.80 books. With a 512-position request it needs approximately 17.71. Cheap routing can fail precisely where expensive research questions begin. [Routing](../results/library_gate_test_control.csv) · [Quality](../results/library_test_masked_quality.csv) · [Contrasts](../results/library_test_masked_diff.csv) · [Reads](../results/library_test_masked_bounds.csv).

## 3. Engineering

The [ordinary proof](../results/library_test_bounds.csv) opens 2.39 of 20 books on average, touches 11.75% of the paragraph inventory and still opens all 20 for 64 requests. A bound that knows only whether the book receives at least one slot needs 2.61. Summing all unopened mass as if none had to displace visible evidence needs 10.50. Allowing 0.001 predicted loss reduces 2.39 to 2.32 and changes six sets at 32. Predicted loss is independent of observed human relevance. The larger exact requests average 2.65 and 3.18 books at 128 and 512.

**First service trial.** On the M1 Pro CPU, repeated queries through quoted passages took 42.14 seconds, including 20.71 for encoding the new questions. The same model across every title took 178.45, giving **4.23×** [3.98, 4.55]. An independently calculated score replay shows zero changed addresses and zero changed sets at either 8 or 32 for all four exact policies. The precomputed inventory occupies 584,493,046 counted bytes before shared weights and runtime buffers. Its preparation took 1,030.27 seconds including about 1,005 for BGE. Charging that work once on both sides reduces the ratio to **1.13×**. Against the sharper simple one-slot bound the first hot ratio is 1.13× [1.03, 1.25]. The second run below finds this smaller difference unstable. [Timings](../results/library_live_test.csv) · [Ratios](../results/library_live_test_ratio.csv) · [Parity](../results/library_live_test_parity.csv).

**Second service trial.** The direct competition deserved early stopping too. A tree ensemble supplies an analytic upper bound on the logit. Replacing the logit by a log-sigmoid caps it much more tightly. This is a different scoring rule. We also tested a fixed cumulative title-probability threshold that needs no feedback from the local reader. These are all live times on the same 1,953 requests, in 16 interleaved blocks. The percentages use the 1,861 primary requests. Warm means previously indexed books and distinct, freshly processed questions.

| Method | Mean books | Seconds | Complete at 8 | Complete at 32 | Share at 32 |
|---|---:|---:|---:|---:|---:|
| BM25 over the library | 20.00 | 4.92 | 20.85% | 31.06% | 55.37% |
| Static reader, cumulative cutoff | 1.79 | 9.72 | 29.80% | 42.18% | 68.74% |
| Dense reader, cumulative cutoff | 1.79 | **39.99** | 32.51% | 44.06% | 70.85% |
| Tuned saturating score, exact | 1.91 | 41.31 | 32.19% | 44.06% | 70.86% |
| Count bound, exact | 2.39 | 43.27 | 32.51% | 44.49% | 71.22% |
| Unit log-sigmoid, exact | 2.46 | 43.54 | 32.56% | 44.49% | 71.30% |
| One-slot bound, exact | 2.61 | 43.76 | 32.51% | 44.49% | 71.22% |
| Unbounded score with tree ceiling | 16.15 | 152.33 | 32.67% | 44.49% | 71.31% |
| Fully open set objective | 20.00 | 182.72 | 32.51% | 44.49% | 71.22% |

The exact count bound still beats exhaustive search by 4.22× [3.97, 4.50]. It ties the unit log-sigmoid on complete recovery at 32 [−0.22, 0.21 points] and on time at 1.01× [0.94, 1.08]. The cheapest policy within one point at **both** depths for **both** measures uses the first titles to reach 90% cumulative probability. Its 0.43-point complete recovery loss [0.05, 0.86] comes with a lower time estimate. Relative speed of the count bound is 0.92× [0.83, 1.06]. These timing intervals use 5,000 paired **block** draws. Timings are local, subject to concurrent work, and do not estimate a dedicated production server.

[Service receipts](../results/library_rivals_test.csv) · [Paired time](../results/library_rivals_test_ratio.csv) · [Differences in quality](../results/library_rivals_test_diff.csv) · [Direct score choices](../output/library/direct.json) · [Chart code](../reports/figures.py)

**Implication.** For a strict allocation objective, the new proof saves work. For a cost-sensitive product, start with the cumulative cutoff, monitor false title assignments and pay for a stronger local reader only on uncertain requests. The largest remaining gaps are identifying the edition without names, finding several weakly signaled passages inside it, and charging expensive query embeddings only where they help.
