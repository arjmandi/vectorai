# Can we compute just one question vector?

**The best practical change was simple reuse.** In a library of 92,372 paragraphs, our dense retriever was running one question through BGE twice, once with an instruction and once without. Reusing the plain result cut this live workload from 32.01 to 16.20 seconds. At 32 passages, both methods retrieved every marked paragraph for 820 of 1,861 eligible questions. They can succeed on different questions. This is a result for a warm search service. With compilation the same gain is **1.015×**.

[Design and related work](../ADAPTER.md) · [Selection before relevance](../ADAPTER-FIT.md) · [Proof §177](../THEORY.md#177-aligning-queries-in-the-metric-of-the-actual-decisions) · [Live contract](../ADAPTER-LIVE.md) · [Reproduction AI](../REPRODUCE.md)

## 1. Better approximations can make little practical difference

Learn a map between corresponding vectors on 1,643 training questions. Choose by error on 749 development questions. The 20 evaluation books were already familiar from the [library study](LIBRARY.md). We use their 1,953 distinct questions for an exploratory follow-up. Neither training nor selection of the map uses retrieval labels. The geometry downweights changes that shift all document scores in a title together. An alternative fit uses paragraph pairs from the training volumes. Both fit stages are shared costs.

| Estimating the instruction embedding from an ordinary one | Cosine ↑ | Weighted squared error ↓ |
|---|---:|---:|
| Copy | 0.98249 | 0.06701 |
| Add the training mean shift | 0.99067 | 0.03853 |
| Finite-time flow | 0.99294 | 0.02389 |
| Ordinary ridge, selected | **0.99307** | **0.02374** |

[Projection errors](../results/adapter_test_errors.csv) · [Chosen parameters](../output/adapter/projections.json) · [Ordered rank checks](../results/adapter_test_rank.csv)

The selected map reduced weighted error by 64.6%. At 32 passages it recovered three more complete sets than copying, a difference of **+0.16 points** with a title-resampled interval of **[−0.35, +0.67]**. Compared with paying for both encodings, the projected query changed complete recovery by −0.21 points [−0.61, +0.16] at eight and +0.16 [−0.11, +0.42] at 32. The 1,024-word single view and the locked 1,024-word view each had zero aggregate change versus both encodings. Neither establishes identical answers. Trying to predict both vectors from a static question was worse at 32, 38.21% versus 42.18% for the existing static ranker.

Masking names remains difficult. At 32 passages, complete recovery for two encodings, copy, projection and static fell to 18.81%, 18.70%, 18.86% and 16.98%. A better approximation to the teacher inherits much of its weakness.

[Evidence outcomes](../results/adapter_test_quality.csv) · [Paired changes](../results/adapter_test_diff.csv) · [Name removal](../results/adapter_test_masked_quality.csv)

## 2. Timing full requests

Every arm processes all 1,953 texts in 16 paired blocks, including the book without usable passage labels. All start with the question and emit evidence at five word limits. A normal request opens enough titles to reach 90% cumulative predicted probability. The count method uses a fuller joint decision. The table shows ratios only from one interleaved CPU experiment, with 5,000 paired block draws for timing and separate title draws for quality. Full cost adds measured setup components, including contextual document writing when needed. It excludes general model training and downloading. It does not measure prose generation.

| Method | Contextual input tokens | Complete at 8 | Complete at 32 | Warm seconds | With setup |
|---|---:|---:|---:|---:|---:|
| Count, original implementation | 130,534 | 32.51% | 44.49% | 59.84 | 1,091.14 |
| Two encodings, fast arithmetic | 130,534 | 32.46% | 44.06% | 32.01 | 1,063.37 |
| One plus ridge | 57,455 | 32.29% | 44.22% | 26.35 | 1,057.74 |
| **One reused** | **57,455** | **32.13%** | **44.06%** | **16.20** | **1,047.56** |
| Adaptive, about 90% | 50,238 | 31.97% | 44.06% | 19.39 | 1,050.76 |
| Adaptive, about 25% | 9,322 | 30.84% | 42.77% | 13.21 | 1,044.57 |
| Static reader | 0 | 29.88% | 42.18% | 5.32 | 31.14 |

Direct copy reached 57.93% and 71.00% mean coverage. It fell within one point on all four outcomes of both original reference methods. The 25% adaptive and static methods missed that condition. Paired hot speed for copy was 1.98× [1.67, 2.39] against fast double encoding, 1.63× [1.08, 2.24] against fast ridge, and 1.20× [1.01, 1.41] against the selected adaptive gate. Its 3.69× [2.86, 4.77] versus the original count implementation combines several changes. The same comparison after setup was 1.042× [1.029, 1.062]. Additional matrix multiplication and more separate calls can outweigh an encoder saving. Time varies across blocks and background load was present. A [second run](LEXICON.md) includes the same controls.

**Check the arithmetic.** Faster sparse features and the original dot products reproduced the original ordered rankings for the five primary methods. Switching to faster matrix products changed two of the copy method's ordered 32-lists, no admitted sets and no displayed texts. In the two-encoding case, four ordered 32-lists and four of 9,765 word views changed. The optimized projections also had occasional changes. They cannot be treated as bit-exact equivalents.

[Timed methods](../results/adapter_live_test.csv) · [Ratios](../results/adapter_live_test_ratio.csv) · [Address and text audit](../results/adapter_live_test_check.csv) · [Blocks](../results/adapter_live_test_blocks.csv)

## 3. Choosing which calls to buy

The [policy](../ADAPTER-ROUTE.md) picked copy on the first four development books. Of the candidate rules tested on the next four, buying about 90% of calls in descending order of title uncertainty was the cheapest eligible choice. It gained +0.149 points [−0.114, +0.410] in the combined development objective **when evaluated on held-out titles** versus a question-independent mixture at the same rate. The alternative buying 25% gained +0.406 [−0.152, +1.046]. Both intervals include zero. Inspecting the question alone was insufficient to tell when contextual scoring would change a decision.

[Decisions](../output/adapter/call.json) · [Paired gate comparisons](../results/adapter_route_test_diff.csv) · [Stress test](../results/adapter_route_test_masked_diff.csv)

This points to two further tests. Can a book itself supply a cheap approximation to the missing contextual score? Can the first results of a cheap search, including its disagreements, tell us when to seek a second opinion? A fixed policy that computes one vector per question must remain in both comparisons.
