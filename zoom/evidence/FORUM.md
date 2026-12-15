# What the field saved on 10,901 forum searches

A reader can buy useful observations **outside the first few results**. A learned model can also predict how their value changes as more articles come into view. The experiment measured both benefits. The first is valuable for ranking. The second cuts the cost of a calculation that soon becomes a small part of the service.

[Data and splits](../FORUM.md) · [Earlier broad test](../NANOBEIR.md) · [Choice of posts](../FORUM-ACCESS.md) · [Field prediction and exact integration](BRUSH.md) · [Timing protocol](../FORUM-SERVICE.md)

## 1. Did an earlier rule transfer?

On [CQADupStack](https://huggingface.co/datasets/BeIR/cqadupstack), a query asks for a duplicate in its own forum. There are 457,199 candidate documents across 12 communities and 13,145 queries. At the start we had no relevance judgments for fitting from these communities. Each question gets a list of 32 proposals from a four-way static ranking and can pay to have candidates read with a 32-million-parameter Ettin verifier. The core quality measure is nDCG at ten, reported here on a 0 to 100 scale with equal weight per community. It rewards ranking marked answers early. It does not grade an explanation.

The first [experiment](../FORUM-A.md) opened posts in original order and could change the number opened after every group of four. At eight full reviews on average, it scored **34.58** versus **34.17** for an oracle mixture of fixed depths matched on calls. The [difference in points](../results/forum_a_diff.csv) was +0.41 [0.09, 0.62]. A fixed decision after the first group scored 34.66. Keeping the same parameters and hiding the subsequent replies scored 34.65. The adaptive differences against those two are inconclusive. The intervals resample 12 communities, refitting the oracle on each draw, with 95% family coverage across the three contrasts. The strategy learned something transferable about the value of depth. Paying for repeated decisions is a separate issue.

## 2. Should we purchase titles, bodies or different candidates?

The second [experiment](../FORUM-B.md) learned on Android, Physics and Webmasters. The nine remaining collections have 378,480 posts and 10,901 requests. All nine were in the first experiment. These are overlapping tests. For each queue of up to 50 questions, spend at most half the unpadded input tokens of reading the top 16 full posts. Longer purchases cost more. The first stage that retrieves the candidates is outside this token allowance. The later clock includes it.

| [CPU experiments](../results/forum_b_full_diff.csv) | nDCG@10 | Estimated change from its matched fixed mixture |
|---|---:|---:|
| [Title proposals](../results/forum_b_title_diff.csv), read titles before bodies | 25.85 | −0.64 [−0.88, −0.38] |
| Full proposals, read titles before bodies | 32.31 | −0.22 [−0.62, −0.04] |
| [Any of 32](../results/access_diff.csv), gradient | 35.57 | +0.05 [−0.31, +0.19] |
| Any of 32, selected direct alternative | 35.76 | |
| Read first 16 in full, twice the token allowance | 35.48 | |

For the last two rows the scores are the controls in the gradient experiment. The smaller title-only pool and the full proposal pool have different candidates. Comparing results across pools cannot isolate one policy. The third row is an exploratory redesign following the first two, using the same nine communities. Under a fitted model of inspection responses, it allocates according to the average improvement as each additional post becomes known, integrated over random orders of revelation. The [protocol](../FORUM-ACCESS-FIT.md) gives the direct competitor the same proposals and access to replies and extends the fixed frontier. On these nine communities the gradient difference was −0.18 points [−0.47, 0.17] against that competitor and +0.09 [−0.42, 0.71] against 16 full reviews. These intervals include zero. Each experiment adjusts across its own three comparisons. None covers choosing the next experiment.

## 3. What happened during actual reading?

We executed the policies on the Apple GPU. New payments generated new float16 logits. Each policy received only the scores it bought. The following clocks combine actual online times with common earlier measurements of first-stage ranking, preparation and opening on the same inputs. A warm request still requires every query and search. Cold includes indexing all nine collections, token preparation and startup. It excludes training, download and grading. These are sums of single-machine measurements made under shared load, not an external server trial.

| [Nine communities](../results/forum_live_test.csv) | Reads per query | nDCG@10 | Review stage, s | Warm total, s | Cold total, s |
|---|---:|---:|---:|---:|---:|
| First 8 | 8 | 32.61 | 170.31 | 244.91 | 922.50 |
| First 16 | 16 | 35.50 | 333.52 | 408.12 | 1,085.70 |
| First 32 | 32 | 37.71 | 664.97 | 739.58 | 1,417.16 |
| Direct, four waves | 11.58 | 35.78 | 209.78 | 284.38 | 961.99 |
| Two integration nodes | 10.71 | 35.58 | 186.10 | 260.70 | 938.30 |
| Sixteen integration nodes | 10.70 | 35.58 | 243.56 | 318.16 | 995.76 |
| **Neural field** | **10.69** | **35.64** | **176.78** | **251.38** | **928.98** |
| Neural integral only | 10.71 | 35.37 | 177.10 | 251.70 | 929.31 |
| Initial probability rule | 10.69 | 35.65 | 176.61 | 251.21 | 928.81 |

The review stage includes input pricing, scheduling, physical batches and output order. For the neural field, it included 175.03 seconds of actual reading, 1.23 of input pricing, **0.49** of allocation and 0.03 of output processing. Allocation alone took **66.49** seconds with 16 integration nodes. The [later exact solver](../results/flip_test.csv) took 5.06 seconds for the standalone calculation against 0.47 for the student. We did not insert that 5.06 into the live table. These are three different comparisons.

The field service charged 1,442 unpadded and 1,585 padded tokens per query on average, with [74.60 seconds of search](../results/forum_index.csv) and [677.02 seconds of initial preparation](../results/forum_tape_test.csv). Its index used 3,372,827,172 bytes and the input tape 288,374,346 bytes. Loading shared models added 0.58 seconds. Its 95th percentile of per-queue review time was 0.977 seconds. A queue is usually 50 requests. This quantity cannot be divided by 50 to obtain single-request latency.

- Against 16 full checks the field service was **1.62×** faster warm [1.59, 1.68] and 1.17× cold [1.14, 1.20]. The change in nDCG was +0.14 points [−0.31, 0.61].
- Against the neural integral it gained +0.265 [0.145, 0.390] points at effectively the same cost. Against the initial probability rule the difference was −0.009 [−0.100, +0.071] points, with warm ratio 0.999 [0.996, 1.001]. A simple rule already removes most of the opportunity.
- At fixed everything else, eliminating the field allocator entirely would recover at most **0.20%** of warm time. Changing what gets purchased and how cheaply it can be read offers more room.
- Across the field requests, the largest deviation from CPU logits was 0.02075. No paid observation exceeded the 0.25 validation limit. There were 770 different complete orders and eight different top results. Near ties can change reported scores. See [device checks](../results/forum_live_test_parity.csv) and [block records](../results/forum_live_test_groups.csv).

[Paired intervals](../results/forum_live_test_diff.csv) in this section use 5,000 draws over the nine communities and the fixed observed allocations. They are descriptive and unadjusted. The [whole 12-community results](../results/forum_live_test_tasks.csv) include the original six arms on every forum. They cannot be combined with the nine-community means as independent data.

## 4. A stronger initial index changes the decision

[We also ran BGE-small-en-v1.5](../results/forum_first.csv) with its retrieval instruction. On the same nine collections it scored **37.74** before reranking. A relevant document appeared in the first 32 for 66.74% of requests averaged over communities, compared with 55.87% for the static selector. The dense build took 14,890.77 seconds on a two-thread CPU. Once available, the new searches took 64.09 seconds. The comparator can therefore be much better on a warm library and much slower on a new one. The measurement did not optimize the dense build for the GPU. There is no reason to force a strong direct method to perform an additional review it does not need.

On **all 12** communities the same [BGE model](https://huggingface.co/BAAI/bge-small-en-v1.5) scored 39.05, compared with 36.79 for the first 16 full checks and 34.58 for adaptive depth on the CPU reference. In [Xu et al., Table 7](https://cs.uwaterloo.ca/~jimmylin/publications/Xu_etal_SIGIR-AP2026.pdf#page=9), the CQADupStack column reports 34.4 for SPLADE-v3 and 47.3 for a contrastive 30B mixture-of-experts reranker over 200 proposals. These are published reference points. The stage-one model, capacity, training, scoring software and number of proposals differ. No paired speed or superiority claim follows. Our small field has not closed that quality gap.

**Decision.** For a stable collection, start with the best available index. Price the *change* that a second reading makes to its ranking. A cheap approximation to a costly allocation rule deserves use only if that rule beats the inexpensive probability order.
