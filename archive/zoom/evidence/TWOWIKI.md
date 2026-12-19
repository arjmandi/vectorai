# Can we afford to find every supporting sentence?

**We can reserve the second reader for a small fraction of sentences. Finding all the right sentences is still the harder problem.** On the April public development set, the selective reader achieved **88.64%** exact support, ahead of the best mixture of fixed review plans at its work budget by **1.37 points**. It lost 0.17 points against complete review with the same title selector. On 10,000 fresh requests that cut elapsed time from **18.79 to 6.80 seconds**. A simpler direct rule achieved 88.21% on the timed subset in 6.43 seconds. Neither an unqualified speed claim nor a state-of-the-art quality result follows.

[Before testing](../TWOWIKI.md) · [Control rule](../TWOWIKI-CONTROL.md) · [Frozen choices](../TWOWIKI-FIT.md) · [Two editions](COORDINATES.md) · [Proofs](../THEORY.md#312-one-or-two-references-to-distinct-articles) · [Reader](../src/two_reader.py) · [Audit](../experiments/two_eval.py)

## What is the question?

Given a question and ten candidate articles, return exactly the titles and sentence numbers marked as evidence. For example, an article on a film may name a director while another contains that director's date of birth. The first job is to find the two titles. The second is to find each required line and return the pair. One extra line fails exact match. Support F1 gives partial credit. We do not grade the date itself in this experiment.

We kept all **12,576** questions with **30,687** reference addresses. No normalized question string repeated or matched any of the 167,454 training questions. Many articles and question templates recur. The title order is derived from content digests. The reader never gets the original order, question type, annotated hop count, IDs, answers or decompositions. Exact duplicate titles collapse to the longest version by sentence count. This affects 463 questions. There are 14 questions with case collisions in the possible or reference positions. We replicated the [official scoring rule](https://github.com/Alab-NII/2wikimultihop/blob/main/2wikimultihop_evaluate_v1.1.py) and independently checked normalized positions and multiplicity.

The starting point is [2WikiMultihopQA](https://aclanthology.org/2020.coling-main.580/). Section 3 describes filtering for entity and answer mentions, templating, and a single-hop reader used in assigning harder cases to the evaluation splits. This helps explain why the problem differs from arbitrary book reading and why a random training holdout can be optimistic. A sentence may contain the designated phrase without independently proving the relation.

## How much does the model of links add?

Each named article predicts a distribution over where a reference leads. In the two-link case, exclude collisions, add the probabilities of the two assignments leading to the same pair and pick the pair with the highest combined probability. This is the long-term absorption law of a finite-state process. Its [direct solution](../src/two_edges.py) avoids integration. We let links override the title scores only when the gap was at most two and the anchor tests passed.

| [Title set](../results/twowiki_apr_source.csv) | Exact | Questions using additional links |
|---|---:|---:|
| Literal graph control | 82.11% | 0 |
| Direct title ranks with corrected count | 98.97% | 0 |
| Primary with links | **99.36%** | 252 |
| Separate expected contributions | 99.36% | 252 |
| Joint law, rank by inclusion probability | 99.36% | 252 |
| Score every eligible link | 99.41% | 9,383 |
| Quick path, then use links on difficult cases | 99.13% | 232 |

The primary repaired 58 title sets and damaged eight relative to the direct rule. It changed 71 predictions, including cases where both outputs were wrong. The separate and marginal controls made exactly the same title selections as the primary. **Learning to follow a link helped. The special formula for combining two links supplied no additional wins here.** The count predictor missed once. The quick path bypassed the full title model on 82.08% of questions.

## What is still missing after choosing the titles?

| [Same title proposals](../results/twowiki_apr_score.csv) | Exact support | Support F1 |
|---|---:|---:|
| First line of each article | 46.44% | 66.42 |
| Initial conditional classifier | 81.94% | 90.84 |
| Cheap conditional lexical model | 86.94% | 93.38 |
| Combined, remove role-specific history | 88.54% | 94.17 |
| **Combined, primary** | **88.98%** | **94.41** |
| Targets fixed in advance | 95.00% | 98.00 |

The primary returned 11,190 exact sets. It missed both targets. The same reader reached 94.49% on the 8,335 held-out training questions. The difference is not explained by impossible labels. On April, 70 requests have a citation past the last line. The address ceilings are 99.44% exact and 99.82 F1. Restricting to the 12,506 feasible examples raises actual EM only to 89.48%.

[Prior exposure](../results/twowiki_apr_subgroups.csv) matters. The frequency table is keyed by a fingerprint of a title, all lines in order and the predicted relation. Its support role is assessed on true articles for diagnosis only. With every role previously seen the primary reached 96.83% across 3,279 questions. With no role seen it reached 85.28% across 5,128 versus 85.51% without the table. On 3,306 questions where no supporting article had appeared in the table the two versions achieved 86.18% and 86.54%. This is evidence for reuse and a warning about extrapolation.

- All evidence on opening lines, 5,861 questions, **98.05%** exact.
- At least one later line, 6,715 questions, **81.06%** exact.
- Two-title questions, 9,825 examples, 86.47%. Four-title questions, 2,751 examples, 97.93%. These are different templates. Counting hops alone gives a poor estimate of difficulty.

## Could we reduce the work without a large loss?

The quick route accepts unique title links directly. It then uses a one-line answer, unanimous training history or a cheap lexical search. From separate training folds it estimates the initial error and the probabilities of a beneficial and harmful correction. For a proposed set of additional article reads it multiplies the estimated chances of getting every article right, subtracts the work charge, and chooses the largest value. A shared six-unit startup charge is waived if the title graph already exists. Each article costs three units plus its number of lines. This is separate from billing actual time.

| [Review choice, same quick title rule](../results/twowiki_apr_work.csv) | Second-reader lines | Exact support | F1 |
|---|---:|---:|---:|
| No review | 0 | 86.89% | 93.40 |
| Cheaper joint setting | 6,536 | 88.35% | 94.04 |
| Static mixture with labels | 23,770 in expectation | 87.27% | Optimized for exact match |
| **Joint, primary** | **23,770** | **88.64%** | **94.21** |
| Sum of gains | 24,254 | 88.64% | 94.21 |
| Margin | 25,050 | 88.18% | 94.04 |
| Initial risk | 26,895 | 88.70% | 94.26 |
| All | 152,883 | 88.80% | 94.31 |

On the harder public split the 10% calibration allowance became **15.55%** of second-reader lines. This is not a guaranteed 10% cap. The first reader still scored 78,901 lines lexically. The primary reopened 3,686 articles on 3,324 questions. It corrected 308 support sets and damaged 88 relative to no review. With complete review as the reference it corrected 16 and damaged 37.

At the same expected volume the [best mixture](../results/twowiki_apr_fixed.csv) picks a fixed subset of hash-order title slots for each predicted count. It mixes plans with 10,150 and 65,318 lines, using the latter 24.69% of the time. This gives it the labels to set the best mixture. It has no question-specific information beyond the number of nominated slots. [The price proof and fixed comparison](../THEORY.md#316-when-the-best-set-of-reviews-is-a-prefix) explain why this is a useful control and where its scope ends.

### Uncertainty in percentage points

We resampled questions and separately connected components of questions sharing marked titles, pairing methods on each draw. Among 7,079 components, 5,775 contain only one question and the largest contains 2,834. One component therefore has a large influence. The 5,000 draws recompute the fixed mixture each time. The table uses 95% family coverage by Bonferroni across the nine prespecified comparisons, separately for each resampling scheme. Rounded bounds near zero deserve care. These percentile intervals describe resampling sensitivity. They do not cover reuse of templates, model fitting or shifts to new domains.

| [Difference in points](../results/twowiki_apr_effects.csv) | Estimate | Components | Questions |
|---|---:|---:|---:|
| Full primary vs direct titles | +0.33 | +0.15 to +0.60 | +0.17 to +0.50 |
| Full primary vs no table | +0.44 | +0.02 to +1.00 | +0.04 to +0.81 |
| Full primary vs standalone lexical | +2.04 | +1.53 to +2.65 | +1.57 to +2.54 |
| Joint vs complete review | −0.17 | −0.38 to 0.00 | −0.33 to −0.01 |
| Joint vs no review | +1.75 | +1.12 to +2.18 | +1.32 to +2.19 |
| Joint vs matched static mixture | +1.37 | +0.80 to +1.75 | +0.98 to +1.73 |
| Joint vs estimated risk | −0.06 | −0.23 to +0.10 | −0.22 to +0.10 |
| Joint vs margin | +0.46 | +0.01 to +0.88 | +0.22 to +0.70 |
| Joint vs complete review, F1 | −0.10 | −0.21 to −0.01 | −0.19 to −0.01 |

The limited adaptive condition passes. Losses against complete review remain under one point on both measures and the improvement over fixed work is positive. We observed no advantage over the simpler direct risk rule. The 0.17-point loss is still a loss.

## What did a live request cost?

We served the first 10,000 unique questions in digest order. Each request includes the ten articles. Timing begins from in-memory text and includes hashing, title ordering, feature construction, prediction, actual review and serialization of the selected addresses. This excludes downloads, model training, bulk file parsing, human grading and answering the question. We timed 22 arms twice on identical blocks, reversing their shuffled order and clearing feature caches. The 880 block measurements per edition reproduced every expected output digest. The following times are mean totals per pass, not latency guarantees.

| [10,000 April queries](../results/twowiki_live_apr.csv) | Seconds | With load | Exact | F1 |
|---|---:|---:|---:|---:|
| Quick, lexical alone | 4.01 | 4.09 | 86.77% | 93.29 |
| Quick, no review | 4.06 | 4.27 | 86.95% | 93.44 |
| Low risk threshold for work | 4.87 | 5.14 | 88.25% | 94.02 |
| Cheaper joint | 5.35 | 5.62 | 88.43% | 94.07 |
| Margin | 6.43 | 6.70 | 88.21% | 94.06 |
| **Joint** | **6.80** | **7.07** | **88.70%** | **94.23** |
| Initial risk | 7.23 | 7.51 | 88.78% | 94.29 |
| Full review, same titles | 18.79 | 19.06 | 88.88% | 94.34 |
| Full primary | 19.53 | 19.83 | 89.08% | 94.45 |

The [warm ratio](../results/twowiki_times.csv) against full review was 2.76× [2.61, 2.89], versus 1.06× [0.99, 1.14] against initial risk and 0.94× [0.89, 1.00] against the margin control. Intervals use 5,000 draws of 20 paired blocks, averaging the passes. The two full-review ratios were 2.73 and 2.79. A low-work risk rule already passed the one-point tolerance on these observed scores at 4.87 seconds. Setup and stored weights are [separate charges](../results/twowiki_live_apr_setup.csv). The [December service](../results/twowiki_live_dec.csv) supplies a second check. Both use a shared Apple CPU under load. This is evidence selection given candidate articles. It is not the original open-collection answer task.

For larger decisions the [prefix implementation](../src/two_prefix.py) replaced exponential enumeration with sorting and linear scans under the conditional model. It agreed on all [25,152 decisions](../results/twowiki_prefix.csv) in the two rosters. With 1,048,576 [simulated independent rates](../results/twowiki_scale.csv) it selected 532,261 reviews in a median 0.129 seconds at the middle price over seven runs. This timing excludes generating probabilities, reading sentences and evaluation. Actual articles here offer only two or four review choices per question. These timings do not justify a large-field accuracy claim.

## What can be compared with recent research?

[Beam Retrieval](https://aclanthology.org/2024.naacl-long.96/) reports 99.93 passage-set exact match on development, and 95.87 supporting-sentence exact match and 98.15 F1 on the private test. The [published output](https://github.com/canghongjian/beam_retriever/blob/902980bfb5bd47a963569ab9c3621fd5ae81204a/results/retrieval/2wiki_pred_best.json) contains passage indices. Its [script](https://github.com/canghongjian/beam_retriever/blob/902980bfb5bd47a963569ab9c3621fd5ae81204a/test_model_tmp.py) uses the provided type for the number of hops. We predict that number. We matched all question IDs, checked positions, and measured title and index sets with the [local audit](../experiments/two_beam.py).

Only December has the right permutation. Applying the same indices to the reorganized April context would leave only 244 exact sets. On December, Beam got **12,569 of 12,576** (99.944%) versus **12,496** (99.364%) for the frozen Vectorai reader. The saved score is close to, but does not exactly reproduce, the published number. There were 78 wins for Beam, five for Vectorai, and two shared errors. [Swapping in the saved title sets](../results/twowiki_beam_pairs.csv) increased our downstream December exact evidence from 91.09% to 91.58%. Even supplying these better titles leaves a substantial sentence-selection problem. We made no timing claim from saved predictions.

The [FACTA study](https://aclanthology.org/2026.findings-aacl.90.pdf) uses fact-level alignment and evaluates retrieval from a pooled corpus by recall and complete-document recall at fixed ranks. [HyperProve](https://arxiv.org/html/2609.13768v1) reports judged accuracy and answer-string measures. These are relevant alternative mechanisms with different inputs and targets. We did not find a newer release-matched score for exact sentence sets on this complete public roster that would support a stronger comparison. The only external paired scores above use the original Beam passage file. No private submission was made.

**Next test.** Instead of learning another position score from the same words, [learn which phrase could supply the requested relation](../PREDICATES.md). Distinguish a changed address from a fact that was missing in the first place.
