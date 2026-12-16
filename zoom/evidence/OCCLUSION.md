# Can we tell which sentence matters before reading the article again?

**A copied answer scored 96.21 F1 and missed every change.** On 500 test articles we hid one sentence at a time and asked for all claims about the surviving entities. The full model changed its answers on 2,655 of 3,947 requests. Counting only the claims that appeared or disappeared gave the copier zero. Predicting where to read again and paying for 1,973 exact reads yielded **90.83 F1 on changes**, still short of the desired recall. Most of the gain was available to a much simpler policy.

[Definition](../OCCLUSION.md) · [Decisions made before the test](../OCCLUSION-PLAN.md) · [Equations](../THEORY.md#390-what-removing-a-sentence-does-to-attention) · [Code](../experiments/occlusion_grade.py) · [Earlier relationship results](EDGES.md)

## Two different questions about the same sentence

1. **Would the model change its answer?** Withhold the text and all its markers. Keep the original absolute positions of the other tokens. Recompute the same 12 layers and classifier on the surviving sequence. Compare only claims about two distinct entities that still have mentions. A disappearing entity cannot earn easy credit.
2. **Does a human reference cite the sentence?** Rank the eligible sentences of a document for a true claim detected in the original article. Check the first selected sentence against available evidence labels. A fact can have two independent sources. Hiding either one may leave the model's answer unchanged.

Use the same [released ATLOP reader](https://huggingface.co/raphaelmansuy/atlop-roberta-base-redocred) and 512-token input limit as before. The earlier grades for claims in these documents were known. All new response predictors were fitted to interventions on the 500 development articles. They received no test intervention response or human sentence labels as training targets. Test predictions use a common threshold of −0.5 on the reader's margins. We recomputed all 129,688,128 possible surviving relationship scores across interventions. Only 433,925 above the initial proposal cutoff of −7 could be forecast individually. There were 21 surprise positives outside that set. Reading the modified article in full recovers these as well.

## What the field can predict

Within a layer the original attention weights tell us how much value is lost when a sentence disappears. After renormalization the change is exact **if all surviving inputs to that layer are frozen**. Compute it at each layer for both entities, including its length and its direction relative to the original output. These measurements, positions, types, mentions and margins enter a trained estimator of the probability of a change. The alternatives remove one or more groups of features. They use the same calibration data and estimator class.

Given the predicted probabilities, choose which claims to change and which whole requests to recompute. Price a wrong change and a missed change differently using a common trial F1. For a fixed number of purchases the best predicted improvement selects the requests with the largest combined cost of those mistakes. Solve for the trial score at which no surplus remains. [The derivation](../THEORY.md#391-which-changes-deserve-an-exact-re-read) optimizes a ratio of expected counts. Prediction errors remain.

| Full reads after the original | Change precision | Change recall | Change F1 | All claims correct per request | Complete when something changed |
|---:|---:|---:|---:|---:|---:|
| 0, copy | — | 0% | 0 | 32.73% | 0% |
| 0, predict | 43.90% | 56.23% | 49.31 | 26.05% | 12.92% |
| 986 | 83.80% | 70.66% | 76.67 | 55.36% | 45.54% |
| **1,973** | **96.58%** | **85.73%** | **90.83** | **77.86%** | **72.32%** |
| 2,960 | 99.66% | 96.10% | 97.85 | 93.49% | 91.22% |
| 3,947 | 100% | 100% | 100 | 100% | 100% |

At half, the reader recovered 2,093 of 2,598 additions and 4,377 of 4,949 losses. It proposed 229 false changes and missed 1,077 real ones. Measuring the final claims gave 99.34 F1, yet the complete response was wrong **874 times**. The target was at least 95% recall and 95% precision at no more than half the intervention count. Only the larger allowance achieved both among these four settings.

[All estimates](../results/occlusion_test_estimates.csv) · [Copy and layer replays](../results/occlusion_test_direct.csv) · [Calibration](../results/occlusion_test_calibration.csv) · [Development results](../results/occlusion_dev_estimates.csv)

## Was the new calculation necessary?

| Same 1,973 full reads | Change F1 | Field minus alternative in points | Adjusted interval |
|---|---:|---:|---:|
| Distance from the original cutoff | 81.04 | +9.79 | +6.99 to +12.96 |
| Margins, mentions, types and positions | 90.09 | +0.74 | −0.28 to +1.77 |
| Also pair attention | 90.33 | +0.50 | −0.33 to +1.38 |
| Also layer attention mass | 90.73 | +0.11 | −0.74 to +0.84 |
| Field predicting which copies to fix | 90.62 | +0.21 | −0.40 to +0.85 |
| Field minimizing the number of wrong changes | 90.92 | −0.08 | −0.43 to +0.23 |
| Field optimizing the ratio | **90.83** | Reference | |

All [twelve planned comparisons](../results/occlusion_test_effects.csv) use the same 20,000 paired article resamples and a Bonferroni adjustment. These are frozen allocations, with no refitting or reallocation on resampled documents. Even the exact local motion alone improved over its first derivative by just 0.05 points [−0.61, +0.68] at zero reads. There is no clear advantage over the learned comparisons here.

**Why the remaining gap matters.** Hold the field's initial predictions and cutoff at the half-price setting fixed. Randomly correcting half the requests gives 73.18 F1 from the expected counts. An allocator with the full answer key could reach 95.52 F1, with 94.59% recall at that optimum. Maximizing recall alone gives 95.48%. At least 1,937 full reads would be needed for 95% recall and 2,643 to fix every response. Those are [limits on a particular set of provisional answers](../results/occlusion_test_limits.csv), independent of any trained allocator. Even with perfect allocation, starting with unchanged copies would cap recall at 90.96%.

**Cost.** Replaying the classifier on all surviving inputs from the original last layer before choosing the 1,973 purchases raised change F1 to 91.56. Replaying six layers first raised it to 93.27. The estimated neural work in these two cases was 60.51% and 105.82% of all exact intervention calls, including the additional replay. The estimate excludes common construction and overhead. The `upfront` and `cost` columns are additive. With a variable call price, the field spent 49.996% of this estimated allowance on 2,144 calls and reached 91.47 F1, versus 91.26 for the pair attention alternative. Its gain was +0.21 points [−0.61, +1.08]. This is a work estimate. A service also has to construct the field, select calls and return the actual claims.

## How long did it actually take?

We reran the [complete service](../experiments/occlusion_live.py) from the original 500 articles with one CPU thread. Each row includes a fresh model load, source read, initial claims, choice of which interventions to buy, the actual purchased reads and a binary list of every surviving claim for each request. The list includes both the claim addresses and the request boundaries. Independent verification and writing the diagnostic files are outside the clock. Methods ran once each in a seeded permutation. A difference of a few seconds is sensitive to the machine.

| Reader | Read and prepare, s | Choose and deliver, s | Total with load, s | Stored arrays, MB | Change F1 | Change recall |
|---|---:|---:|---:|---:|---:|---:|
| Always read again | 62.36 | 458.70 | 521.33 | 1.34 | 100 | 100% |
| Margins and document attributes | 62.58 | 235.28 | 298.12 | 77.93 | 90.09 | 84.93% |
| Also pair attention | 63.33 | 234.99 | 298.59 | 77.93 | 90.33 | 85.13% |
| Field | 72.96 | 232.81 | **306.20** | **189.02** | **90.83** | **85.73%** |
| Pair attention with selective classifier replay | 86.33 | 235.57 | 322.17 | 79.67 | 91.54 | 87.05% |

The field was **1.70×** faster overall than 3,947 exact calls, or 1.97× if the original claims and estimates had already been prepared. The plain estimator ran about eight seconds faster than the field and delivered 39 fewer completely correct responses. The ratio to full reads depends on the cost of the interventions chosen. Half the calls still consumed more than half of the full service's time on the calls themselves. No method here met both the quality and twofold speed requirements.

Stored arrays count the compact source, address and membership arrays, initial claim sets, forecast columns, proposal locations and any extra candidate margins, using decimal MB. They exclude the model, Python overhead, temporary activations, completed responses and the [result files](../results/occlusion_test_live.csv). This is a fixed queue of all candidate omissions. Retaining forecasts for more requests can increase memory.

All methods agreed on the original claims. The first three selective readers reproduced the previous purchases. The selective classifier ran only the proposed rows and cannot recover surprises outside them on unpurchased requests. The maximum absolute margin difference versus the dense replay was 0.000352. Three cutoff decisions changed and one request was exchanged for another in the purchase list. The [verified service responses](../results/occlusion_test_quality.csv) gave 91.54 F1 versus 91.56 for the earlier all-row estimate. Every issued address was checked against the declared choice of full output or forecast.

## Did these forecasts find human evidence?

Only **2,254 of 17,448** reference claims qualified. Of the total, 9,901 lacked sentence labels, 1,186 were missed initially and 4,093 had no eligible marked omission. Fourteen more lacked a real choice. The remaining claims spanned 379 articles and 17,243 candidate sentences. Only 400 of those claims ever changed under a permissible deletion. The following measures concern a small, selected subset. An unmarked sentence can also provide support.

| Ranking of candidate sentences | First cited sentence | Any citation in first three |
|---|---:|---:|
| Source order | 70.50% | 86.91% |
| Number of relevant mentions removed | 79.02% | 94.41% |
| Pair attention alone | 69.34% | 95.43% |
| Actual absolute change in full-model score | 71.30% | 91.22% |
| Predictor without attention | 81.81% | 95.96% |
| Predictor with pair attention | **83.36%** | 97.07% |
| Predictor with the full field | 82.30% | 97.38% |

The field forecast placed a marked sentence first on 1,855 claims, 292 more than raw pair attention. The adjusted gain was +12.95 points [8.42, 17.90]. The true score change gained +1.95 points [−3.10, +7.45]. A simpler trained predictor with pair attention found **24 more** citations than the field. This separates what can be learned about source location from the explanatory value of an attention weight.

[Eligibility counts](../results/occlusion_test_eligible.csv) · [All rankers](../results/occlusion_test_human.csv) · [Human grading code](../experiments/occlusion_support.py)

The distinction between attention and explanation has a [long research history](https://aclanthology.org/N19-1357/). [DREEAM](https://aclanthology.org/2023.eacl-main.145/) trains attention with evidence supervision for document relation extraction. Our test forecasts sensitivity of a fixed reader without that supervision and evaluates available sentence labels separately. The task, label subset and metrics differ. These results establish neither a general method for causal attribution nor a ranking above evidence-supervised systems.
