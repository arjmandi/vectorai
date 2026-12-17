# Explaining a question finds more long quotations, with no advantage over the best alternatives

[Design](../MAGNOLIA.md) · [Measured resolution](../MAGNOLIA-RECORD.md) · [Three fits](../MAGNOLIA-FIT.md) · [Decision](../MAGNOLIA-DECISION.md) · [Scope audit](../MAGNOLIA-AUDIT.md) · [Proof](../THEORY.md#931-integrating-a-change-in-decoder-memory)

**Verdict.** At 224 words the integrated reader located 23 more complete supporting phrases than our earlier protected reader. At 48 it lost four. Across all widths the same new architecture with one derivative at full visibility beat integration by four hits. The strongest direct choices beat it by three. We found no evidence that increasing the precision of this integral would secure the required gain at every width.

## What the equation describes

For each observed question the frozen system proposes 32 regions from its book. The extra reader inspects eight. A [published question-likelihood technique](https://aclanthology.org/2022.emnlp-main.249/) gives a direct control. Given a region, measure how well [FLAN-T5 small](https://huggingface.co/google/flan-t5-small/tree/0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab) can predict successive tokens of this question. The model never sees the expected answer. At zero exposure none of the decoder's attention values carry source information. At full exposure it sees the whole contextual memory. Integrating the derivatives of the mean log likelihood measures the change each memory row contributes along that path. The model emits numerical responses. A second supervised stage predicts the location of whole quotations.

Three readers use the same source, earlier measurements, word tasks, exclusion folds and region search. The first gets ordinary attention, the question likelihood and encoder features. The second adds derivatives at the endpoint. The third adds integrated signals along the path. For each hypothesis the display optimizer can buy exact source words only. It must keep earlier positions, close any sentence containing a listed cue and account for intervening words if it merges runs. See the [earlier optimizer](AZALEA.md). There is no redraw of an image at inference.

## What finer sampling bought

On [24 fitting cases](../results/magnolia_integrals.csv), comparing to the same algorithm with 64 samples, the following resolutions changed attribution. Each row uses the same evidence.

| Integration nodes | Mean absolute conservation error, nats per target | Same highest signed word | Word sign differences |
|---:|---:|---:|---:|
| 1 | 0.89600 | 20/24 | 283 |
| 4 | 0.06927 | 23/24 | 11 |
| 6 | 0.01744 | 24/24 | 1 |
| **8** | **0.00905** | **24/24** | **0** |
| 16 | 0.00047 | 24/24 | 0 |
| 32 | 0.000009 | 24/24 | 0 |
| 64 | 0.000004 | 24/24 | 0 by definition |

Freeze eight nodes. On [14,400 test reads](../results/magnolia_test_quality.csv) the mean absolute conservation error was **0.02406**, the maximum 0.42483 and 731 exceeded 0.1. All remain in the denominator. The mean extra discrepancy from storing rounded words was 0.000039. Of a mean change of 1.63417, the mean attributed to prompt rows was 0.41534. Their representations have already absorbed source context. Giving their credit to the words of a quotation would be unwarranted.

## What the reader found

Cross-fit on 24 books. On 16 other books choose a coupled path by its worst difference from direct and endpoint choices, then total hits. The [winner](../results/magnolia_choice.csv) had 167, 264 and 313 of 480, already behind on two widths. Evaluate on all 60 previously studied books. An exact hit requires the **entire** marked phrase in a displayed run. Count all 1,800 requests per level.

| Policy | 48 | 112 | 224 | Across 5,400 |
|---|---:|---:|---:|---:|
| Earlier selected protected path | 700 | 1,024 | 1,211 | 2,935 |
| Matched new direct | 683 | 1,045 | 1,220 | 2,948 |
| Matched endpoint | 702 | 1,055 | 1,224 | 2,981 |
| **Selected integral** | **696** | **1,047** | **1,234** | **2,977** |
| Strongest among 55 new direct choices per width | 699 | 1,054 | 1,221 | 2,974 |
| Strongest among 80 nested protected direct choices per width | 702 | 1,054 | 1,224 | 2,980 |
| Strongest among 177 other nested protected choices per width | 714 | 1,062 | 1,238 | 3,014 |
| Full sentence closure of selected path's measure | 660 | 1,045 | 1,238 | 2,943 |
| No cue protection on that measure | 715 | 1,041 | 1,230 | 2,986 |

The [planned comparison](../results/magnolia_paired.csv) keeps 364 historical methods and 87 earlier displays. Its 578-way stress comparison includes an older unprotected diagnostic that achieves 730 at 48. That comparator does not meet the scope requirement. In the [exploratory audit](../results/magnolia_audit.csv) we retain the original table and add explicit eligibility. With only the older unprotected diagnostic removed the 577-way comparison gives 714, 1,062 and 1,236. The 364 historical methods do not receive a new scope certificate. The protected-only comparison uses the 86 earlier and 136 new verified choices, including the complete-sentence closures, with the subject removed. Allowing independent decisions raises the number of direct choices from 80 to 100. Their best totals at each width stay the same.

With 10,000 whole-book resamples and competitor reselection, the differences from the strongest nested protected direct choices were **−0.33** [−1.39, 0.28], **−0.39** [−1.17, 0.17] and **+0.56** [−0.28, 1.06] percentage points. The mean was −0.056 [−0.648, 0.222]. Relative to only the 55 new direct alternatives, the 224-word gain of 0.72 [0.11, 1.17] loses its positive lower bound under the simultaneous check [−0.06, 1.33]. Relative to only the matched direct choice, the mean gain was 0.54 [0.19, 0.89]. Against the matched endpoint it was −0.07 [−0.56, 0.39]. Each narrower comparison answers a different question.

## What the tests certify

- [739,800 method and width evaluations](../results/magnolia_test_bounds.csv) involved 78,858 distinct paths at a given question after deduplication. The protected ceiling with known targets is 1,185, 1,479 and 1,498, so a better decoder of the same words could still improve. The selected path averaged 46.03, 110.81 and 223.37 words. It lost zero earlier positions and cut zero sentences with listed markers. [One first view was empty](../results/magnolia_scores.csv). The unprotected control broke 687, 802 and 852 marker-bearing sentences.
- The optimizer [certified the best predicted score](../results/magnolia_certificates.csv) on 1,798 of 1,800 requests. It improved on the best greedy order 92 times. The worst unresolved bound was 0.003242 on the mean model score. A certificate concerns the **fitted objective**, with no guarantee of finding the true span or understanding it.
- [Reader instrumentation](../results/magnolia_test_capture.csv) took 2,862 seconds under shared load, including 1,967 seconds in integration, for 1,455,020 source-word visits. These are exploratory component costs. No fresh 10,000-request service comparison was made here.

The decision is to prioritize more reliable evidence scores and a test of the answer itself. A fine numerical grid can be a faithful picture of the wrong quantity.
