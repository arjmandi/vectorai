# Can a learned word matcher get us down to one full read?

**Two distinct secondary choices met all four sample mean targets for less than one full passage per question on the 30,000 original questions. Neither passed with uncertainty.** The primary reader averaged 1.0565 and lost 3.315 F1 points on the 480 questions whose correct paragraph started low in the locator order. Its overall F1 beat a stronger fixed comparison at the same work by 0.995 points. On adversarial questions its extra work bought no clear advantage.

[Experiment plan](../SCOUT.md) · [Earlier ranking](GATHER.md) · [Replacement rule](OVERTAKE.md) · [Earlier fixed comparison](YARDSTICK.md) · [Rebuild](../REPRODUCE.md#hr-compare-stronger-ranking-at-fixed-and-adaptive-depths)

## Which information changed the decision?

We projected each word into 64 coordinates and estimated how well distinct words in a question match nearby locations. We paired each of four versions of the [model](GATHER.md) with the same four ways to buy another paragraph. The primary estimates the chance that the correct answer at an unread paragraph can beat the current best answer. It uses the two-sided exponential field, pays extra attention to paragraphs initially ranked low and reduces the opening offer when the original quotation already looks adequate. Its chosen terminal score had no rank bonus.

On 3,072 design questions, 177 of the 3,552,000 grid entries met the four mean requirements at one evaluation or less. None also passed the stricter design penalty on absolute changes. We retained the stated five choices for each of the 16 families, including fallbacks and repeated point and token optima. All 80 choices matched independent sequential replays. With ten additional comparisons we saved 90 policies per panel before opening outcomes.

[Design counts](../results/scout_sweep.csv) · [Within-family choices](../results/scout_partials.csv) · [Selected settings](../results/scout_selection.csv) · [Frozen prices](../output/scout-settings.json) · [Private receipt digests](../results/scout_service.csv) · [Decisions](../results/scout_actions.csv) · [Histograms](../results/scout_counts.csv)

## What happened to answer quality?

Differences below are **percentage points against eight full reads**. The four targets are at least −1.00 in each column. The third quality column counts questions where retrieval ranked the correct passage fourth or worse. The last uses the locator order. Both groups require the passage among the eight. The work allowance is one full read on average. All methods also pay for the initial observations.

| Primary reader | Reads | Overall F1 | Source | Low retrieval F1 | Low locator F1 |
|---|---:|---:|---:|---:|---:|
| Original 1 | 1.048 | −0.477 | +0.440 | +3.774 | −3.215 |
| Original 2 | 1.089 | −0.229 | +0.720 | +2.758 | −5.297 |
| Original 3 | 1.032 | −0.325 | +0.620 | +4.171 | −0.772 |
| **Original three pooled** | **1.0565** | **−0.344** | **+0.593** | **+3.561** | **−3.315** |
| SQuAD development | 1.185 | +0.854 | +1.807 | +2.672 | −2.402 |
| AdversarialQA | 2.354 | +1.284 | +4.800 | +3.280 | +0.642 |

On the pooled questions the result was 85.139 F1 against 85.483 for the eight-read reference. The reader kept 5,803 initial answers, read once on 20,651 questions and read at least twice on the other 3,546. Only 222 questions changed order after the first read. Just 79 ended with a different set of purchased paragraphs from a fixed order at their actual depths. Forcing the first read raised overall F1 by 0.667 points at 1.250 reads. It left the hard loss unchanged. The expensive part of resolving these errors comes **after** the opening.

The designated one-read diagnostic averaged 0.9874 and came within 0.782 points on overall F1. It still lost 4.491 points on hard questions. The two distinct secondary choices below used individual word similarities and a 1.5 terminal multiplier. One was selected twice. We are reporting them because they passed the pooled mean tests, so these are exploratory observations.

| Pooled selection | Mean reads | Upper 99% | F1 change | Hard change | Lower 99% F1 | Lower 99% hard |
|---|---:|---:|---:|---:|---:|---:|
| Field, primary | 1.0565 | 1.1043 | −0.344 | −3.315 | −0.577 | −7.019 |
| Individual, gain, point | 0.9610 | 1.0042 | −0.998 | +1.559 | −1.286 | −2.919 |
| Individual, trade, cap | 0.9879 | 1.0268 | −0.764 | +0.490 | −1.081 | −4.322 |

The two secondary methods increased source accuracy by 0.047 and 0.033 points and late F1 by 5.221 and 5.798 points respectively. They used 1.070 and 1.082 reads on SQuAD development and 2.034 and 1.967 on AdversarialQA. None of the new settings passed both the upper work and four lower quality tests on any evaluation panel. Repeated use of these questions and testing many choices limit the interpretation of each 10,000-draw article interval.

[All estimates](../results/scout_summary.csv) · [Decision tests](../results/scout_decision.csv) · [Uncertainty](../results/scout_intervals.csv) · [Matched differences](../results/scout_paired.csv) · [Article sums](../results/scout_articles.csv.gz)

## The stronger comparison changes the size of the gain

Give the fixed reader all 1,908 previous choices and 1,800 more. It can start with the raw word similarity ranking or any of the four new probability models and can change its order with the question. It chooses how many to read independently of the question. A rational certificate checks its exact minimum work for the four sample means. A second comparison lets it optimize overall F1 alone at the primary reader's allowance, recalculating the mixture on every paired article resample.

| Collection | Old fixed minimum | New fixed minimum | Primary minus fixed at equal work, F1 points [95%] |
|---|---:|---:|---:|
| Original 1 | 4.234 | 2.798 | +0.718 [0.343, 1.122] |
| Original 2 | 3.778 | 2.082 | +1.121 [0.694, 1.523] |
| Original 3 | 3.091 | 2.139 | +1.142 [0.721, 1.554] |
| **Original three pooled** | **3.811** | **2.465** | **+0.995 [0.742, 1.226]** |
| SQuAD development | 2.612 | 1.499 | +0.372 [−0.139, 0.777] |
| AdversarialQA | 1.216 | 0.878 | −0.261 [−1.143, 0.270] |

The stronger comparison cuts the earlier pooled advantage for the previous 1.638-read field reader to **0.069 [−0.165, 0.266] F1 points**. The previous 1.392-read lexical reader still gains **0.492 [0.271, 0.688]**. Their equal-work comparisons on SQuAD development now favor the fixed reader. The fixed baseline on AdversarialQA can meet the four sample means with no second read at all. The original full reference scored only 24.98 F1 there.

[Exact limits](../results/scout_limits.csv) · [Mixture](../results/scout_shares.csv) · [Proof](../output/scout-fixed.json) · [New fixed sums](../output/scout-totals.npz) · [Each depth](../results/scout_depths.csv) · [Every equal-work comparison](../results/scout_envelope.csv)

For the three original panels we [reconstructed](../SCOUT-PREP.md) the frozen encoder states from the original question and paragraph token streams. The [pilot](../results/scout_pilot.csv) on 240 training documents and 240 questions found a maximum relative discrepancy of 0.000203. We kept [digests and preparation costs](../results/scout_prepare.csv). No ratio here measures end-to-end speed. The new vectors occupy 64 additional bytes per paragraph token. All comparisons reuse the same actual verifier replies and grades.
