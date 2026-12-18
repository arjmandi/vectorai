# Can a reader learn to change its answer when a negation changes?

[Question and prompts](../BLUEBELL.md) · [Reading implementation](../BLUEBELL-DEVICE.md) · [Training loss](../CLOVER.md) · [Comparisons](../BLUEBELL-FIT.md) · [Proof](../THEORY.md#941-teaching-a-reader-which-edits-should-change-its-answer) · [Full results](../results/clover_bluebell_paired.csv)

**Reading every word still left the answer unchanged on 972 of 1,107 scope edits that should have changed it.** Training a small reader to predict differences between versions produced 10.37% correct groups on average. The strongest ordinary alternatives reached 11.13%. The difference was −0.76 percentage points with a 95% paired interval of [−2.03, −0.52]. A two-prompt ordinary model chosen on development tied the eight-prompt proposal on the average.

## Give the reader an opportunity to correct itself

Use all 7,240 CondaQA test items on 700 passages. We scored each item separately, without access to related edits. Versions are grouped only for training on separate examples and for evaluation. All 89 answers outside the fixed choices still count. A group succeeds when **every** available answer is correct. A quartet is a group with all four versions present. Individual accuracy uses the strict convention in [the earlier study](LILAC.md).

Expand a fixed lexical selection, taking whole sentences when they fit and keeping earlier words. A gap explicitly separates discontinuous spans. All passages fit at 224 words. At 48 words the display was empty 14 times and omitted a sentence with a detected cue on 2,379 items. At 112 words there were no blanks but 536 omissions. The [source checks](../results/bluebell_views.csv) verify that excerpts follow their original character spans. Full sentence boundaries do not guarantee retention of every important qualification.

| Words | Individual correct / 7,240 | All available / 2,057 | Quartets / 1,402 | Strongest ordinary, all available | Paired gap in points |
|---:|---:|---:|---:|---:|---:|
| 48 | 3,575 | 217 | 76 | 229 | −0.58 [−2.08, −0.24] |
| 112 | 3,574 | 210 | 86 | 227 | −0.83 [−2.39, −0.39] |
| 224 | 3,577 | 213 | 83 | 231 | −0.88 [−2.44, −0.29] |

Across **all three widths** the chosen model got 2,995 individual items, 143 groups and 43 quartets right. On 621 items an earlier correct answer was lost during expansion. At full exposure it also flipped 194 replies when a paraphrase should have preserved the original answer. The ordinary development winner failed to flip on 938 required scope changes and flipped incorrectly on 296 paraphrases. Always keeping a prediction makes one of those errors look better while making the other worse. [All 350 methods](../results/clover_bluebell_test_summary.csv) retain both counts.

## What did the additional training teach?

Freeze FLAN-T5 small. For a single input, measure the likelihoods of yes, no and *don't know* in four orders. Also ask three verification questions, one per hypothesis. Use the same seven measurements on the empty view. Any policy pays for every prompt it needs. Fit linear and boosted classifiers on training examples only. The graph loss adds a penalty on errors in the score **differences** between versions of a training question. Its prediction accepts a single question and view. A graph is never needed at test time.

The [development selection](../results/clover_bluebell_choice.csv) chose a ridge model using the four ordinary prompt results and their four empty controls, with a weight of four on differences. It beat the otherwise identical fit by 0.44 points on groups [−0.21, +1.11]. Its 49.38% mean individual accuracy trailed 49.85% from the strongest ordinary choices. The strongest ordinary benchmark reselects from 221 eligible methods at each width in each of 10,000 paired passage draws. The table shows pointwise 95% limits. The four-outcome simultaneous interval for the primary mean is [−2.26, −0.32]. This is exploratory on the familiar dataset.

We also tested two separate proposals.

* Asking whether each hypothesis was correct led to 10.08% complete groups, compared with 10.24% for the strongest ordinary untrained choices, a difference of −0.16 [−1.04, +0.41]. Integrating the three-way probability flow and directly adding verification log odds give the same rule.
* Measuring how a cross-attention message changes the local vote led to 10.24% for the selected directional reader against 11.49% for the strongest set of direct forward measurements. The difference was −1.25 [−2.58, −0.86]. This measured local sensitivity does not identify a causal effect on the final answer.

## Independent checks and scope

The [tree calculation](../results/bluebell_pilot.csv) reproduced conventional decoding on both pilot prompt types. Worst absolute errors were below 0.000009 in batched comparisons and 0.000006 against singletons, with no changed decision. The [evaluation ledger](../results/bluebell_test_read.csv) records 175,763 physical prompts, 26,149,550 unpadded input tokens, 929,033 distinct decoder states instead of 1,205,232 target positions, and 3,950.61 seconds for the diagnostic reading step under load. Rechecking the earlier neutral scores changed no decision. Neither prompt count nor that reading step establishes service savings.

For external context, [NAACL 2025, Table 1](https://aclanthology.org/2025.naacl-long.413.pdf#page=6) reports 68.3% accuracy and 34.8% group consistency for a larger model after additional pretraining. The training regime, model size and treatment of answers differ. This is a useful scale for the remaining gap, with no leaderboard claim. [The larger-reader plan](../DAISY.md) uses the same source views, selection rule and full denominators so that comparison remains meaningful.
