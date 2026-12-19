# Can the reader see what changed?

**At 48 words, 333 of 2,057 question groups require different answers to identical visible questions and excerpts. At full width this falls to zero.** The reader still misses 734 of 1,107 required changes in response to a shift in the scope of negation. Changing the excerpt can only address one part of this failure.

[Design](../THISTLE.md) · [Proof and exact calculation](../THEORY.md#993-when-a-shorter-view-makes-the-right-verdict-impossible) · [Earlier reader](LAVENDER.md) · [Source checks](../BLUEBELL-VIEWS.sha256)

## What information is unavailable?

On each [CondaQA](../LILAC.md) request the reader sees one question and its own excerpt. It cannot see the edit identity, a related request, hidden words or a page address. Each decision is yes, no or unknown. A group succeeds only if every available version receives its correct answer. Keep **all 7,240 test requests**. The first loss below counts every group containing any of the 89 answers outside the vocabulary. The next loss counts conflicts among the remaining groups. There was no additional loss from conflicts between groups. Neither selected reader made different decisions on identical observations.

| What the reader sees | Vocabulary loss | Identical observations with conflicting labels, groups | Most groups possible with key | Grouped reader | Ordinary reader |
|---|---:|---:|---:|---:|---:|
| Question alone | 33 | 1,706 | 318 | — | — |
| 48 words | 33 | 333 | 1,691 | 540 | 547 |
| 112 words | 33 | 35 | 1,989 | 596 | 581 |
| 224 words | 33 | 0 | 2,024 | 584 | 570 |

The upper limit permits a table of correct answers to the visible inputs. It measures distinguishability on this sample, with no expectation of generalization or savings. Allowing all earlier visible inputs left every limit unchanged. At 48 words there were 334 conflicting inputs among supported groups. More than one input can conflict within a single group. [All splits and both observation rules](../results/thistle_ceiling.csv)

## Would a better choice of sentences help?

For each pair whose answers differ, look for a whole displayed sentence on either side that occurs nowhere verbatim in the other passage, comparing sequences of whitespace words. A group passes the exposure check if every such pair has one. The 331 groups with no required changes satisfy this condition automatically. We also count all pairs to remove that advantage. In the ideal calculation use the label key, allow different sentence subsets in each version and minimize the largest word count over versions, meeting all the requirements together. Every computed finite price has a supporting placement.

| Width | All required differences exposed | Possible with key | Additional groups, percentage points and 95% limits | All pairs exposed, even when answer unchanged | Possible for all pairs |
|---|---:|---:|---:|---:|---:|
| 48 | 1,722 | 2,006 | 284, +13.81 [11.98, 15.75] | 1,573 | 1,993 |
| 112 | 2,022 | 2,057 | 35, +1.70 [1.07, 2.38] | 1,997 | 2,057 |
| 224 | 2,057 | 2,057 | 0 | 2,057 | 2,057 |

[Minimum word counts](../results/thistle_budget.csv) · [Exposure and reader comparisons](../results/thistle_summary.csv). All intervals use 10,000 paired draws of 700 passages with every question and edit kept together. The gains use an ideal decision and do not establish achievable improvement.

## Where the reader breaks

Of 1,107 original and scope-edited pairs requiring different verdicts, the development-selected grouped rule behaved as follows.

| Width | Identical displays | No distinguishing sentence | Changed sentence visible | Still gave the same verdict despite visible change | Both answers correct among all 1,107 |
|---|---:|---:|---:|---:|---:|
| 48 | 174 | 175 | 932 | 564 | 279 |
| 112 | 17 | 17 | 1,090 | 701 | 306 |
| 224 | 0 | 0 | 1,107 | 734 | 285 |

At 48 words, the two views differed once despite having no distinguishing sentence. Among the 932 pairs with a visible difference the reader failed to update 60.52% [57.27, 63.88]. Even a changed verdict can be wrong. The 112-word screen gave 21 more fully correct pairs than the 224-word screen. These conditional rates can change as different examples enter the exposed set. They do not measure a causal effect. Regrading reproduced the two earlier selected readers' eight group totals and 144 edit counts. [All edits](../results/thistle_edits.csv)

**Decision.** Test whether the fitting edits can teach an individual passage reader which sentence is liable to change the answer. Grades and other versions are available only in the fitting objective and subsequent assessment. Measure actual changes of verdict separately from visible contrasts. This is exploratory evidence on supplied passages.
