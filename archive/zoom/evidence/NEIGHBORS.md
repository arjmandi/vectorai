# Can we open one word without reading all its neighbors?

**Yes.** On 1,896 of 1,953 questions the partial reader recovered **all three** ordered lists that a full read of the twelve-byte memory would have produced. That is 97.08%. At eight it made 21,463 detailed comparisons on an average request. A strategy allowed to choose the best fixed number of whole passages, including randomized mixtures, would need 7.62 times as many at that success rate. A strategy already allowed to open individual word matches was much closer.

[Plan](../NEIGHBORS.md) · [Frozen choices](../NEIGHBORS-MENU.md) · [Proof](../THEORY.md#433-exact-work-levels-for-the-partial-support-calculation) · [Outcomes](../results/neighbor_outcomes.csv) · [Matched work](../results/neighbor_frontier.csv) · [Paired uncertainty](../results/neighbor_paired.csv) · [Replication](../REPRODUCE.md#dq-calibrate-partial-readings-against-the-next-winning-passage)

## Change the unit of detail

The [earlier bound](LAST.md) limited any policy that had to read every preceding paragraph in full. At 32 results it ruled out a twofold saving at that study's observed success rate, even for an oracle. A different question is how much of each paragraph a new question must inspect. In the [fine memory](VERTICES.md), every occurrence of a distinct word type in a paragraph has a small correction. Several repeated words of the same type share this correction. Each of the 32 query directions can ask for it independently.

First buy the cheap center scores. Inspect the most promising words in each direction and maintain the highest corrected score seen. Stop when the next cheap score falls far enough below that value. Each scored paragraph has a guaranteed lower bound. If a hidden correction was unexpectedly large, the estimate can still be wrong.

Suppose the three best full scores in a book are 7, 5 and 1. To get the first two in the right order we could stop with lower bounds of 6 and 2. Those already beat the next true values of 5 and 1. We can check this **during calibration** and find a price for all the wins at once. Future requests never see the next true score. There is a second, easier version of this comparison for reaching a shorter intermediate list.

## The observed gain

We chose a [two-stage rule](../results/neighbor_choices.csv) on 749 questions from eight other editions. Start with 22, 58 or 234 paragraphs. Inspect at a price of $1741/65536$ per direction, promote twice the requested number of passages, and finish those at $4645/65536$. Reuse previous purchases. The tests below cover 20 familiar editions of 19 works. The full finite lookup agreed with the earlier expanded top 32 on every question.

| Requested | Exact order | Correct despite an inexact returned score | Mean detailed pairs | Different incidence records touched | All marked sources, partial / full |
|---|---:|---:|---:|---:|---:|
| 3 | 1,930 | 7 | 7,993 | 1,023 | 489 / 491 |
| 8 | 1,943 | 17 | 21,463 | 2,648 | 615 / 615 |
| 32 | 1,920 | 32 | 85,851 | 10,035 | 822 / 822 |

The sufficient event predicted 1,892 joint successes. All succeeded. Another four succeeded without it. Equal weighting by work gives 97.04% joint recovery with a family-adjusted interval of **95.91% to 97.97%**. These are paired bootstrap results, not a population guarantee. The independent [live implementation](../native/neighbor_live.cpp) agreed with the trace on all **17,577** policy, size and request combinations. It used the cached query directions for this check, accessed corrections only as needed and reproduced both the charges and the returned scores. [Checks by edition](../results/neighbor_test_checked.csv)

No earlier passage disappeared during expansion of the primary reader. The order of earlier results changed 19 times on expansion to eight and six times on expansion to 32. Forcing the initial order reduced agreement to 1,925 at eight and 1,896 at 32. In these data the union of purchases across all three levels cost exactly the final level. The second shortlists are not required to nest on a new question.

## Which alternative matters?

Each entry below is a ratio of detailed comparisons, alternative divided by the live rule. All alternatives must meet or exceed the live rule's exact success count **at that size in expectation**. The first challenge permits any fixed whole-passage prefix. The second adds 39 calibrated two-stage or single-stage choices for how many words to open in each direction, including duplicate settings. The last also permits the selected plans using a band around the highest cheap score. These comparisons use hindsight and include mixtures between policies.

| Results | Whole prefixes | Add fixed word counts | Also allow the cheap band | Same last comparison for distinct records |
|---|---:|---:|---:|---:|
| 3 | 8.26× | 2.04× | 1.27× | 1.09× |
| 8 | 7.62× | 2.17× | 1.62× | 1.19× |
| 32 | 4.49× | 1.91× | 1.02× | 0.98× |

The best calibrated band in the primary comparison reproduced **1,911** joint lists, 15 more than the live rule. At eight it made 27,015 comparisons, of which the live version saved about one in five. The simpler band had two fewer exact eights. This small gap explains why a matched mixture is more expensive than the band on its own. Across works the fitted band to live ratio was **1.26× [1.23, 1.28]** and the fixed-slot to live ratio was 2.11× [1.84, 2.41]. A single-stage live read used 51,304 comparisons at eight. Much of the gain comes from allowing a second shortlist.

## What was paid and what remains

Both book records and one shared dictionary cost **87.11 MB** on disk. Their two unpacked search structures occupied 457.69 MB of numerical arrays, before question processing, runtime objects and workspace. The original encoder weights and tokenizer add 134.32 MB on disk. Exact quotations still need text. The initial coarse and fine projections, the identity of each candidate word and the first ranking are outside the interaction count. Even the partial rule touched some context in all 58 proposed passages on average. A direct, contiguous read can do many comparisons at once. The [fresh-call experiment](../NEIGHBORS-LIVE.md) charges for this difference.

At eight and 32 the partial policy preserved the complete-evidence result on **every** request. This includes the failures. On 509 requests for four pieces of evidence it found all four in eight results **zero times** and in 32 results only 24 times. Agreement with a finite scoring function addresses efficiency. It leaves the main quality problem untouched.

## Do those saved comparisons make the reader faster?

**Only against some alternatives.** We ran 31,248 fresh requests, twice per method and question, reversing the service order on one CPU thread. Every request included the real question encoder and returned the UTF-8 bytes for the eight paragraphs. Fresh query coordinates, all eight service rankings per request and all partial charges matched the expected results in the [independent replay](../results/neighbor_test_verification.csv).

| Reader | Correct orders | Complete | Mean pairs | Fine ms | After encoding ms | Total ms |
|---|---:|---:|---:|---:|---:|---:|
| Entire fine memory | 1,953 | 615 | 6,033,045 | 5.381 | 5.402 | 14.180 |
| Coarse alone | 3 | 576 | 0 | <0.001 | 0.695 | 9.472 |
| First 34 full | 1,909 | 614 | 114,902 | 0.517 | 1.210 | 9.982 |
| First 55 full | 1,947 | 615 | 180,932 | 0.579 | 1.275 | 10.048 |
| First 58 full | 1,947 | 615 | 190,128 | 0.587 | 1.281 | 10.058 |
| **Live correction** | **1,943** | **615** | **21,463** | **1.506** | **2.205** | **10.999** |
| Cheap band | 1,941 | 615 | 27,015 | 1.205 | 1.901 | 10.675 |
| Fixed ranks | 1,940 | 615 | 44,867 | 2.312 | 3.006 | 11.768 |

The [service table](../results/neighbor_service.csv) averages requests. A separate [paired comparison](../results/neighbor_intervals.csv) weights works equally and adjusts six intervals together. For a competitive whole-passage control the ratio of 55 full to live was **0.385 [0.324, 0.459]** in the detailed step and **0.915 [0.901, 0.928]** overall. For the cheap band, the same ratios were 0.801 [0.772, 0.833] and 0.971 [0.964, 0.977]. For fixed ranks they were 1.541 [1.496, 1.596] and 1.071 [1.061, 1.078]. The 55-passage comparison used an endpoint obtained with the test success rates. Reading all 58 first-stage passages reaches the same conclusion without that selection.

The full read of 58 passages paid almost nine times as many detailed comparisons as the partial rule yet was faster. Partial access still requires preparing lookups, finding contenders, sorting some of them and scanning candidates again. These measurements establish the net cost of this implementation. They do not assign each operation its own causal share.

Preparing both records took about 1,649 seconds across all editions in the [earlier writing measurements](../results/last_test_costs.csv), with other work present. Full and partial readers of the same shortlist need the same records. The [measured loading costs](../results/neighbor_test_calls.csv) for the coarse and partial arrays totaled 1.62 seconds. The 81.17 MB of book records and [140.26 MB of shared model and table files](../results/neighbor_test_hardware.csv) exclude the original text. The 457.69 MB of active arrays count one copy of each required structure. Comparing every method in one process used additional copies.
