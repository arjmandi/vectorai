# Can we fix the answer once the opening words have been chosen?

[Protected choices](../DOGWOOD.md) · [Whole-book upper bound](../IRONWOOD.md) · [Duplicate text](../BANYAN.md) · [Earlier book study](ACACIA-BOOKS.md)

**Very little room remains if all the proposed words must stay.** On 60 familiar books, a perfect selector given the answer key and the whole source could add at most three hits at 48 words and four at 112 words. Both upper bounds fall short of the earlier direct controls. This is a limit on improving one particular draft. The actual task allows choosing a better draft *before* a reader sees it.

| Complete marked phrases among 1,800 questions | 48 words | 112 words | 224 words |
|---|---:|---:|---:|
| Original joint forecast, before correction | 782 | 1,139 | 1,290 |
| Corrected choice that protects all original strings | 782 | 1,139 | 1,294 |
| Best possible in that protected menu | 783 | 1,140 | 1,297 |
| Whole-book upper bound, keep every original position | 785 | 1,143 | 1,303 |
| Whole-book upper bound, permit repeated literal copies | 785 | 1,143 | 1,303 |
| Replace up to four draft positions at each width, given answers | 795 | 1,149 | 1,306 |
| Replace up to eight, given answers | 823 | 1,174 | 1,317 |
| Unlimited draft revisions, given answers | 1,185 | 1,479 | 1,498 |
| Best registered controls by width, without answers | 788 | 1,157 | 1,302 |

Each oracle entry is an upper bound for **one width**. The best examples at different widths need not form a single policy. All revised paths are nested and retain any selected sentence containing a recognized cue in full. This safeguard alone does not establish semantic accuracy.

## Where the losses arise

* [Choices](../results/dogwood_test_changes.csv). The protected rule changed 222, 143 and 209 displays. No hit was lost. All four extra hits came at 224 words. Against the 23,338 registered choices, the [mean difference](../results/dogwood_test_pairs.csv) was −0.59 percentage points [−1.15, −0.44]. Against the broader follow-up pool, which includes other corrected policies, the best counts became 790, 1,157 and 1,305.
* [All source positions](../results/ironwood_test_totals.csv). For the original draft and registered competitors, **five** was the minimum allowed number of replacements per width for all three oracle counts to reach the direct counts. The [central 95% of estimates](../results/ironwood_test_thresholds.csv) was four to nine with controls reselected in 10,000 paired book draws. This measures freedom to redesign a draft, never permission to withdraw a word after display.
* [Repeated strings](../results/banyan_test_totals.csv). The solver checked 931 additional cases. Forced requirements excluded 928. Searching the remaining three also yielded no gain. Moving an identical fragment elsewhere could change its context and would need an independent integrity check in a reader.

All results are exploratory. Each level keeps the full 1,800 including unavailable phrases. The [position proof](../THEORY.md#1040-how-much-of-a-nested-starting-path-must-change-to-cover-an-extra-phrase) and [literal proof](../THEORY.md#1042-can-moving-a-quotation-preserve-every-possible-earlier-hit-in-an-entire-book) concern the stated display rules. Changing model size or numerical resolution alone cannot exceed these limits while keeping those rules and that draft.
