"""What can be preserved when a scientist changes the length of a summary?"""

from .charts import track
from .layout import (
    RUST,
    SKY,
    SLATE,
    U,
    row,
)


def ladder(b):
    y = b.section(
        "ladder",
        "B   /   Scientific writing      01",
        "Keep the first words in view",
        "Give a reader a short finding, then its contributions, then the context of the abstract. Each screen keeps every earlier address. The writer can add text on either side.",
        0,
    )
    y = b.heading(y, "Use each possible edit as a measurement")
    y = b.par(
        y,
        "Pick candidate quotations at each size. A model predicts how the match to a reference would change if one candidate replaced another. Around a loop the changes should add to zero. A gradient flow brings them as close to agreement as a weighted least-squares fit allows. Its equilibrium gives a score for every candidate.",
    )
    y = b.par(
        y + 3,
        "On 384 development papers we selected a combination of that solution and ordinary predictions. We also selected a direct model with the same candidates and comparison features. Both readers choose a compatible triple. Only training and grading use references.",
    )
    y = b.heading(y + 12, "ROUGE-L F1 on 1,044 additional papers from 2025")
    data = [["Method", "48 words", "112 words", "224 words", "Mean"]]
    for key, label in [
        ("old_local", "Earlier local reader"),
        ("word_strict", "Word selection"),
        ("edit_direct", "Direct comparison"),
        ("edit_selected", "Projected mixture"),
        ("edit_same_free", "May replace words"),
        ("edit_oracle", "Best with references"),
        ("edit_oracle_free", "Best, may replace words"),
    ]:
        r = row("ladder_test", group="main", method=key)
        data.append(
            [label] + [f"{100 * float(r[z]):.2f}" for z in ("short", "medium", "long", "macro")]
        )
    y = b.table(y - 2, [U - 327, 79, 86, 86, 76], data, emph=(4,), height=23, pt=9.4)
    y = b.note(
        y + 14,
        "Both reference rows use the same proposals. Allowing the projected mixture to start over at each length lost 44.14 earlier word addresses per paper across two transitions. The nested version lost none.",
    )
    y = b.callout(
        y + 7,
        "The direct comparison decides the claim",
        "The projected mixture gained 2.76 points [2.49, 3.03] over the earlier reader. The gap to the direct choice was 0.07 [-0.04, +0.18]. A separate 176-paper transfer sample favored the direct method by 0.17, also uncertain. The specific advantage of projecting remains open.",
    )
    b.stop(y)
    b.foot(
        "SciZoom   /   ladder_test.csv   /   ladder_test_diff.csv   /   LADDER.md   /   Theory 117-122"
    )


def changes(b):
    y = b.section(
        "changes",
        "B   /   Scientific writing      02",
        "Fewer comparisons can take longer",
        "A model can skip an edit when even its largest possible correction cannot affect the chosen summary. We tested the idea on a separate reader with a strict limit on each correction.",
        2,
    )
    y = b.heading(y, "Which predictions should we buy?")
    y = b.par(
        y,
        "Start with a cheap estimate. Compute how much each unknown edit could change the choice between the current plan and the strongest challenger. Buy the most consequential edits. When the choice can no longer change, return the winning quotations. Resolve close numerical calls with the complete model.",
    )
    data = [["Calculation", "Edits scored", "Plans unchanged", "Seconds"]]
    for key, label in [
        ("direct", "Initial score"),
        ("full", "Every edit"),
        ("step32", "Buy 32 at a time"),
        ("step128", "Buy 128 at a time"),
        ("screen", "Single elimination pass"),
    ]:
        t = row("edit_cost_test_summary", group="main", method=key)
        data.append(
            [
                label,
                f"{int(t['observed']):,}",
                f"{int(t['unchanged']):,}",
                f"{float(t['total']):.2f}",
            ]
        )
    y = b.table(y + 5, [U - 313, 101, 124, 88], data, emph=(2,), height=25)
    y = b.note(
        y + 14,
        "The target is the complete clipped reader on 1,044 papers. All methods start after the common input features are ready. Each pays its own direct predictor, comparisons, selection and final solve.",
    )
    y = b.heading(y + 14, "Where the time goes")
    y = track(
        b,
        y + 2,
        [
            (label, float(row("edit_cost_test_summary", group="main", method="step32")[key]), color)
            for label, key, color in [
                ("Initial prediction", "direct", SLATE),
                ("Small comparison calls", "changes", RUST),
                ("Selection and solve", "overhead", SKY),
            ]
        ],
        6,
    )
    y = b.par(
        y,
        "With 32 at a time, we skipped 63.48% of comparisons and spent 32% more time. Small calls failed to use the hardware as effectively. A large batch and a cheap approximate answer are two different alternatives to an adaptive calculation.",
    )
    y = b.callout(
        y + 6,
        "When the same view is opened again",
        "The completed address plans take 105,748 bytes, alongside 38.7 MB of normalized source. Opening plans took about 85 ms. Selecting 3,132 views from open plans took about 9 ms. Looking up ready-made replies in memory was faster still.",
    )
    b.stop(y)
    b.foot(
        "edit_cost_test_summary.csv   /   edit_cost_test_diff.csv   /   ladder_cards.csv   /   EDIT-COST.md"
    )


def subview(b):
    y = b.section(
        "subview",
        "B   /   Scientific writing      03",
        "A better estimate inside a quotation",
        "We found 919 more eligible papers, disjoint from all 19,935 used earlier. We predicted what each piece of an extract would contribute before examining the new references.",
        0,
    )
    y = b.heading(y, "Give a repeated word credit only once")
    y = b.par(
        y,
        "Divide the proposed extract into blocks of eight words. Assign each block the most reference terms it can match in order on its own. Link two blocks by the credit that would be counted twice, conditional on what is between them. The sum of the blocks less their internal links recovers the ordered match for every continuous sublist.",
    )
    y = b.par(
        y + 4,
        "A neural model learns these values on training articles. Both it and the control see the same inputs. One learns all the intermediate responses. The other only sees how good each full candidate was. Smaller errors are better in the table below.",
    )
    y = b.table(
        y + 6,
        [U - 342, 112, 112, 118],
        [
            ["Target", "Intervals", "Whole only", "All intervals"],
            ["Short message", "76,033", "5.86", "5.79"],
            ["Contributions", "2,447,965", "5.72", "5.08"],
            ["Abstract", "13,739,569", "3.18", "2.08"],
        ],
        emph=(3,),
        height=25,
    )
    y = b.note(
        y + 14,
        "Absolute error in contribution points. Each sublist earns twice its ordered matches divided by the combined length of the full offer and reference. Many sublists belong to the same paper.",
    )
    y = b.heading(y + 15, "Did the summaries improve?")
    data = [["Reader", "Short", "Medium", "Long", "Mean"]]
    for key, label in [
        ("direct", "Earlier direct choice"),
        ("control", "Matched new control"),
        ("subview", "All intervals"),
    ]:
        t = row("subview_summary_remaining", panel="remaining", method=key)
        data.append(
            [label] + [f"{float(t[k]) * 100:.2f}" for k in ("short", "medium", "long", "macro")]
        )
    y = b.table(y - 1, [U - 307, 75, 82, 75, 75], data, height=22)
    y = b.callout(
        y + 12,
        "A 35% reduction in long-interval error did little for final ROUGE-L",
        "The mean difference versus the matched control was -0.01 points [-0.11, +0.09], adjusted for three comparisons. What if we use the forecast where it can change an intermediate choice?",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "SUBVIEW.md   /   subview_summary_remaining.csv   /   919 papers from 2021-23   /   Theory 263-265"
    )


def quotes(b):
    y = b.section(
        "quotes",
        "B   /   Scientific writing      04",
        "A qualification must arrive in time",
        "Imagine that the first screen shows an improvement, while “only in the small sample” appears several steps later. Keeping every earlier word still lets an incomplete claim appear.",
        0,
    )
    y = b.heading(y, "Wait until the required words fit")
    y = b.par(
        y,
        "Each paper now has one fixed long extract. At every eight-word increment of available space, check whether chosen words require others. The display can wait, then add all of them together. Forbidding cuts through quotations makes another constraint visible.",
    )
    y = b.table(
        y + 5,
        [U - 256, 86, 84, 86],
        [
            ["What can enter the view?", "Words", "Empty", "Credit"],
            ["One more block at a time", "101.67", "0.00%", "16.49"],
            ["Blocks with protected terms", "101.07", "0.03%", "16.39"],
            ["Intact quotes on block grid", "39.35", "34.65%", "7.36"],
            ["Intact quotes at real boundaries", "92.48", "3.16%", "15.25"],
            ["Also allow separate quotations", "93.63", "1.32%", "16.05"],
        ],
        height=25,
        emph=(5,),
    )
    y = b.note(
        y + 14,
        "Average words shown, empty intermediate screens and match contribution under a fixed final denominator, across 919 long extracts. An intact quotation in this study may itself be a sentence fragment.",
    )
    y = b.heading(y + 15, "Which changes made the difference?")
    y = b.par(
        y,
        "Before protection, 47.33% of long offers had an intermediate screen that omitted a required word. All measured violations disappeared when we enforced the rules at every stop. These rules cover a list of markers. They cannot establish that the quotation is faithful.",
    )
    y = b.par(
        y + 4,
        "The largest loss came from requiring both intact quotations and boundaries divisible by eight. Allowing the actual quotation lengths gained 7.90 contribution points [7.47, 8.31]. Separate locations added another 0.80 [0.66, 0.94]. Both intervals account for the four structural comparisons.",
    )
    y = b.callout(
        y + 7,
        "The smallest useful unit sets a limit",
        "Each short offer contained one quotation. A display that keeps it whole has nothing to show until the entire quotation fits. The product needs a separately written overview or a clear indication of how much space the first quotation requires.",
    )
    b.stop(y)
    b.foot(
        "ROUTE.md   /   QUOTES.md   /   closure_summary_remaining.csv   /   quotation_summary_remaining.csv"
    )


def subsets(b):
    y = b.section(
        "subsets",
        "B   /   Scientific writing      05",
        "What an interval cannot tell us",
        "Suppose the offered words are a, b and c. The hidden reference is either cab or acb. Every continuous piece has the same ordered match length for both references.",
        0,
    )
    y = b.heading(y, "Try asking for two separated words")
    data = [
        ["Offer", "a", "b", "c", "ab", "bc", "abc", "ac"],
        ["Reference cab", "1", "1", "1", "2", "1", "2", "1"],
        ["Reference acb", "1", "1", "1", "2", "1", "2", "2"],
    ]
    w = 52
    y = b.table(y, [U - 7 * w] + [w] * 7, data, height=26)
    y = b.note(
        y + 13,
        "In the last column the reader omits b. The words a and c now appear in reference order only in acb. No number of extra continuous measurements on this source distinguishes the two cases.",
    )
    y = b.heading(y + 14, "What the reader assumes")
    y = b.par(
        y,
        "Represent credit as a visit to a quotation followed by possible transitions to later ones. Keep track of which quotation was visited last. This supplies one consistent value for every subset. It assumes that the latest visit carries all information needed about the next transition.",
    )
    y = b.par(
        y + 4,
        "Even given every true interval response, the resulting order earned 17.47 contribution points on long extracts, below 18.69 with every true subset score. The extra computation for an exact order grows exponentially. The largest of these extracts had 16 quotations.",
    )
    y = b.heading(y + 15, "Teach four identical-size models different targets")
    y = b.table(
        y - 2,
        [U - 285, 90, 81, 114],
        [
            ["Training signal", "Medium", "Long", "Long error"],
            ["Final offers only", "17.80", "15.74", "3.92"],
            ["Quotation paths", "17.98", "16.05", "2.87"],
            ["Direct subset prediction", "17.99", "15.92", "2.67"],
            ["Paths with subset labels", "18.00", "16.04", "2.70"],
        ],
        emph=(2,),
        height=23,
    )
    y = b.note(
        y + 14,
        "The path model gained 0.13 on long displays [0.04, 0.23] over the direct subset model. The latter had smaller prediction errors. The two were tied on medium displays. Three of six planned tests passed.",
    )
    b.stop(y)
    b.foot(
        "A counterexample and tests   /   QUOTES.md   /   sets_diff_remaining.csv   /   Theory 271-274"
    )
