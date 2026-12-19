"""Measure the value of asking again, then the limits of exact quotation search."""

from .layout import BOLD, GRAY, MONO, RUST, SANS, SKY, SLATE, TEAL, L, R, U, row

TOPIC = "Y   /   How many answers to return      "


def whole(u):
    return f"{int(u):,}"


def another(b):
    y = b.section(
        "whoagain",
        TOPIC + "01",
        "Who needs a second opinion?",
        "We sent 392 questions to a specialist. Of these, 363 required a list of answers. That sounds like a good way to spend the budget, until we look at how well the first reader already did on those lists.",
        2,
    )
    y = b.heading(y, "Exact-match F1 on 653 list questions")
    for group, caption in (
        ("chosen_multi", "Sent to specialist"),
        ("other_multi", "Stayed with first reader"),
    ):
        a, c = [row("referral_type", view=group, rule=k) for k in ("local", "specialist")]
        old, new = (float(v["em_f1"]) for v in (a, c))
        b.label(L, y + 7, caption, 9.7, BOLD)
        b.label(L, y + 21, f"{a['n']} questions", 8.5, SANS, SLATE)
        x = L + 160
        bw = U - 218
        for offset, value, color in ((0, old, SKY), (15, new, TEAL)):
            b.box(x, y + offset - 3, bw, 10, GRAY)
            b.box(x, y + offset - 3, bw * value, 10, color)
            b.label(R, y + offset + 6, f"{value:.2%}", 9.7, BOLD, color, "right")
        y += 41
    b.label(L, y, "First reader", 8.8, BOLD, SKY)
    b.label(L + 84, y, "Specialist if used", 8.8, BOLD, TEAL)
    b.label(R, y, "MultiSpanQA   /   public validation", 8.45, MONO, SLATE, "right")
    y = b.par(
        y + 25,
        "The specialist added 1.20 points on the selected lists and would have added 24.18 on the others. Across all 1,959 questions the combined score rose only 0.44 points. The specialist may have seen the public validation material during training.",
    )
    y = b.heading(y + 12, "What if we train all three readers ourselves?")
    y = b.par(
        y,
        "In a separate experiment the initial reader can buy two extra opinions. We reduce the charge for showing another quotation from 0.50 to 0.20. Pooling correct, returned and required names across all charges gives a single integrated F1.",
    )
    table = [["Strategy", "Questions revisited", "Input tokens", "Integrated F1"]]
    for k, title, n in (
        ("raw", "First reader", 0),
        ("value", "Predicted benefit", 392),
        ("uncertainty", "Uncertainty", 392),
        ("full", "Calibrated ensemble", 1959),
        ("average", "Simple average", 1959),
    ):
        z = row("revision_integral", method=k, panel="expanded", k=n)
        table.append(
            [title, whole(n), whole(float(z["input_tokens"])), f"{100 * float(z['em_f1']):.2f}"]
        )
    y = b.table(y + 2, [U - 330, 131, 103, 96], table, height=22.5, emph=(2,))
    y = b.callout(
        y + 15,
        "The value of changing an answer",
        "The model often recognized when the answer would change. Its correlation with the actual benefit was -0.042. It placed too little value on names that the second opinion proposed removing.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "evidence/REFERRAL.md   /   evidence/REVISION.md   /   referral_type.csv   /   revision_integral.csv"
    )


def intervals(b):
    y = b.section(
        "selectspan",
        TOPIC + "02",
        "A million starts and a million ends",
        "An answer may begin at any word and end at that word or any later one. At a million positions, this gives 500,000,500,000 possible quotations. We can often avoid visiting most of them.",
        1,
    )
    y = b.heading(y, "What information survives in a short record?")
    y = b.par(
        y,
        "A neural reader gives every word two numbers for starting and ending an answer. We sum the weights of collections of disjoint answers, keeping four possible counts separate. A short record can then answer the same question under a different belief about the count.",
    )
    x = L
    for name, value, desc in (
        ("No answers", "0", "Can favor silence"),
        ("One", "1", "Location weight"),
        ("Two", "2", "Location weight"),
        ("Many", "3+", "Location weight"),
    ):
        w = (U - 18) / 4
        b.box(x, y + 1, w, 63, GRAY)
        b.label(x + 10, y + 18, name, 9.3, BOLD, SLATE)
        b.label(x + 10, y + 37, value, 14, BOLD, RUST if value == "0" else TEAL)
        b.label(x + 10, y + 53, desc, 8.05, SANS, SLATE)
        x += w + 6
    y = b.note(
        y + 80,
        "Two offsets and the three conditional probabilities take 32 bytes per retained interval. At a fixed forecast, lowering the display charge can reveal more answers without moving any already visible quotation.",
    )
    y = b.heading(y + 12, "When one nearby interval can rule out another")
    y = b.par(
        y,
        "If a quotation scores below a mixture of two neighboring alternatives for every possible count, we can exclude it from first place. A separate search keeps additional answers that might clear the display charge.",
    )
    table = [
        ["Field at a million words", "First-place tests", "All pairs visited", "Rows", "Payload"]
    ]
    for k, name in (
        ("equal", "Equal scores"),
        ("peaks", "Six peaks"),
        ("random", "Random scores"),
        ("middle", "One change in middle"),
        ("unequal", "Unequal slopes"),
    ):
        z = row("chord_fields", field=k, n=1000000)
        size = int(z["payload"])
        table.append(
            [
                name,
                whole(z["leaders"]),
                whole(z["exact"]),
                whole(z["rows"]),
                f"{size / 1e6:.2f} MB" if size >= 1000 else f"{size} B",
            ]
        )
    y = b.table(y + 3, [U - 337, 97, 96, 72, 72], table, height=22.5, pt=9.0, emph=(4,))
    y = b.callout(
        y + 14,
        "Skipping arithmetic does not guarantee compression",
        "For the middle change, an older rule would examine 250,001,000,000 candidates for first place. The new one checked 500,003. Its saved record still took twice the 16 MB input. Six peaks were the only case of eight to use less space than the endpoints.",
    )
    b.stop(y)
    b.foot(
        "evidence/CENSUS.md   /   evidence/CHORD.md   /   chord_fields.csv   /   THEORY.md §§525 to 526"
    )


def crossings(b):
    y = b.section(
        "switches",
        TOPIC + "03",
        "When local comparisons fail",
        "A concave pattern of endpoint scores defeats the local test on the previous page. If we fix the count forecast first, we can guarantee a fast search for the leading quotation even on that pattern.",
        1,
    )
    y = b.heading(y, "Two starts can trade places at most twice")
    y = b.par(
        y,
        "Compare two possible opening words. As the closing word moves to the right, the first may win, lose and then win again, but the model forbids another reversal. Lists of winners from shorter ranges can therefore be merged without trying every pair.",
    )
    y = b.par(
        y + 3,
        "We proved O(n log²(n + 1)) work and linear working space for one forecast and arbitrary finite endpoint scores in this model, in exact arithmetic. A changed count forecast can require a new search.",
    )
    y = b.heading(y + 12, "Measured work on the concave example at one million words")
    table = [["Forecast", "Pair evaluations", "Slope tests", "Longest list"]]
    for k, title in (
        ("ordinary", "Original"),
        ("count1", "One answer"),
        ("count2", "Two answers"),
        ("count3", "Three or more"),
        ("equal", "Equal nonempty weights"),
        ("few", "Mostly one"),
        ("many", "Mostly three or more"),
    ):
        z = row("crown_queries", n=1000000, field="concave", forecast=k)
        table.append([title, whole(z["scored"]), whole(z["slope_tests"]), whole(z["longest"])])
    y = b.table(y, [U - 305, 114, 97, 94], table, height=22, emph=(5,))
    y = b.note(
        y + 14,
        "These are operations in a search for the best exact interval. The search for other quotations above the price is separate. Neither figure counts neural scoring or time for an end-to-end question.",
    )
    y = b.two(
        y + 15,
        (
            "What happened on real questions?",
            "On 1,574 reserved questions and seven forecasts each, all 11,018 leaders and all 44,072 ordered displays agreed with the earlier method. A simpler check could skip 96.15% of the leader searches.",
        ),
        (
            "What can still go wrong?",
            "On small synthetic problems, rounding changed two leading addresses. An independent interval check corrected both. An integer check agreed with all 13,020 exact tests, including ties.",
        ),
    )
    y = b.note(
        y + 10,
        "For repeated changes on the real questions, the previous menu can be preferable. Just 248 additional rows covered every count forecast. A better theoretical limit does not require changing the practical reader.",
    )
    b.stop(y)
    b.foot(
        "evidence/CROWN.md   /   crown_queries.csv   /   crown_real.csv   /   THEORY.md §§527 to 530"
    )
