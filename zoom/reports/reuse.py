"""Follow the path from an initial answer to further requests."""

from .layout import DARK, LINE, MONO, RUST, TEAL, L, R, U


def prepayment(b):
    y = b.section(
        "prepayment",
        "M   /   Returning to the source      01",
        "When to prepare an answer",
        "A model can mark the most likely answer for each of 34 properties of a short article. Should it process all the articles up front? We gave each of 10,000 questions ten possible sources and charged for every new entry.",
    )
    y = b.heading(y, "Cost from an empty index, in seconds")
    x = L + 156
    u = (R - x - 65) / 21
    for label, creation, service in (
        ("Read even if already known", 0, 14.211),
        ("Check old facts, then read", 0, 9.06514),
        ("Remember requested facts", 0, 8.749),
        ("Remember all 34 per article", 0, 9.03054),
        ("Process all articles first", 16.40749, 3.87114),
    ):
        b.label(L, y + 13, label, 9.1, limit=x - L - 4)
        b.box(x, y + 4, u * 21, 10, LINE)
        if creation:
            b.box(x, y + 4, u * creation, 10, RUST)
            b.label(x + 5, y + 12.5, "16.41  build", 7.6, MONO, "#FFFFFF")
        b.box(x + creation * u, y + 4, service * u, 10, TEAL)
        b.label(R, y + 13, f"{service + creation:.2f}", 9.5, MONO, DARK, "right")
        y += 24
    y = b.note(
        y + 10,
        "An identical 79.51% joint score throughout. Orange is the upfront write. Green includes answering, on-demand writing and serialization. Two passes. Add 0.52 to 0.58 seconds to load each model.",
    )
    y = b.two(
        y + 17,
        (
            "What the library cost",
            "The 100,000 candidate articles included 45,940 distinct sources. Preparing every property created 1,561,960 positions. Once ready, the library served the batch in 3.87 seconds.",
        ),
        (
            "Why a small index won",
            "Earlier training facts covered 12,859 roles directly. Only 574 of 11,543 calls that still needed the writer repeated a property at the same source. Most addresses went unused.",
        ),
    )
    y = b.heading(y + 17, "The same answer at three levels")
    y = b.table(
        y,
        [U - 198, 102, 96],
        [
            ["Already chosen answers", "Total for 10,000", "Output"],
            ["Quoted phrases", "20.95 ms", "2.84 MB"],
            ["Supporting sentences", "44.48 ms", "4.16 MB"],
            ["Complete cited articles", "51.52 ms", "15.75 MB"],
        ],
        emph=(3,),
        height=22,
    )
    y = b.note(
        y + 13,
        "These requests reformat existing answers. Restoring the raw articles to a usable order once added 584.26 ms. The two larger views check the selected phrases against the source.",
    )
    b.stop(y)
    b.foot(
        "evidence/FACT-COST.md   /   fact_apr_dev_live_peak.csv   /   fact_apr_dev_live_peak_zoom.csv"
    )


def upgrade(b):
    y = b.section(
        "upgrade",
        "M   /   Returning to the source      02",
        "Change what an answer can say",
        "A question may involve several actors or several directors. Before paying a larger network to find a better name, check whether the reader is allowed to give a second name.",
        2,
    )
    y = b.heading(y, "Same article selection, different number of values")
    y = b.table(
        y,
        [U - 258, 69, 64, 65, 60],
        [
            ["Small reader", "Seconds", "F1", "Claims", "Joint"],
            ["One value", "8.75", "90.28", "81.18", "79.51"],
            ["Choose from four", "10.97", "91.57", "85.22", "83.48"],
            ["Choose from sixteen", "14.12", "91.59", "85.71", "83.97"],
            ["Local control with sixteen", "14.08", "90.97", "84.89", "83.14"],
        ],
        emph=(2, 3),
        height=23,
    )
    y = b.note(
        y + 14,
        "10,000 distinct April 2Wiki questions. F1 grades the answer. Claims grade all required triples. Joint requires exact agreement on answers, claims and cited sentences together.",
    )
    y = b.par(
        y + 9,
        "Going from one value to a choice of sixteen gained 4.46 joint points [3.59, 5.62]. Restricting that choice to four cost 49 complete answers on net but saved 3.15 seconds.",
    )
    y = b.heading(y + 14, "One value each, a more expensive routing graph")
    y = b.table(
        y,
        [U - 258, 69, 64, 65, 60],
        [
            ["Policy", "Seconds", "F1", "Claims", "Joint"],
            ["Small reader alone", "21.79", "90.30", "81.12", "79.46"],
            ["Upgrade by risk", "44.85", "90.76", "82.48", "80.83"],
            ["Upgrade by joint benefit", "49.69", "90.96", "82.76", "81.20"],
            ["Deep reader alone", "127.01", "91.35", "83.33", "81.75"],
            ["Always upgrade", "137.25", "91.35", "83.33", "81.75"],
        ],
        emph=(3,),
        height=22,
    )
    y = b.note(
        y + 13,
        "Seconds include writes. Loading adds less than a second. The 95% intervals are descriptive, with paired sampling by groups of related titles for quality and by arrival block for speed.",
    )
    y = b.callout(
        y + 9,
        "A narrower advantage than the headline",
        "The joint decision was 2.56 times as fast as deep reading, losing 0.55 joint points [0.18, 1.08]. A simpler risk calculation finished earlier and lost just 0.37 additional points.",
    )
    b.stop(y)
    b.foot(
        "evidence/FACT-COST.md   /   fact_apr_dev_live_many.csv   /   fact_apr_dev_live_switch.csv"
    )


def followup(b):
    y = b.section(
        "second",
        "M   /   Returning to the source      03",
        "When a reader asks again",
        "Someone who asks for the younger of two people might next want the older one. An old answer can mislead. The two dates and a way to verify them are still useful.",
        2,
    )
    y = b.heading(y, "Two different questions about the same sources")
    y = b.par(
        y,
        "We took 10,000 April 2Wiki questions and 10,000 corresponding edits, each linked to the earlier response by its conversation. No second request matched the wording of any original. The reader reused earlier facts on 9,578 of these follow-ups.",
    )
    y = b.table(
        y + 11,
        [U - 270, 58, 65, 72, 75],
        [
            ["Reader", "First", "Second", "With load", "Exact 2"],
            ["Full, start again", "37.62", "20.85", "59.15", "90.89%"],
            ["Full, reuse one fact", "37.62", "20.07", "58.47", "92.99%"],
            ["Full compatible reuse", "37.62", "3.92", "42.31", "93.00%"],
            ["Local with reuse", "36.45", "3.92", "41.06", "92.73%"],
            ["Four options, start again", "11.45", "9.20", "21.22", "90.87%"],
            ["Four options with reuse", "11.45", "3.66", "15.77", "92.49%"],
        ],
        emph=(3, 6), height=23,
    )
    y = b.note(
        y + 12,
        "Each time column is in seconds. First and second exclude loading. Both turns, loading and any save are in the third time column. The full record took 96 ms to save and occupied 4.58 MB.",
    )
    y = b.two(
        y + 14,
        ("The warm gain", "The full writer made 789 additional neural writes instead of 17,129. The second response was 5.32 times as fast [5.07, 5.60]."),
        ("The actual bill", "Paying for both turns and loading cut the ratio to 1.40 [1.38, 1.41]. A local model with the same privileges matched the warm cost."),
    )
    y = b.callout(
        y + 14,
        "Which version would we run?",
        "With one point of tolerance in exact answers, F1 and quotation alignment on both turns, the four-option reader was the cheapest eligible choice. It took 15.77 seconds in total. Starting over missed the quality floor even with the full reader.",
    )
    b.stop(y)
    b.foot("evidence/SECOND.md   /   second_test_clock.csv   /   second_test_effects.csv")


def mixed(b):
    y = b.section(
        "echo",
        "M   /   Returning to the source      04",
        "Similar words, different intent",
        "Changing who is older to who is younger may reverse the answer. Restating a question in completely different words can leave it unchanged. Can the reader tell which just happened?",
        2,
    )
    y = b.heading(y, "Exact answer percentages on the second turn")
    y = b.table(
        y,
        [U - 242, 64, 69, 49, 60],
        [
            ["Rule", "Changed", "Reworded", "Human", "Mixed"],
            ["Copy", "5.52", "85.52", "83.89", "45.52"],
            ["Read from scratch", "88.28", "53.45", "38.93", "70.86"],
            ["Use compatible facts first", "92.41", "53.45", "38.93", "72.93"],
            ["Quora duplicate classifier", "74.48", "78.81", "77.85", "76.65"],
            ["Check operation, then read", "87.36", "83.49", "81.21", "85.42"],
            ["Check operation and facts", "91.49", "83.49", "81.21", "87.49"],
            ["Same test, local writer", "90.34", "83.16", "80.54", "86.75"],
            ["If no facts match, copy", "91.03", "85.52", "83.89", "88.28"],
        ],
        emph=(6,), height=22,
    )
    y = b.note(
        y + 13,
        "435 changes and 2,759 rewordings of the same 435 questions. Mixed gives the two types equal weight per origin. Human covers 149 variants of 77 questions. Actual unbalanced exact score for our rule was 84.47%.",
    )
    y = b.par(
        y + 10,
        "Checking the operation and reusing compatible facts gained 16.63 points [14.63, 18.69] over a fresh read and 10.84 [8.41, 13.43] over the duplicate classifier. The difference from the local writer was 0.74 [-0.90, 2.49]. These intervals adjust for six comparisons.",
    )
    y = b.callout(
        y + 14,
        "The dangerous shortcut",
        "We could not interpret 2,651 rewordings. Keeping the old answer usually worked. All ten unresolved changes also kept the old answer, and all ten were wrong. The same shortcut that raises the average can hide a change of meaning.",
        warm=True,
    )
    b.stop(y)
    b.foot("evidence/ECHO.md   /   echo_grade.csv   /   echo_effects.csv   /   echo_status.csv")
