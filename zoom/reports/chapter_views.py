"""Reading with a purpose and preserving what an earlier view has shown."""

from .layout import BOLD, RUST, SLATE, TEAL, WHITE, L, U

TOPIC = "AM   /   Finding a chapter      "


def purpose(b):
    y = b.section(
        "chapter_purpose",
        TOPIC + "01",
        "Find the chapter or tell its story?",
        "A name can point to the chapter in which it first appears. A passage describing a decision can tell us more about what happened. Which do we want to see in the first 64 words?",
        0,
    )
    y = b.two(
        y,
        (
            "Recognize the event",
            "A reader has a human description. Compare its MiniLM vector with every chapter's displayed text from the same book. Credit the correct chapter, splitting ties.",
        ),
        (
            "Cover the account",
            "How many of the description's words occur in the same order in the display? ROUGE-L combines that count with the two lengths. Neither test measures how well a person understood the chapter.",
        ),
    )
    y = b.heading(y + 17, "How likely are two chapters to be confused?")
    y = b.par(
        y,
        "Predict which words a person might mention. For each rival chapter, let the remaining overlap shrink exponentially with each new clue. Favor a passage if it helps separate rivals whose descriptions are still similar.",
    )
    y = b.table(
        y + 6,
        [172, 65, 65, 65, 66, U - 433],
        [
            ["Identification, %", "64", "144", "256", "Mean", "ROUGE-L"],
            ["Earlier specialist", "37.57", "44.91", "57.29", "46.59", "14.03"],
            ["Freeze first scores", "34.39", "44.09", "51.26", "43.25", "11.83"],
            ["One use per clue", "43.78", "46.05", "52.03", "47.29", "11.90"],
            ["Keep 35% each time", "46.75", "52.71", "55.18", "51.55", "12.13"],
            ["Whole chapter", "63.49", "63.49", "63.49", "63.49", "9.81"],
        ],
        emph=(4,),
        height=22,
    )
    y = b.note(
        y + 16,
        "The three budgets count words. The uncapped chapter averaged 2,679 words. An independent process scored all 949 accounts after we recorded the displays for 467 chapters of 15 familiar test books. Each book carries equal weight.",
    )
    y = b.callout(
        y + 10,
        "An important secondary result",
        "Keeping some credit for repeated clues helped identification. It still lost on ordered overlap at every width. The primary one-use rule gained 0.70 identification points against the best earlier method with a wide interval of [-5.90, 7.43].",
    )
    b.stop(y)
    b.foot("PORTRAIT.md   /   BookSum chapter descriptions   /   THEORY section 711")


def retain(b):
    y = b.section(
        "chapter_retain",
        TOPIC + "02",
        "What survives when we zoom in?",
        "Start with an earlier specialist's selection. Preserve at least half of its lexical occurrences at each width. Spend the remaining space on useful clues. Make every selected passage stay visible at all larger widths.",
        0,
    )
    y = b.heading(y, "Two kinds of preservation")
    y = b.par(
        y,
        "Keeping half of another writer's choices is a promise about what a view contains. Keeping every word from one's own earlier view is a promise about how it changes. Both refer to original positions, so a repeated name elsewhere cannot replace a missing quotation.",
    )
    y = b.table(
        y + 6,
        [90, 90, 99, 101, U - 380],
        [
            ["Words", "Kept, %", "Specialist", "New reader", "Overlap change"],
            ["64", "82.36", "37.57", "42.44", "-0.18"],
            ["144", "87.15", "44.91", "47.23", "-0.04"],
            ["256", "91.83", "57.29", "57.57", "-0.04"],
        ],
        emph=(1,),
    )
    y = b.note(
        y + 15,
        "Kept is the aggregate share of the specialist's lexical occurrences on display. The central columns give the percentage of accounts assigned to the right chapter. The final column measures change in ordered overlap points.",
    )
    y = b.heading(y + 19, "Which chapters became easier to identify from 64 to 256 words?")
    x = L
    for name, n, color in [("Improved", 155, TEAL), ("Tied", 262, SLATE), ("Declined", 50, RUST)]:
        w = U * n / 467
        b.box(x, y, w, 26, color)
        b.label(x + w / 2, y + 17, f"{n}", 10.1, BOLD, WHITE, "center")
        b.label(x + w / 2, y + 43, name, 9.0, BOLD, color, "center")
        x += w
    y = b.par(
        y + 69,
        "Across books, identification rose 15.13 points [7.48, 22.50] with width. Despite preserving every earlier word, 50 chapters became harder to identify. Ordered overlap declined on 88. Adding text can distract a reader or help the wrong rival.",
    )
    y = b.callout(
        y + 10,
        "The joint goal still failed",
        "Against the specialist the mean change in identification was +2.49 points [-1.22, 7.32]. We asked for four. The mean change in ordered overlap was -0.09 points, within the permitted loss of half a point.",
        warm=True,
    )
    b.stop(y)
    b.foot("EMPHASIS.md   /   Paired resampling of 15 books   /   THEORY sections 714 and 715")


def context(b):
    y = b.section(
        "chapter_context",
        TOPIC + "03",
        "What does this passage add?",
        "A passage about a wedding could add little if an earlier excerpt already described it. During training we can ask what would happen if just this passage were inserted or removed, keeping all other words in order.",
        0,
    )
    y = b.heading(y, "A match can get longer and a score can still fall")
    y = b.par(
        y,
        "Imagine a ten-word account. A ten-word excerpt matches six words in order. Adding ten more words gives one new match. The score falls from 2 × 6 / 20 to 2 × 7 / 30. The new match did not pay for the added length.",
    )
    y = b.table(
        y + 7,
        [135, 117, 129, U - 381],
        [
            ["Training width", "Mean length", "New matches", "Negative effects"],
            ["64", "63.87", "58.67%", "10.47%"],
            ["144", "143.51", "41.44%", "22.26%"],
            ["256", "254.06", "30.81%", "39.63%"],
        ],
        emph=(3,),
        height=25,
    )
    y = b.note(
        y + 16,
        "New matches are relative to the units scored alone. The final column counts units whose mean effect on ordered F1 was negative. We compared 27,783,567 additions or removals across 3,177 fitting chapters in 128 books.",
    )
    y = b.heading(y + 16, "Reuse both halves of a match")
    y = b.par(
        y,
        "Keep a table of optimal matches to every prefix of the description. Build the analogous table in reverse for suffixes. At each change, combine them at the best split of the description. The unaffected suffix then needs no replay.",
    )
    y = b.table(
        y + 5,
        [227, 140, U - 367],
        [
            ["57,950 changes in 24 chapters", "Starting with words", "With codes"],
            ["Two integer tables", "421.79 ms", "413.29 ms"],
            ["Bits with replay", "33.25 ms", "26.59 ms"],
            ["Bits on both sides", "15.12 ms", "8.17 ms"],
        ],
        emph=(3,),
        height=21,
    )
    y = b.note(
        y + 14,
        "All answers agreed. Matched medians over five rounds. The 2.20× speed advantage covers one step in preparing training labels. On sparse examples replay could still win.",
    )
    b.stop(y)
    b.foot("DISTINCTION.md   /   SPLICE.md   /   THEORY sections 741 and 742")


def competition(b):
    y = b.section(
        "chapter_rivals",
        TOPIC + "04",
        "What if the wrong chapter wins?",
        "An excerpt about one wedding could attract a reader looking for another. We estimated how much each passage helps its own chapter and how much it interferes with every other one.",
        0,
    )
    y = b.heading(
        y,
        "A result that reversed on test books",
        "Using the exact change in competition gained 6.79 identification points over the specialist on 19 validation books. We kept that rule. Its average change on 15 test books was -0.43 points [-3.49, 3.17]. The automatic reader and the writer's predictions disagreed.",
    )
    y = b.table(
        y + 7,
        [92, 130, 130, U - 352],
        [
            ["Words", "Identification", "Ordered overlap", "BM25 identification"],
            ["64", "+4.85", "+0.30", "+3.35"],
            ["144", "-0.56", "+0.39", "+6.43"],
            ["256", "-5.58", "+0.27", "+6.76"],
            ["Mean", "-0.43", "+0.32", "+5.51"],
        ],
        emph=(3,),
        accent=RUST,
        height=22,
    )
    y = b.note(
        y + 15,
        "Changes from the earlier specialist, in points. MiniLM uses learned sentence vectors. BM25 uses word matches. The apparent benefit depends strongly on who is looking.",
    )
    y = b.heading(y + 17, "What happened with the same predicted account?")
    y = b.table(
        y - 5,
        [218, 136, U - 354],
        [
            ["How to value a passage", "Identification", "Ordered overlap"],
            ["Match its own chapter only", "49.28", "14.49"],
            ["First derivative of competition", "48.75", "14.35"],
            ["Exact change in competition", "46.16", "14.35"],
            ["Restart at each width", "48.06", "14.38"],
        ],
        emph=(1,),
        height=22,
    )
    y = b.callout(
        y + 13,
        "What the restart cost",
        "Starting again gained 1.90 points of identification [0.29, 3.73]. It dropped 2,290 previously visible words at the middle level and 2,081 more at the last. Can we plan the longer account first and keep all those promises?",
    )
    b.stop(y)
    b.foot("DISTINCTION.md   /   THEORY section 743   /   Secondary comparisons are exploratory")
