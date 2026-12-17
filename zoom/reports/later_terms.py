"""Variable neural reading, exact delayed allocation and measured time."""

from .layout import BOLD, GRAY, MID, RUST, SLATE, TEAL, L, R, U, row

TOPIC = "AV   /   Predicting unread locations     "


def two_prices(b):
    y = b.section(
        "paid_amount",
        TOPIC + "01",
        "Two costs for each passage",
        "Even the cheaper estimate takes work. Our first three-read method spent 41 seconds calculating forecasts. We can often rule out an entire region before predicting which phrases inside it matter.",
        0,
    )
    y = b.heading(
        y,
        "1. Decide how much neural evidence to buy",
        "Rank all 32 locations by their first score. A joint model may refine the score by reading a neighborhood together with the question. Limit the increase to two log units. For an unread passage, keep the first score. Convert scores to nonnegative integer credits as before.",
    )
    y = b.two(
        y + 16,
        (
            "Choose all at once",
            "Take at least one and at most eight. Keep passages within 2.25 log units of the highest initial score. This requires only one batch of neural requests.",
        ),
        (
            "Buy a second group",
            "Read the top candidate. Keep all remaining candidates within 1.25 units of its capped score, up to eight in total. The second group can be empty.",
        ),
    )
    y = b.callout(
        y + 4,
        "The policy selected on 16 validation books",
        "After every observation, check whether the next initial score falls more than 1.50 units below the best capped score seen. Stop there or at eight observations. The typical request on the 60 evaluation books needed two.",
    )
    y = b.heading(
        y + 26,
        "2. Decide which credit distributions to expand",
        "A credit total says nothing about which of the possible phrases might be the one we want. Locating them takes another prediction. Use the actual model response at a paid site, or punctuation and query clues at an unpaid one.",
    )
    y = b.par(
        y + 7,
        "First allow an unresolved region to earn its entire credit on any window it touches. Solve for the best nested windows. Expand only the unresolved regions that earn credit there. Repeat. The bound never increases and a region needs at most one expansion.",
    )
    y = b.par(
        y + 7,
        "Eventually the best optimistic plan uses no unresolved credit. Its value is now exact. An earlier tie or a better plan would also have been at least that competitive in the optimistic calculation. Neither can have been missed.",
    )
    y = b.callout(
        y + 5,
        "The guarantee belongs to the new estimate",
        "Changing the forecast at an unread region changes which answer can win. Delaying the evaluation of a fixed forecast leaves that answer intact.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "DEFER.md   /   THEORY.md sections 809 and 810   /   Settings selected on 480 prior questions"
    )


def cost_frontier(b):
    y = b.section(
        "paid_frontier",
        TOPIC + "02",
        "How much evidence survived?",
        "The selected rule bought 4,484 observations instead of 10,312 and found 23 fewer complete matches. Buying in two rounds recovered 12 of that net difference for 235 extra observations.",
    )
    y = b.heading(y, "Joint input and evidence on 1,800 questions")
    table = [["Rule", "Input", "48", "112", "224", "Hits"]]
    table.append(["Earlier adaptive", "1,609,839", "669", "947", "1,120", "2,736"])
    for k, title in [
        ("initial_1_8_9", "One round"),
        ("second_1_8_5", "Two rounds"),
        ("next_1_8_6", "After each read"),
        ("fixed0", "No joint calls"),
        ("fixed2", "Fixed two"),
        ("fixed3", "Fixed three"),
        ("fixed4", "Fixed four"),
        ("fixed5", "Fixed five"),
    ]:
        z = row("defer_summary", method=k)
        table.append(
            [title, *[f"{int(z[t]):,}" for t in ("tokens", "short", "mid", "long", "hits")]]
        )
    y = b.table(y, [U - 323, 87, 56, 56, 61, 63], table, height=20.5, emph=(3, 4, 8))
    y = b.note(
        y + 14,
        "The target was 2,682 hits across the three widths. Fixed four qualified by just two. Counts include the repeated question for each neural read. Time to encode the question and assemble the answer is extra.",
    )
    y = b.heading(y + 17, "What was actually evaluated")
    a = L + 124
    w = U - 210
    for j, (label, n, c) in enumerate(
        [
            ("Possible locations", 57600, SLATE),
            ("Phrases expanded", 7477, TEAL),
            ("Joint observations", 4484, RUST),
        ]
    ):
        h = y + j * 23
        b.label(L, h + 9, label, 9.4, BOLD, MID)
        b.box(a, h, w, 10, GRAY)
        b.box(a, h, w * n / 57600, 10, c)
        b.label(R, h + 9, f"{n:,}", 10, BOLD, c, "right")
    y = b.par(
        y + 84,
        "Of the expansions, 3,273 used paid observations and 4,204 used cheaper features. Across all three selected policies and all 33 fixed counts, delayed computation returned exactly the same 64,800 decisions as evaluating the complete forecasts for those purchases.",
    )
    y = b.callout(
        y + 6,
        "Against which alternative?",
        "The input ratio was 2.305× against the earlier adaptive method but 1.605× against the cheapest qualifying fixed count. The evidence change of -0.43 points had an interval of -1.09 to +0.19. The loss could exceed our tolerance.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "defer_summary.csv   /   10,000 paired book resamples   /   All 60 books had appeared in earlier analyses"
    )


def randomize(b):
    y = b.section(
        "paid_mix",
        TOPIC + "03",
        "Which question gets another read?",
        "A rival can choose a few reads for some questions and many for others at random. Can we do better by using what the first read revealed? The answer depends on what must be held fixed.",
    )
    y = b.heading(
        y,
        "Allow the competitor to pick any mixture of 65 readers",
        "It may make no observations or take any fixed prefix of two rankings. Set the probabilities with full knowledge of the aggregate results. They must be the same across requests. At each price or quality target an optimal mix needs at most two of these options.",
    )
    y = b.heading(y + 17, "The same two-round policy in three comparisons")
    a = L + 104
    width = U - 201
    for j, (tag, key, label) in enumerate(
        [
            ("Adaptive", "second_1_8_5", "2,725 hits"),
            ("At the floor", "floor", "2,682 hits"),
            ("At equal hits", "same_hits", "2,725 hits"),
        ]
    ):
        if not j:
            n = float(row("defer_prices_summary", method=key)["tokens"])
        else:
            n = float(
                row("defer_prices_mixtures", method="all" if j == 1 else "second_1_8_5", test=key)[
                    "expected_cost"
                ]
            )
        y0 = y + 30 * j
        color = TEAL if not j else SLATE
        b.label(L, y0 + 12, tag, 9.3, BOLD, MID)
        b.box(a, y0, width, 16, GRAY)
        b.box(a, y0, width * n / 2000000, 16, color)
        b.label(a + 7, y0 + 11.5, f"{n:,.0f}", 8.8, BOLD, "#FFFFFF")
        b.label(R, y0 + 12, label, 9.25, BOLD, color, "right")
    y = b.note(
        y + 95,
        "Bars show expected neural input tokens. At 735,660 tokens the best fixed mix can attain 2,640.92 hits on average. Targeting the same number of hits as the adaptive reader changes the cost of the comparison.",
    )
    y = b.two(
        y + 15,
        (
            "Equal input cost",
            "The adaptive reader found an additional 84.08 complete matches in expectation. The difference was 1.56 points [0.92, 1.95]. This supports choosing where to spend the next read.",
        ),
        (
            "Equal evidence",
            "To match the 2,725 hits the best mixture uses seven reads 96% of the time and five otherwise. Its bill was 2.64× as large. Only 7,969 of 10,000 resamples had a feasible mixture.",
        ),
    )
    y = b.par(
        y + 11,
        "The agreed quality floor was 2,682 hits. A mix of two and four reads meets it for 1,102,971 tokens, just 1.50× the adaptive bill. Relaxing the validation tolerance gave a more aggressive policy. It cost 501,863 but fell 11 hits short.",
    )
    y = b.callout(
        y + 5,
        "Where the information is missing",
        "A selector given all the answer marks could reach the floor for just 26,437 tokens. It could take the free estimate exactly when that answer was good. The challenge is to tell before seeing the marks.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "defer_prices_summary.csv and defer_prices_mixtures.csv   /   THEORY.md sections 811 and 812"
    )


def delivery(b):
    ref = row("defer_live_limits", primary=1)
    chosen = ref["method"]
    rival = ref["control"]

    def summary(k):
        return row("defer_live_summary", method=k)

    def ratio(k):
        return float(row("defer_live_comparisons", method=chosen, control=k)["ratio"])

    def timing(k):
        return float(summary(k)["seconds"])

    v = summary(chosen)
    y = b.section(
        "paid_live",
        TOPIC + "04",
        "What reached the reader sooner?",
        f"The selected method took {timing(chosen):.2f} seconds through delivery of the original excerpts. The exhaustive bounded model took {timing('bounded'):.2f}. The fastest qualifying fixed reader took {timing(rival):.2f}.",
    )
    data = [["Service", "Reads", "Hits", "Eligible", "Seconds"]]
    labels = [
        ("bounded", "Exhaustive bounded"),
        ("choose", "Earlier adaptive"),
        ("read8", "Original fixed eight"),
        ("initial_1_8_9", "One round"),
        ("second_1_8_5", "Two rounds"),
        (chosen, "After each read"),
        *[(f"fixed{j}", f"Delayed, fixed {j}") for j in range(7)],
        ("prior3", "Eager, fixed three"),
        ("prior6", "Eager, fixed six"),
    ]
    for k, name in labels:
        z = summary(k)
        data.append(
            [
                name,
                f"{int(z['pairs']):,}",
                f"{int(z['hits']):,}",
                "Yes" if int(z["qualifies"]) else "No",
                f"{timing(k):.2f}",
            ]
        )
    focus = [i for i, (k, _) in enumerate(labels, 1) if k in (chosen, rival)]
    y = b.table(y, [U - 287, 73, 65, 68, 81], data, emph=focus, height=17.6, pt=9.15)
    y = b.note(
        y + 14,
        "Sixty books. Each service embeds the same 30 questions per book, searches, reads, makes three nested choices and prepares the words. Eligibility requires 2,682 hits and at most 54 fewer than the new exhaustive model.",
    )
    y = b.par(
        y + 10,
        f"The primary reader returned {int(v['hits']):,} complete matches. Its speed ratio was {ratio('bounded'):.2f}× against the exhaustive reader, {ratio('choose'):.2f}× against our earlier adaptive policy and {float(ref['speed']):.2f}× against the fastest qualifying fixed choice. The last comparison had an interval of [{float(ref['low']):.2f}, {float(ref['high']):.2f}].",
    )
    y = b.callout(
        y + 6,
        "Comparing the same neural purchases",
        f"Delaying the detailed forecasts sped up the three-read service by {timing('prior3') / timing('fixed3'):.2f}× and the six-read service by {timing('prior6') / timing('fixed6'):.2f}×. All the displayed words, scores and purchased inputs matched their eager counterparts.",
    )
    b.stop(y)
    b.foot(
        "defer_live_summary.csv and defer_live_limits.csv   /   10,000 paired book resamples   /   One run per book"
    )
