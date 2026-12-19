"""The probability model for deciding which passages to check and what that costs."""

from .charts import track
from .layout import BOLD, INK, MID, MONO, RUST, SKY, SLATE, TEAL, L, R, U, row


def belief(b):
    y = b.section(
        "belief",
        "03   /   Value of information",
        "When two checks buy one fact",
        "Suppose one of two passages is correct. The current reader considers them equally likely. A second reader can check either one with 99% sensitivity and specificity.",
        2,
    )
    y = b.heading(y, "Expected chance of choosing the correct passage")
    y = track(
        b,
        y + 7,
        [
            ("No review", 50, SLATE),
            ("One check", 99, TEAL),
            ("Both checks", 99, TEAL),
            ("Adding separate gains", 148, RUST),
        ],
        150,
        unit="%",
        wide=163,
    )
    y = b.note(
        y + 2,
        "Conditional on the truth, the checks make independent errors. The last line adds 49 points twice to 50. That arithmetic produces an impossible probability.",
    )
    y = b.par(
        y + 16,
        "With both checks, the correct passage wins outright if both are right. When just one is right, a tie gives a half chance. The result is 0.99 squared plus half of 2 times 0.99 times 0.01, or 0.99. A second observation can change confidence without improving expected accuracy.",
    )
    y = b.heading(y + 17, "What if a question needs several sources?")
    y = b.par(
        y,
        "In the book experiment a list has 32 candidates. Four required passages could occupy 35,960 different sets of positions. Even with only eight possible replies per candidate, seeing all combinations would require 8 to the power 32 cases.",
    )
    y = b.two(
        y + 16,
        (
            "Represent the missing pieces",
            "Predict how many relevant passages the list could contain. For each size, assign each possible set a weight equal to the product of its members’ scores. A review multiplies one score by the observed likelihood ratio.",
        ),
        (
            "Find the expected gain",
            "For a possible reply, count higher ranked rivals and how many could be relevant. A polynomial recurrence sums those counts over competing replies. It can value a group together before any observations arrive.",
        ),
    )
    y = b.callout(
        y + 8,
        "What the proof covers",
        "Under this probability model, sorting by updated weight maximizes expected coverage and the chance of completion at each depth. The actual reader can have correlated errors. The next comparison tests how much the calculation helps on books.",
    )
    b.stop(y)
    b.foot("Theory 92-93   /   native/reread.cpp   /   tests/test_reread.py   /   REREAD.md")


def reread(b):
    y = b.section(
        "reread",
        "03   /   Buying a second opinion",
        "Spend a quarter of the review budget",
        "A queue of up to 32 questions shares a token allowance. The scheduler forecasts the value of several possible numbers of checks per question. No expensive reply is visible when it chooses.",
        2,
    )
    y = b.heading(y, "Replay using previously recorded reviews")
    items = [["Candidate source", "Policy", "Checks", "Complete", "Coverage", "Four"]]
    for src, name, quarter in [
        ("hop", "Supplied pool", "uncertain_batch_2_local"),
        ("volume", "Whole novel", "edge_batch_2_local"),
    ]:
        for label, k in [
            ("No checks", "prior_none_0_base"),
            ("Quarter", quarter),
            ("All local", "review_full_32_local"),
            ("All relative", "review_full_32_all"),
        ]:
            a = row(src + "_reread_test", method=k)
            items.append(
                [
                    name if label == "No checks" else "",
                    label,
                    f"{float(a['reads']):.2f}",
                    *[f"{100 * float(a[t]):.2f}%" for t in ("complete", "coverage", "four")],
                ]
            )
    y = b.table(
        y - 5, [109, 90, 64, 86, 86, U - 435], items, emph=(2, 6), height=23, pt=9.15, left=(0, 1)
    )
    y = b.note(
        y + 16,
        "Each display selects eight of 32. Coverage averages the fraction found at 1, 3, 5 and 8. Four counts complete answers on questions requiring four sources. Relative scoring compares across the entire list. Local scoring can consume just the purchased observations.",
    )
    y = b.two(
        y + 15,
        (
            "The smaller search space",
            "The scheduler leaves 35% of questions unchecked. Against an optimistic fixed mixture it gains 0.58 coverage points, with a paired interval of +0.33 to +0.83. Completion gains 0.22 points with an interval spanning zero.",
        ),
        (
            "An entire book",
            "The quarter rule buys 1,455 of 5,823 review tokens on average. Completion falls 0.20 points from full local review. Coverage falls 1.18 points, beyond the one-point target. The two measures disagree.",
        ),
    )
    y = b.callout(
        y + 7,
        "The hard limit is what made it into the shortlist",
        "A perfect reviewer cannot return a passage that was never proposed. On four-source questions the full local review of whole novels completes less than 2% at eight passages. Enlarging the shortlist and preserving links between facts matter here.",
        warm=True,
    )
    b.stop(y)
    b.foot("evidence/BOOKS.md   /   results/hop_reread_test.csv and volume_reread_test.csv")


def deployment(b):
    y = b.section(
        "deployment",
        "03   /   Repeating the work from raw questions",
        "The cost of searching a full book",
        "Issue only the purchased reviews. Build and reopen each index, find the shortlist, run the 400M model and return the actual text. Each workload includes 1,953 requests over 20 books.",
        2,
    )
    b.label(L, y, "Total time in seconds", 12.3, BOLD, INK)
    for x, s, c in [(L + 236, "Find candidates", SKY), (L + 369, "Review and return", TEAL)]:
        b.box(x, y - 8, 11, 8, c)
        b.label(x + 17, y, s, 8.9, BOLD, MID)
    y += 27
    for src, label, fixed, quarter in [
        ("hop", "SUPPLIED POOL", "present_fixed_6_model", "uncertain_batch_2_local"),
        ("volume", "WHOLE NOVEL", "common_fixed_9_local", "edge_batch_2_local"),
    ]:
        b.label(L, y, label, 8.7, MONO, SLATE)
        b.label(R, y, "Complete", 8.6, BOLD, MID, "right")
        y += 20
        for name, k in [
            ("No checks", "prior_none_0_base"),
            ("Fixed 6" if src == "hop" else "Fixed 9", fixed),
            ("Quarter", quarter),
            ("All 32", "review_full_32_local"),
        ]:
            a = row(src + "_reread_live_test", method=k)
            color = TEAL if k == quarter else INK
            b.label(L, y, name, 9.3, BOLD if k == quarter else "Book", color)
            scale = (U - 234) / 3700
            x = L + 83
            for key, shade in (("front", SKY), ("review", TEAL if k == quarter else "#92BEB4")):
                w = scale * float(a[key])
                b.box(x, y - 8, w, 9, shade)
                x += w
            b.label(R - 81, y, f"{float(a['total']):,.2f}", 9.7, MONO, color, "right")
            b.label(R, y, f"{float(a['complete']) * 100:.2f}%", 9.7, MONO, color, "right")
            y += 22
        y += 8
    y = b.note(
        y - 2,
        "The shared CPU search time is measured once per book and charged to each method. Actual Apple Silicon reviews follow in batches. Scores can differ slightly from replay. The full-book quality analysis covers 1,861 aligned requests in 19 books.",
    )
    y = b.two(
        y + 17,
        (
            "3.25x   /   Supplied pool",
            "Staging was 3.25x faster than all 32 local checks. The paired range was 3.23 to 3.26. The losses in completion and coverage were 0.77 and 0.42 points. Six fixed checks were still faster.",
        ),
        (
            "1.76x   /   Whole novel",
            "Search grew from 155 to 1,487 seconds. A 3.71x review speedup became 1.76x end to end, with an interval of 1.61 to 1.95. Nine fixed checks cost slightly less and were statistically competitive.",
        ),
    )
    y = b.callout(
        y + 8,
        "The ratio depends on the work that stays fixed",
        "The whole-book quarter rule lost 1.23 coverage points. Saving review calls alone missed both the time and coverage targets. The next design has to reduce the cost of proposals too.",
    )
    b.stop(y)
    b.foot("BOOK_SERVICE.md   /   results/hop_reread_live_test.csv and volume_reread_live_test.csv")
