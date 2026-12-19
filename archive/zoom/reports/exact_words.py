"""What proof of the positions reveals about the price of reading."""

from .layout import BOLD, GRAY, MIST, MONO, RUST, SLATE, TEAL, L, R, U, row

TOPIC = "AU   /   Knowing which words to show     "


def settled(b):
    y = b.section(
        "settled",
        TOPIC + "01",
        "When the score can stay unknown",
        "In book 93, one read costing 138 tokens settled the three excerpts. Proving their precise numerical scores would have cost 510. No legal change in the two missing replies could have moved the excerpts.",
        0,
    )
    y = b.heading(y, "One question, three nested windows")
    a = L + 113
    d = (U - 157) / 224
    for j, (n, start) in enumerate([(48, 20830), (112, 20797), (224, 20685)]):
        p = y + 26 * j
        b.label(L, p + 11, f"{n} words", 10, BOLD, SLATE)
        b.box(a, p, 224 * d, 13, GRAY)
        b.box(a + (start - 20685) * d, p, n * d, 13, TEAL)
        b.label(R, p + 11, "Hit", 9.4, BOLD, TEAL, "right")
    for t, align in [(20685, "left"), (20830, "center"), (20909, "right")]:
        b.label(a + (t - 20685) * d, y + 86, f"{t:,}", 8.9, MONO, SLATE, align)
    y = b.note(
        y + 109,
        "Question 28 in book 93. Positions count words from zero. The first excluded word is 20,909. The complete reference phrase lies in all three windows.",
    )
    y = b.heading(y + 14, "Test a competitor before buying the next reply")
    y = b.par(
        y,
        "An unread region may place its entire credit on any legal phrase in that region, or none at all. For a known display and a rival, count how many windows contain each possible phrase on each side. The most useful phrase for the rival has the largest positive difference.",
    )
    y += 5
    b.box(L, y, U, 54, MIST)
    b.label(L + 14, y + 20, "Largest possible lead of a rival", 9.9, BOLD, TEAL)
    b.label(
        L + 14, y + 39, "= known lead + sum of each cap × best positive difference", 10, MONO, TEAL
    )
    y = b.par(
        y + 76,
        "If no rival can lead, and no earlier one can tie, all completions give the same displayed words. For the question above the hidden replies increased the score by 8,909,333 units. Proving that number required reading two additional neighborhoods.",
    )
    y = b.callout(
        y + 8,
        "What the guarantee covers",
        "It protects the earliest three positions under the bounded numerical model. It does not say the model found the evidence a person needs. That is a separate check against the actual words.",
    )
    b.stop(y)
    b.foot("VETO.md   /   THEORY.md sections 803 to 805   /   veto-views.npz and veto-minimum.npz")


def payment(b):
    y = b.section(
        "settled_cost",
        TOPIC + "02",
        "How much can a proof save?",
        "When only the words matter, the selector can certify a display without knowing its exact score on 187 requests. That freedom leaves most of the original expense in place.",
    )
    y = b.heading(y, "Input positions paid across 1,800 requests")
    items = [["What must be known", "Reads", "Tokens", "Saved", "Decision"]]
    for k, label in [
        ("middle", "Original requirement"),
        ("same_score", "Legal phrases, same order"),
        ("same_address", "Positions, same order"),
        ("score", "Choose again, exact score"),
        ("address", "Choose again, positions"),
    ]:
        z = row("veto_summary", method=k)
        items.append(
            [
                label,
                f"{int(z['reads']):,}",
                f"{int(z['tokens']):,}",
                f"{1 - float(z['relative']):.2%}",
                f"{float(z['seconds']):.2f} s",
            ]
        )
    y = b.table(y, [U - 282, 60, 88, 65, 69], items, emph=(5,), height=23, pt=9.4)
    y = b.note(
        y + 14,
        "All returned the same 5,400 excerpts. Decision time uses stored observations and excludes computing them live. The added two seconds of decision work can consume much of the apparent input saving.",
    )
    y = b.heading(
        y + 16,
        "What an observer with perfect knowledge could do",
        "Fix the eventual answer. Let each missing region vary in turn with all others present. If even one completion changes the display, that region must be purchased. Now test the compulsory set alone. If a rival can win, at least one of the replies that weakens this rival must be revealed.",
    )
    y = b.par(
        y + 7,
        "We branched over those choices, cutting off sets that already cost too much. An answer can defeat a rival either by earning less than expected for the rival or by increasing the credit of the current answer. Both effects matter.",
    )
    y = b.two(
        y + 16,
        (
            "Minimum for the exact score",
            "1,577,190 tokens. The online selector reached that minimum on 1,600 requests. On 171 requests, dropping expensive observations one by one left a more costly solution than necessary.",
        ),
        (
            "Minimum for the positions",
            "1,536,965 tokens, or 95.47% of the original bill. Even perfect knowledge of the best order cannot reach the target of 804,919 for the same uncertainty model.",
        ),
    )
    y = b.callout(
        y + 6,
        "A reason to change what we predict",
        "The limiting factor is the demand to agree for every possible reply. A different estimate for an unread region would pose a new question. We would have to test its accuracy on the words again.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "veto_summary.csv and veto_limits.csv   /   THEORY.md sections 806 and 807   /   Fixed numerical observations"
    )


def approximate(b):
    y = b.section(
        "settled_fraction",
        TOPIC + "03",
        "One nearly perfect score, one lost fact",
        "On the last question in book 96, keeping 99.9997% of the original predicted credit permitted the largest window to move by 105 words. The only complete match disappeared.",
    )
    y = b.heading(y, "Same first two windows, different final 224 words")
    a = L + 117
    d = (U - 125) / 329
    for i, (tag, start, c) in enumerate([("Exact", 10623, TEAL), ("99% guarantee", 10518, RUST)]):
        h = y + 27 * i
        b.label(L, h + 11, tag, 9.7, BOLD, c)
        b.box(a, h, 329 * d, 13, GRAY)
        b.box(a + (start - 10518) * d, h, 224 * d, 13, c)
    for t, align in [(10518, "left"), (10623, "center"), (10847, "right")]:
        b.label(a + (t - 10518) * d, y + 63, f"{t:,}", 8.8, MONO, SLATE, align)
    y = b.note(
        y + 84,
        "The exact reader used 459 input tokens. The alternative paid 332. Its score was only 146,716 units below the best of 56,481,637,833. The required fraction concerns total predicted credit over the three windows.",
    )
    y = b.heading(y + 14, "How the same trade played out over all 60 books")
    data = [["Required credit", "Tokens", "Moved", "Gained", "Lost", "Hits"]]
    for k, title in [
        ("address", "Exact positions"),
        ("p99", "99%"),
        ("p95", "95%"),
        ("p90", "90%"),
        ("p80", "80%"),
        ("two_thirds", "Two thirds"),
        ("half", "Half"),
    ]:
        z = row("veto_summary", method=k)
        data.append(
            [
                title,
                *[f"{int(z[t]):,}" for t in ("tokens", "exact_change", "gained", "lost", "hits")],
            ]
        )
    y = b.table(y, [U - 324, 84, 66, 61, 51, 62], data, height=21, emph=(2, 6))
    y = b.note(
        y + 15,
        "Moved counts questions with at least one changed address. Gains and losses count complete phrases across 5,400 displays. Every comparison uses the original bounded reference of 2,736 hits.",
    )
    y = b.par(
        y + 12,
        "A two-thirds guarantee saved 38.48% of the original input. The reader gained 19 matches and lost 64. The net change of -0.83 points had a 95% interval from -1.20 to -0.48. The range includes a loss larger than the one-point tolerance.",
    )
    y = b.callout(
        y + 8,
        "Neither target can substitute for the other",
        "We required no more than 804,919 tokens and at least 2,682 hits. Half credit missed both. None of the other guaranteed fractions cut the bill in half.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "veto_summary.csv   /   10,000 paired book resamples   /   Actual evidence measured after saving the displays"
    )
