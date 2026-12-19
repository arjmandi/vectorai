"""Measured gains from keeping punctuation and from preserving word positions."""

import math

from .layout import BOLD, GRAY, INK, MID, RUST, SLATE, TEAL, L, U, row

TOPIC = "AX   /   What must a book retain?     "


def cuts(b):
    y = b.section(
        "two_bits",
        TOPIC + "01",
        "Keep cuts instead of pairs",
        "With the book already available, most of our index of possible quotations was redundant. A word can end at a comma, a stronger pause, a sentence boundary or none of the three. Two bits can tell these apart.",
        0,
    )
    y = b.heading(y, "One code for each word ending")
    words = ["After", "lunch,", "we", "waited", "there.", "Then", "we", "left."]
    codes = ["00", "01", "00", "00", "11", "00", "00", "11"]
    for i, (word, c) in enumerate(zip(words, codes, strict=True)):
        x = L + U * (i + 0.5) / 8
        b.label(x, y + 5, word, 10.4, BOLD, INK, "center")
        b.line(x - U / 16 + 1, y + 15, x + U / 16 - 1, y + 15, TEAL if c != "00" else GRAY, 2.1)
        b.label(x, y + 30, c, 10.5, BOLD, TEAL if c != "00" else SLATE, "center")
    y = b.note(
        y + 51,
        "A semicolon or a long dash uses the fourth code, 10. Passage boundaries take precedence. Shared offsets restore their distinct label. The code cannot tell us what happened after lunch.",
    )
    y = b.heading(y + 17, "What remains in memory on 60 books")
    data = [["Representation", "Library", "All data", "Build", "Access"]]
    for k, t in (
        ("eager", "All pairs and counts"),
        ("stream", "Class and counts"),
        ("packed", "Bits and sparse counts"),
    ):
        d = row("punct_summary", split="test", method=k)
        data.append(
            [
                t,
                f"{int(d['bytes']) / 1e6:.2f} MB",
                f"{int(d['whole']) / 1e6:.2f} MB",
                f"{float(d['elapsed']):.3f} s",
                f"{float(d['visit']):.3f} s",
            ]
        )
    y = b.table(y, [U - 323, 87, 91, 71, 74], data, emph=(3,))
    y = b.note(
        y + 14,
        "All data includes the original words, offsets, dictionary and contextual vectors. The shared neural models, runtime overhead and working buffers are outside this comparison. Both compact variants use a native extractor.",
    )
    y = b.callout(
        y + 14,
        "45,422,994 intervals restored in the same order",
        "For a selected region, use the midpoint and the 224-word limit to bound both endpoints. Merge the region itself once as a fallback. Across 100 books every position agreed. Across a separate replay all 93,878,336 checked feature entries agreed.",
    )
    y = b.par(
        y + 21,
        "Two counts every 256 positions add about a quarter bit per coordinate. Accessing 2,316,533 requested intervals cost an extra 47.5 milliseconds in the replay of 1,800 questions. The complete index became 2.15 times smaller.",
    )
    b.stop(y)
    b.foot(
        "punct_summary.csv   /   punct_reconstruction.csv   /   Mathematical notes, sections 823 and 824"
    )


def kernels(b):
    y = b.section(
        "static_shape",
        TOPIC + "02",
        "A field from a word table",
        "Suppose the terms in the question are separated by a few words. Should nearby terms count more? Compare gradual decay against a fixed window with the same averaging of independent noise.",
    )
    y = b.heading(y, "Contribution from one source at word zero")
    x0 = L + 28
    span = U - 43
    y0 = y + 109

    def x(i):
        return x0 + (i + 100) * span / 200

    def height(v):
        return y0 - 95 * v

    for v in (0, 0.5, 1):
        b.line(x0, height(v), x0 + span, height(v))
        b.label(L, height(v) + 3, f"{v:g}", 8.2, BOLD, SLATE)
    for i in (-100, -50, 0, 50, 100):
        b.label(x(i), y0 + 15, str(i), 8.7, BOLD, SLATE, "center")
    for _r, decay, color, label, where in [
        (32, 16.26023092545834, TEAL, "Decay, medium", L + 150),
        (80, 40.25413910500667, RUST, "Decay, broad", L + 289),
    ]:
        b.polyline(
            [(x(t), height(math.exp(-abs(t) / decay))) for t in range(-100, 101)], color, 1.9
        )
        b.line(where, y0 + 34, where + 16, y0 + 34, color, 2)
        b.label(where + 22, y0 + 37, label, 8.7, BOLD, color)
    b.polyline(
        [(x(t), height(v)) for t, v in ((-100, 0), (-32, 0), (-32, 1), (32, 1), (32, 0), (100, 0))],
        MID,
        1.25,
    )
    b.line(L, y0 + 34, L + 16, y0 + 34, MID, 1.5)
    b.label(L + 22, y0 + 37, "Flat, medium", 8.7, BOLD, MID)
    y = b.note(
        y0 + 58,
        "Distance in words. The flat and gradual medium filters match the noise averaging of 65 words on the full line. The broad filter matches 161. A third, finer pair matches 25. Here we plot the weights before normalization.",
    )
    y = b.two(
        y + 22,
        (
            "What the AI supplies",
            "The shared Lattice model assigns a vector to each word piece. Sum the pieces at each word. These are the sources in a linear differential equation with decaying tails.",
        ),
        (
            "What the solver supplies",
            "Walk forward and backward in each passage. Multiply the running value by the decay factor at each step. Combine the two sums, counting the current word only once.",
        ),
    )
    y = b.callout(
        y + 16,
        "What changing the scale can reveal",
        "A whole-passage average cannot separate AAB from ABA. The response at the first word can. But reversing the passage reflects every curve. Keeping just the highest score discards that reflection at every scale.",
    )
    y = b.par(
        y + 20,
        "A display can recover words because we also keep the original text. The field only supplies a location and a prediction of which evidence will be useful.",
    )
    b.stop(y)
    b.foot(
        "radial_lists.csv   /   Lattice retrieval, revision 0925206   /   Mathematical notes, sections 819 to 822"
    )


def projection(b):
    y = b.section(
        "project_first",
        TOPIC + "03",
        "Project the question first",
        "Most stored vectors will only be used to calculate one number for a new question. Linearity allows the calculation to move from every word at every scale to just the vocabulary.",
    )
    y = b.two(
        y,
        (
            "Compute the vectors",
            "Add the 1,024-dimensional vectors with their assigned weights. Normalize the resulting vector. Take its dot product with the unit direction of the question.",
        ),
        (
            "Compute the numbers",
            "Project each word type onto the question. Apply the same linear weights to the scalar projections. Divide by the length of the original vector, calculated once.",
        ),
    )
    y = b.heading(y + 18, "Static regions on 100 books")
    d = [
        ["Retained representation", "Payload", "Score 3,000 questions"],
        ["Direct vectors at 64 bits", "1,482.89 MB", "0.099 s"],
        ["Word IDs, pointers and norms", "116.68 MB", "1.316 s"],
    ]
    y = b.table(y, [U - 244, 108, 136], d, emph=(2,))
    y = b.note(
        y + 13,
        "Both methods also need the shared 125.02 MB weight file, tokenizer and common book data. A direct 16-bit copy would be 370.72 MB, with separate accuracy questions. These times measure the region calculation only.",
    )
    y = b.callout(
        y + 14,
        "All 5,430,510 scores checked",
        "The largest absolute error was under 1.14 times ten to the power of -14. No rank changed. In a separate check of 72,000 local peak values at six widths, one selected word moved at a numerical tie.",
    )
    y = b.heading(
        y + 26,
        "When do extra scales become expensive?",
        "Those static totals cover 36,917 original passages and 144,100 smaller regions. For every position at six widths, 64-bit norms add 579.99 MB. They take 145.33 seconds to prepare, compared with 28.84 seconds for tokenization and initial region preparation.",
    )
    y = b.par(
        y + 9,
        "All six scalar filters took another 7.79 seconds given the word projections. The storage advantage depends on which outputs the next question will actually request.",
    )
    b.stop(y)
    b.foot(
        "radial_lists.csv   /   12,083,122 words   /   Independent tokenization of every small region"
    )


def first(b):
    y = b.section(
        "static_clues",
        TOPIC + "04",
        "Does more local detail help?",
        "For each question, retrieve one passage from a known book. Check for the entire quotation in that passage. Repeat at five and twenty results. All 299 questions without an exact match remain in the denominator.",
    )
    y = b.heading(y, "1,800 questions across 60 books")
    data = [["Ranking", "First", "By 5", "By 20"]]
    for name, label in [
        ("static", "Static average, whole passage"),
        ("wave80", "Broad exponential peak"),
        ("bm25", "BM25 on original passages"),
        ("plain", "Static and BM25, two scales"),
        ("near", "Add the pair field"),
        ("flat", "Also add three flat signals"),
        ("wave", "Instead add three decays"),
        ("fusion", "Pairs and contextual vectors"),
        ("all", "Add neural reranking"),
    ]:
        data.append(
            [
                label,
                *[
                    f"{int(row('radial_retrieval', split='test', method=name, k=n)['hits']):,}"
                    for n in (1, 5, 20)
                ],
            ]
        )
    y = b.table(y, [U - 207, 69, 69, 69], data, emph=(5, 7, 8), height=22)
    y = b.two(
        y + 25,
        (
            "Used alone",
            "The widest exponential signal improved on the static passage average by 156 first hits. Localizing the question was useful here.",
        ),
        (
            "Added to other signals",
            "Adding three local decays to the pair fusion lost 62 net first hits. Each score received equal rank weight. Several can convey the same clue.",
        ),
    )
    y = b.callout(
        y + 16,
        "A close comparison with a simpler calculation",
        "Against three matched flat windows, the exponential signals gained 58 and lost 43. The difference of 0.83 percentage points has an interval of -0.50 to +2.17. This leaves the advantage of that specific equation uncertain.",
        warm=True,
    )
    b.stop(y)
    b.foot("radial_retrieval.csv   /   radial_differences.csv   /   10,000 paired book resamples")


def costs(b):
    y = b.section(
        "static_evidence",
        TOPIC + "05",
        "Twenty-one quotations short",
        "After retrieval the reader can inspect selected regions and revise its estimates. The best validation result was 699 complete matches. With a target of 700, the fallback chose the cheapest rule at 699.",
    )
    y = b.heading(y, "What reached each view on the evaluation books?")
    data = [["Method", "48", "112", "224", "Total", "Joint tokens"]]
    for label, k, setting in [
        ("Static and lexical", "plain", "next_1_8_11"),
        ("Add pair field", "near", "next_2_8_11"),
        ("Add flat windows", "flat", "next_2_8_10"),
        ("Add decay instead", "wave", "next_1_16_12"),
        ("Decay, two rounds", "wave", "second_2_16_12"),
        ("Decay, all 32", "wave", "fixed32"),
        ("Context, four reads", "dense", "prior4"),
        ("Context, two rounds", "dense", "second_1_8_5"),
    ]:
        r = row("radial_summary", mode=k, method=setting)
        data.append(
            [label, *[f"{int(r[v]):,}" for v in ("short", "mid", "long", "hits", "tokens")]]
        )
    y = b.table(y, [U - 317, 53, 53, 57, 62, 92], data, emph=(4, 8), height=22)
    y = b.note(
        y + 14,
        "The first four methods reconsider the next read after each new observation. Their budgets differ. Every view is nested within the next one. Input counts here cover just the reader that sees both question and region.",
    )
    y = b.callout(
        y + 12,
        "The largest deficit was at 224 words",
        "Against the exhaustive contextual reader, the selected static field gained 48 but lost 93 at the longest width. Across all widths it gained 176 and lost 251. Its difference of -1.39 points has an interval of -2.74 to -0.13.",
        warm=True,
    )
    y = b.heading(
        y + 25,
        "At the same cost",
        "A mixture of five and seven contextual reads could expect 2,709.58 complete matches at the selected budget. None of the 156 new policies met the floor of 2,682. The fixed alternatives still had to pay for a separate contextual writer.",
    )
    b.stop(y)
    b.foot(
        "radial_summary.csv   /   radial_changes.csv   /   radial_mixtures.csv   /   60 evaluation books"
    )
