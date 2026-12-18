"""Decision review. Rebuild with python -m reports.review from zoom."""

import csv

from .layout import (
    BOLD,
    DARK,
    GRAY,
    INK,
    ITAL,
    LIME,
    LINE,
    MID,
    MIST,
    MONO,
    OUT,
    PALE,
    ROOT,
    RUST,
    SANS,
    SER,
    SLATE,
    TEAL,
    WHITE,
    Book,
    L,
    R,
    U,
    row,
)

TARGET = OUT.with_name("Vectorai-Review.pdf")
REPO = "https://github.com/arjmandi/vectorai/blob/main/"
PATHS = [
    ("review", "The decision"),
    ("map", "What changed"),
    ("question", "A passage"),
    ("resolution", "Resolution"),
    ("writer", "The memory"),
    ("zoom", "Semantic zoom"),
    ("cost", "Repeated inference"),
    ("adaptive", "Adaptive reading"),
    ("benchmark", "Comparisons"),
    ("choice", "What to fund"),
]


def evidence(name):
    return REPO + "zoom/evidence/" + name + ".md"


def check_data():
    # Keep numerical anchors tied to the archived panels.
    def original(table, **keys):
        file = ROOT.parent / "bookfield" / "results" / f"attribution_{table}.csv"
        with file.open() as f:
            entries = [r for r in csv.DictReader(f) if all(r[k] == v for k, v in keys.items())]
        if len(entries) != 1:
            raise ValueError(keys)
        return entries[0]

    for name, value in (("weighted", "43"), ("draw33", "33"), ("equilibrium", "33")):
        assert original("search", panel="context", method=name, book="both")["any3"] == value
    for name, tokens in (("learned33", "71765"), ("learned65537", "71763"), ("frozen", "76087")):
        assert original("words", method=name, book="both")["correct"] == tokens
    for name, count in (("direct_stable_direct", "73116"), ("field_stable_direct", "72988")):
        assert original("precision", method=name, book="both")["correct"] == count
    timed = row("lineage_service", panel="pooled", measures=2, tolerance="0.010000000")
    assert round(float(timed["seconds"]), 2) == 166.98 and int(timed["joint"]) == 0
    assert round(float(timed["other_seconds"]), 2) == 166.80


def start(b, key, section, title, lead):
    b.new(key, title, cover=True)
    assert b.key == PATHS[b.p - 1][0]
    b.label(L, 36, "VECTORAI", 10.2, BOLD, DARK, link="review")
    b.label(L + 78, 36, "RESEARCH REVIEW   /   DEC 2026", 8.65, MONO, SLATE)
    b.label(
        R,
        36,
        "CONTENTS" if b.p != 2 else "THE DECISION",
        8.75,
        BOLD,
        TEAL,
        "right",
        link="map" if b.p != 2 else "review",
    )
    b.line(L, 49, R, 49)
    b.label(L, 76, section.upper(), 9.2, MONO, TEAL, limit=U)
    b.label(L, 112, title, 24.5, SER, INK, limit=U)
    y = b.par(138, lead, pt=11.15, leading=16.5, color=MID)
    b.line(L, y + 3, R, y + 3)
    return y + 30


def end(b, y, sources):
    if y > 760:
        b.error.append((b.key, "Crowded footer", round(y)))
    b.line(L, 769, R, 769)
    b.label(L, 788, "OPEN", 8.3, MONO, SLATE)
    x = L + 38
    for caption, url in sources:
        x += b.label(x, 788, caption, 8.4, BOLD, TEAL, link=url) + 17
    if x - 17 > R:
        b.error.append((b.key, "References too wide"))
    if b.p > 1:
        tag, title = PATHS[b.p - 2]
        b.label(L, 815, "Back   /   " + title, 8.55, BOLD, TEAL, link=tag)
    else:
        b.label(L, 815, "18 DECEMBER   /   EVIDENCE REVIEW", 8.1, MONO, SLATE)
    tag, title = PATHS[b.p % len(PATHS)]
    b.label(R - 66, 815, "Next   /   " + title, 8.55, BOLD, TEAL, "right", link=tag)
    b.label(R, 815, f"{b.p:02d} / {len(PATHS)}", 9.1, MONO, MID, "right")


def note(b, y, tag, text, color=TEAL, fill=MIST):
    b.box(L, y - 16, U, 69, fill)
    b.label(L + 13, y + 1, tag.upper(), 8.8, MONO, color, limit=U - 26)
    z = b.par(y + 21, text, L + 13, U - 26, pt=10.05, leading=14.5, color=INK)
    if z > y + 55:
        b.error.append((b.key, "Note overrun", round(z - y)))
    return y + 56


def title(b, y, key, text):
    b.label(L, y, key, 10.4, MONO, TEAL)
    b.label(L + 28, y, text, 12.85, BOLD, INK, limit=U - 28)
    return y + 22


def table(b, y, heads, values, widths, bold=(), pt=9.65, step=25):
    assert sum(widths) == 505
    top = y - 14
    b.box(L, top, U, 22, DARK)
    for i, r in enumerate([heads, *values]):
        if i and i in bold:
            b.box(L, y - 15, U, step, MIST)
        elif i and i % 2 == 0:
            b.box(L, y - 15, U, step, PALE)
        x = L
        for j, (s, w) in enumerate(zip(r, widths, strict=True)):
            font = BOLD if not i or (i in bold and not j) else MONO if j else SANS
            ink = WHITE if not i else DARK if i in bold else INK
            b.label(
                x + 8 if not j else x + w - 8,
                y,
                s,
                8.8 if not i else pt,
                font,
                ink,
                "left" if not j else "right",
                limit=w - 13,
            )
            x += w
        if i:
            b.line(L, y + step - 15, R, y + step - 15)
        y += step
    return y + 5


def decision(b):
    b.new("review", "Should VectorAI continue?", cover=True)
    b.box(0, 0, 596, 263, DARK)
    b.label(L, 40, "VECTORAI", 11.3, BOLD, LIME)
    b.label(R, 40, "DECISION REVIEW    /    DEC 2026", 9.1, MONO, WHITE, "right")
    b.line(L, 56, R, 56, "#548180")
    b.label(L, 107, "Should VectorAI continue?", 30.2, SER, WHITE, limit=U)
    b.label(L, 145, "Yes, with a narrower scientific question.", 16.2, SER, LIME, limit=U)
    b.par(
        177,
        "Keep testing what a book equation preserves. Give the evidence reader its own benchmarks. Defer new applications until we know which gains depend on solving the equation.",
        pt=11.35,
        leading=17.7,
        color=WHITE,
    )
    y = 300
    b.label(L, y, "THE THREE ORIGINAL TESTS", 9.45, MONO, TEAL)
    b.label(R, y, "0 OF 3 PASSED IN FULL", 9.45, MONO, RUST, "right")
    for i, (tag, h, body) in enumerate(
        [
            (
                "zoom",
                "Semantic zoom",
                "The reader preserves earlier words. It ties or trails strong nested alternatives at 48, 112 and 224 words. Meaning and negation remain unresolved.",
            ),
            (
                "cost",
                "Cheaper repeated inference",
                "A 4.61-fold advantage over eight reads becomes a tie with the fastest qualifying rival. Halving total service cost remains out of reach on this test.",
            ),
            (
                "adaptive",
                "Adaptive computation",
                "Directing scarce reads to specific questions improves quality. The strict quality floor failed and the measured service advantage depends on which protections we require.",
            ),
        ]
    ):
        y = 321 + i * 102
        b.line(L, y, R, y)
        b.label(L, y + 30, f"0{i + 1}", 16.6, SER, TEAL, link=tag)
        b.label(L + 42, y + 29, h, 13.3, BOLD, INK, link=tag)
        b.label(R, y + 29, "SEE P. " + str(i + 6), 8.65, MONO, TEAL, "right", link=tag)
        b.par(y + 51, body, L + 42, U - 42, 10.5, 15.2, color=MID)
    y = note(
        b,
        665,
        "The most important distinction",
        "We can reproduce the equation’s decisions and still choose poor evidence. Solving it more accurately cannot fix what the equation rewards.",
    )
    end(
        b,
        y,
        [
            ("Full review", REPO + "REVIEW.md"),
            ("Original sketch", REPO + "resources/book-field-design.png"),
            ("Acceptance tests", REPO + "zoom/GOALS-UPDATE.md"),
            ("Audit", evidence("LINEAGE")),
        ],
    )


def route(b):
    y = start(
        b,
        "map",
        "Research direction",
        "Where the project split",
        "The starting hypothesis linked three claims. A book can become a compact equation, a second model can generate its field, and a finer solution can reveal more of the book. Each claim needs its own test.",
    )
    y = title(b, y, "A", "The original mechanism")
    x = L
    for i, (s, w) in enumerate(
        [("Book", 61), ("Attention", 95), ("Equation", 86), ("AI field", 79), ("Answer", 88)]
    ):
        if i:
            b.arrow(x + 2, y + 5, x + 18, y + 5, TEAL)
            x += 24
        b.box(x, y - 10, w, 30, MIST)
        b.label(x + w / 2, y + 9, s, 10.2, BOLD, DARK, "center", limit=w - 4)
        x += w
    y = b.par(
        y + 48,
        "The prototype connected these steps in miniature. The fitted memory approximated a numerical attention response. Its direct reader had lower error and lower latency. The strongest passage reader used a separate index.",
    )
    y = title(b, y + 21, "B", "The reading system that emerged")
    y = b.par(
        y,
        "Source addresses, ordinary distance formulas, neural reranking and selective verification improved practical decisions. These can be useful with no second field generator. Once we stopped removing that generator as a control, the two projects became easy to confuse.",
    )
    y = title(b, y + 23, "C", "Four different meanings of resolution")
    for knob, meaning in [
        ("Finer grid", "Approximates the same equation more closely if the field is accurate."),
        ("Larger record", "Can store distinctions previously discarded."),
        ("Longer excerpt", "Displays more words from the available sources."),
        ("More reads", "Buys more observations from the reader."),
    ]:
        b.label(L + 28, y, knob, 9.85, BOLD, TEAL)
        b.label(L + 138, y, meaning, 9.65, SANS, MID, limit=U - 138)
        y += 22
    b.line(L, y + 2, R, y + 2)
    y += 27
    b.label(L, y, "IN THIS REVIEW", 9.1, MONO, TEAL)
    for i, (key, name) in enumerate(PATHS[2:]):
        x = L + (i // 4) * 259
        yy = y + 24 + (i % 4) * 22
        b.label(x, yy, f"{i + 3:02d}", 9.8, MONO, SLATE)
        b.label(x + 27, yy, name, 10.2, BOLD, TEAL, link=key)
    end(
        b,
        y + 107,
        [
            ("First pilot", REPO + "PILOT.md"),
            ("Book design", REPO + "bookfield/THEORY.md"),
            ("Three goals", REPO + "zoom/PROTOCOL.md"),
            ("What changed", REPO + "REVIEW.md"),
        ],
    )


def example(b):
    y = start(
        b,
        "question",
        "The original equation   /   passage search",
        "One question locates the failure",
        "In Alice’s Adventures in Wonderland, the reader gets three passages to answer each question. Watch what happens to passage 298, the one naming the hedgehogs.",
    )
    b.box(L, y - 12, U, 54, PALE)
    b.label(
        L + 14,
        y + 11,
        "“Which live animals replace the croquet balls?”",
        14.75,
        ITAL,
        DARK,
        limit=U - 26,
    )
    b.label(L + 14, y + 31, "QUESTION 24    /    A RANK OF 1, 2 OR 3 EARNS A HIT", 8.7, MONO, SLATE)
    y += 72
    x = L + 26
    b.box(x - 13, y - 8, U - 26, 33, MIST)
    for t in (1, 3, 5, 7, 9):
        yy = y + (t - 1) * 11.5
        b.label(L + 4, yy + 3, str(t), 8.7, MONO, SLATE)
        b.line(x - 12, yy, R - 13, yy, LINE, 0.45)
    series = [
        ("Similarity", 1),
        ("Weighting", 2),
        ("First update", 5),
        ("Equilibrium", 9),
        ("AI field", 9),
    ]
    pts = [(x + 32 + j * 97, y + (n - 1) * 11.5) for j, (_, n) in enumerate(series)]
    b.polyline(pts, TEAL, 1.9)
    for (xx, yy), (name, val) in zip(pts, series, strict=True):
        b.dot(xx, yy, 4.35, TEAL if val <= 3 else RUST)
        b.label(xx + 9, yy - 6, str(val), 10.75, BOLD, TEAL if val <= 3 else RUST)
        b.label(xx, y + 115, name, 9.1, SANS, INK, "center")
    y = b.par(
        y + 144,
        "The marked passage starts with a strong match and one weak neighbor. The nonlinear rule compresses high scores and favors several moderate clues together. The correct passage falls out of view on the first update.",
    )
    y = title(b, y + 21, "72", "All questions on the two books")
    y = table(
        b,
        y,
        ["Operation", "Alice", "Oz", "Any hit", "All marked"],
        [
            ("Direct weighting", 24, 19, "43 / 72", "35 / 72"),
            ("First nonlinear update", 19, 16, "35 / 72", "26 / 72"),
            ("Exact equilibrium", 18, 15, "33 / 72", "24 / 72"),
            ("Generated at 33 nodes", 18, 15, "33 / 72", "24 / 72"),
        ],
        [197, 61, 51, 95, 101],
        bold=(1, 4),
    )
    y = b.note(
        y,
        "The original hit rule credits any marked passage. Requiring all is a stricter diagnostic since some are alternatives. Each book contributes 36 known questions.",
    )
    y = note(
        b,
        y + 31,
        "What the solver got right",
        "Generation and exact solution selected the same three passages on every question. Improving generation cannot fix the ranking of that exact rule.",
    )
    end(
        b,
        y,
        [
            ("Question trace", REPO + "bookfield/results/attribution_trace.csv"),
            ("Scores", REPO + "bookfield/results/attribution_croquet.csv"),
            ("Two-book audit", REPO + "bookfield/ATTRIBUTION-RESULTS.md"),
        ],
    )


def resolution(b):
    y = start(
        b,
        "resolution",
        "The original equation   /   numerical resolution",
        "What did a finer field recover?",
        "Resolution helped when the grid was very coarse. After the first few refinements, a smaller numerical error need not change a single retrieval decision for the better.",
    )
    y = title(b, y, "A", "Global attention on fixed passage addresses")
    y = table(
        b,
        y,
        ["How we evaluated the record", "Response error", "Hits / 72"],
        [
            ("AI field, 2 nodes", "86.00%", "0"),
            ("AI field, 5 nodes", "6.48%", "1"),
            ("AI field, 9 nodes", "3.11%", "3"),
            ("AI field, 33 nodes", "2.762%", "3"),
            ("AI field, 65,537 nodes", "2.757%", "3"),
            ("True velocity, 65,537 nodes", "2.147%", "4"),
            ("Direct evaluation of the same fit", "2.147%", "4"),
            ("Full original keys and values", "0", "4"),
        ],
        [260, 139, 106],
        (4, 7),
        step=23,
    )
    y = b.note(
        y,
        "Response error covers 847 query rows versus full attention. A hit finds a marked passage in the first three. This is a separate reader from page 3.",
    )
    y = title(b, y + 24, "B", "Word reconstruction on a second stored record")
    y = b.par(
        y,
        "At fixed coordinates, vocabulary and decoder, refining 33 to 65,537 nodes changed two of 84,765 tokens. Both had been right at 33.",
    )
    y = table(
        b,
        y + 15,
        ["Position", "Original", "33 nodes", "65,537 nodes"],
        [
            ("Alice   /   32,338", "course", "course", "slowly"),
            ("Oz   /   37,186", "give", "give", "take"),
        ],
        [157, 105, 107, 136],
    )
    y = b.par(
        y + 3,
        "Both margins were under two millionths of a score unit. The true velocity kept the original words. Small score changes can alter meaning.",
    )
    y = note(
        b,
        y + 24,
        "The information limit",
        "If two editions yield the same stored record and require opposite answers, a reader seeing only that record and question cannot reliably tell them apart.",
    )
    end(
        b,
        y,
        [
            ("Response errors", REPO + "bookfield/results/attribution_search.csv"),
            ("Token changes", REPO + "bookfield/results/attribution_boundary.csv"),
            ("Combined reader", REPO + "bookfield/results/attribution_joint.csv"),
        ],
    )


def writer(b):
    y = start(
        b,
        "writer",
        "The original equation   /   what to retain",
        "A smaller record was real",
        "A compact approximation of one attention layer worked. We can calculate its answer directly. The second model has to earn its role independently of the compression.",
    )
    y = table(
        b,
        y,
        ["One virtual layer", "Alice", "Oz"],
        [
            ("Full keys and values", "55.63 MB", "74.57 MB"),
            ("Fitted coefficients for either reader", "1.60 MB", "1.60 MB"),
            ("Direct fit, error over narrative positions", "2.46%", "2.04%"),
            ("Generated field, same inputs", "2.89%", "2.38%"),
            ("Direct fit, CPU time for 256 rows", "0.885 ms", "0.870 ms"),
            ("Generated field, lookup ready", "10.50 ms", "10.40 ms"),
        ],
        [298, 101, 106],
        (2, 5),
        step=24,
    )
    y = b.note(
        y,
        "This measures one calculation after query encoding. The source words, address index, shared models, other layers and fitting time are outside this comparison.",
    )
    y = title(b, y + 24, "01", "Can we train a better book memory?")
    y = b.par(
        y,
        "Fitting how attention changes with the question helped on four further titles. Ordinary response error fell from 7.14% to 5.62%. With twice the query magnitude, 13.42% rose to 14.45%. Mixing squared errors erases the measured benefit at a 16.68% share of stronger probes. That share in actual use is unknown.",
    )
    y = title(b, y + 24, "02", "Can we trust the word decoder?")
    y = b.par(
        y,
        "Training on the field seemed to recover 3,003 extra tokens with direct reading. All three original training matrices violated a lower bound required by their own equations. Repeating the fit in higher precision turned that advantage into a loss of 128 tokens.",
    )
    y = b.par(
        y + 5,
        "With the constant offset omitted at read time, three training approaches recovered roughly 93.3% of tokens. Only 22 of 1,063 complete passages survived in each. This diagnostic used two familiar books.",
    )
    y = note(
        b,
        y + 24,
        "A different denominator",
        "For restoring words, the two latent records used 12.21 MB. Compressed normalized token IDs and boundaries used 0.13 MB with exact recovery.",
    )
    end(
        b,
        y,
        [
            ("Layer comparison", REPO + "zoom/results/lineage_solver.csv"),
            ("Derivatives", evidence("RAYS")),
            ("Mixture", evidence("LINEAGE")),
            ("Precision", REPO + "bookfield/results/attribution_rayleigh.csv"),
        ],
    )


def semantic(b):
    y = start(
        b,
        "zoom",
        "Goal 01   /   semantic zoom",
        "Better excerpts, a harder test",
        "An expanding answer should retain its earlier evidence, keep negation and lead to exact source words. To pass, it must beat a strong alternative at each of the three word limits.",
    )
    y = title(b, y, "A", "Whole target phrases retrieved on 60 books")
    y = table(
        b,
        y,
        ["Out of 1,800 requests", "48 words", "112 words", "224 words"],
        [
            ("First continuous windows", "675", "957", "1,126"),
            ("Selected reader", "787", "1,137", "1,298"),
            ("Best of 28 nested alternatives", "787", "1,152", "1,302"),
            ("Best eligible, all 23,338", "788", "1,157", "1,302"),
        ],
        [216, 91, 99, 99],
        (2,),
    )
    y = b.par(
        y + 3,
        "Even if every alternative has to preserve earlier words, the selected method ties once and loses twice. Reselecting the strongest nested method at each width gives a mean difference of -0.35 percentage points [-0.96, -0.17]. One fixed alternative gives -0.24 [-0.72, +0.04].",
    )
    y = title(b, y + 22, "B", "The result worth keeping")
    b.label(L, y + 3, "Separated passages", 10.05, BOLD, INK)
    b.label(L, y + 31, "Ideal single window", 10.05, BOLD, INK)
    for i, (v, c) in enumerate([(54.27, TEAL), (33.25, SLATE)]):
        t = y + i * 28
        b.box(L + 135, t - 8, 292, 13, GRAY)
        b.box(L + 135, t - 8, 292 * v / 60, 13, c)
        b.label(R, t + 3, f"{v:.2f}%", 11.3, MONO, c, "right")
    y = b.par(
        y + 60,
        "At 4,096 words the linked reader recovered every marked paragraph more often than even a single window chosen with the answer key. The lead was +21.02 points [18.09, 24.07] on 1,861 eligible questions in 19 novels.",
    )
    y = b.note(
        y + 3,
        "Both bars use the same zero-to-60% scale. Including unresolved alignments and the extra edition gives 52.87% versus 32.35% on all 1,953. Four-source success on the primary panel was only 12.06%.",
    )
    y = b.par(
        y + 14,
        "On a separate negation test with the passage supplied, the chosen model got 682, 801 and 806 of 2,057 groups completely right. The best direct controls got 709, 823 and 835. Earlier words can remain visible while an answer changes.",
    )
    y = note(
        b,
        y + 22,
        "What the comparison needs next",
        "Multiple excerpts can show far-apart evidence. A fair next competitor also gets to select multiple excerpts. It must preserve meaning across views.",
    )
    end(
        b,
        y,
        [
            ("First windows", evidence("GUTEN")),
            ("Latest selector", evidence("ACACIA-BOOKS")),
            ("Nested rivals", evidence("LINEAGE")),
            ("Linked passages", evidence("SCROLL")),
            ("Negation", evidence("PALMETTO")),
        ],
    )


def inference(b):
    y = start(
        b,
        "cost",
        "Goal 02   /   cheaper repeated inference",
        "A large saving becomes a tie",
        "The test charges for writing, retrieval, proposals, reading, verification and formatting. Each of three collections received 10,000 fresh questions with the shared models warm.",
    )
    y = title(b, y, "A", "Total seconds across the three collections")
    for i, (name, v, c) in enumerate(
        [
            ("Eight reads per request", 769.875, SLATE),
            ("Selected queue", 166.978, TEAL),
            ("Cheapest eligible rival", 166.803, DARK),
            ("Time needed for 2×", 83.401, RUST),
        ]
    ):
        t = y + 6 + 30 * i
        b.label(L, t, name, 10.05, SANS, INK)
        b.box(L + 150, t - 10, 278, 12, GRAY)
        b.box(L + 150, t - 10, 278 * v / 800, 12, c)
        b.label(R, t, "769.875 s" if i == 0 else f"{v:.2f} s", 10.6, MONO, c, "right")
    y = b.par(
        y + 131,
        "Eight full reads cost 4.61 times as much as the queue. The cheapest rival that met the one-point floors cost virtually the same as the queue. The ratio was 0.999×. The gap was smaller than the variation across repeats.",
    )
    y = title(b, y + 24, "B", "The quality rule changes who qualifies")
    y = b.par(
        y,
        "Strict parity failed. Relative to eight reads, the queue lost 0.573 points of answer F1 and gained 0.270 points of source accuracy. With one point allowed on each, the queue qualified. Its speed ratios on the three collections were 0.995×, 1.016× and 0.982×.",
    )
    y = b.par(
        y + 6,
        "Zero of 10,000 paired article resamples met both quality limits and the twofold requirement after reselecting the cheapest rival. These draws vary the questions at the measured prices. The clock itself is fixed.",
    )
    y = title(b, y + 23, "C", "What would have to change?")
    y = b.par(
        y,
        "Of the queue’s 166.98 seconds, 75.97 fell outside the full reader. Holding that fixed leaves 7.43 seconds for 91.01 seconds of reading. That one component would have to run about 12.25 times as fast.",
    )
    y = note(
        b,
        y + 24,
        "Why the later 1.67× result is a separate measurement",
        "That reader started with two supplied passages. It did not pay for the complete service. Some eligible rivals also share field features with the queue.",
    )
    end(
        b,
        y,
        [
            ("Service clock", evidence("QUEUE-LIVE")),
            ("Quality checks", REPO + "zoom/results/lineage_service.csv"),
            ("Cost bound", evidence("RUE")),
            ("Supplied pairs", evidence("HEMLOCK")),
        ],
    )


def adaptive(b):
    y = start(
        b,
        "adaptive",
        "Goal 03   /   adaptive computation",
        "Choosing who gets another read",
        "Directing the same number of reads to the most promising questions improved accuracy. The twofold reduction at matched quality was much less reliable.",
    )
    y = title(b, y, "A", "At the same work allowance")
    b.box(L, y - 8, U, 76, MIST)
    for i, (score, caption) in enumerate(
        [("85.39", "Adaptive F1"), ("81.67", "Best mixture F1"), ("+3.71", "Gain in points")]
    ):
        x = L + 14 + i * 165
        b.label(x, y + 24, score, 22.2, SER, DARK)
        b.label(x, y + 48, caption, 9.5, BOLD, TEAL)
    y = b.par(
        y + 94,
        "For 2,048 questions, the policy spent 1,535 full reads. The paired gain was +3.71 points [2.63, 4.14] against the best fixed or query-independent mixture at the same work. The gain uses unrounded scores.",
    )
    y = title(b, y + 23, "B", "At the same quality floor")
    y = b.par(
        y,
        "Allowing one point of loss, the competing mixture needed 2.0009 times as many reads [1.26, 3.17]. Only 86 of 10,000 paired article draws met the quality, reduction and positive-gain requirements together. Strict parity failed.",
    )
    y = title(b, y + 23, "C", "What the separate service clock showed")
    y = table(
        b,
        y,
        ["2,048 questions", "Seconds", "Protection"],
        [
            ("Selected adaptive reader", "16.37", "All four limits"),
            ("Alternative adaptive setting", "16.24", "All four limits"),
            ("Fastest qualifying fixed policy", "20.72", "All four limits"),
            ("Fixed policy under overall limits", "15.17", "Two overall"),
        ],
        [258, 87, 160],
        (1,),
        step=24,
    )
    y = b.par(
        y + 2,
        "Two additional limits protect the difficult retrieval and answer-location cases. Removing them changes which fixed reader qualifies. The 1.27× timed advantage holds only with those additional protections.",
    )
    y = note(
        b,
        y + 23,
        "Decision",
        "Keep selective verification as a reading technique. Its advantages need to transfer to fresh collections at a competitive total price.",
    )
    end(
        b,
        y,
        [
            ("Read allocation", evidence("CASHEW")),
            ("Timing", evidence("MACADAMIA-TIME")),
            ("Quality floors", evidence("CAPER")),
            ("Checks", evidence("LINEAGE")),
        ],
    )


def benchmark(b):
    y = start(
        b,
        "benchmark",
        "Independent comparisons",
        "Which outside results count?",
        "One released model provides a close comparison for finding two source passages. Other published methods remain useful reference points. None supplies a matched test of all three goals.",
    )
    y = title(b, y, "A", "A released competitor on the same inputs")
    y = table(
        b,
        y,
        ["Correct source pairs", "Beam", "Ours", "Difference in points"],
        [
            ("HotpotQA, 7,405", "7,220", "7,231", "+0.15 [-0.07, 0.36]"),
            ("MuSiQue, 1,252", "643", "752", "+8.71 [6.63, 10.78]"),
        ],
        [165, 73, 71, 196],
        (2,),
    )
    y = b.par(
        y,
        "Beam Retrieval reached 97.50% locally against 97.52% in its paper on HotpotQA. A simple score-gap rule also found 752 pairs on MuSiQue. It deserves equal billing for the transfer result.",
    )
    y = table(
        b,
        y + 18,
        ["Timed separately on 768 requests", "Seconds", "Speed ratio"],
        [
            ("Released Beam, width two", "817.31", "13.02×"),
            ("Simple gap rule, same allowance", "67.51", "1.08×"),
            ("Selected adaptive reader", "62.78", "1.00×"),
            ("Another setting, same 752 correct", "54.57", "0.87×"),
        ],
        [285, 100, 120],
        (3,),
        step=23,
    )
    y = b.note(
        y,
        "Ratio = row time divided by the selected reader’s time. The timed sample and MuSiQue each yielded 752 successes for the selected policy, on different questions. Neither clock measures answer generation.",
    )
    y = title(b, y + 23, "B", "The public book benchmark")
    y = b.par(
        y,
        "Independent scoring found 2,001 literal first-passage hits on 3,000 GutenQA questions. Just 14 of those passages fit whole in 48 words. The average first result contained 363 words.",
    )
    y = b.par(
        y + 5,
        "LumberChunker reports 48.28% recall at one. Its published mean cannot be a rounded count of binary hits on this precise 3,000-question release. The original aggregation and rankings remain unresolved. Subtracting these scores would overstate what we know.",
    )
    y = note(
        b,
        y + 23,
        "Attribution",
        "Direct distance arithmetic also matched the analytic book signal at all 4,323,000 regions. This ranking cannot establish an AI field-generation benefit.",
    )
    end(
        b,
        y,
        [
            ("Beam paper", "https://aclanthology.org/2024.naacl-long.96.pdf#page=7"),
            ("Local runs", REPO + "zoom/results/lineage_external.csv"),
            ("LumberChunker", "https://aclanthology.org/2024.findings-emnlp.377.pdf#page=4"),
            ("Scoring", evidence("GUTEN-AUDIT")),
            ("Signal", evidence("GUTEN-CONTROLS-INPUTS")),
        ],
    )


def funding(b):
    y = start(
        b,
        "choice",
        "Research decision",
        "What to fund next",
        "Keep one scientific test of the representation. Give the reader an independent test against published alternatives. Defer a new application until these distinguish a mechanism from a useful product.",
    )
    y = title(b, y, "01", "Can the memory preserve a decisive change?")
    y = b.par(
        y,
        "Use unseen titles and paired edits that swap a person, reverse a negation or alter an exception. Compare direct fitting with derivative training at equal stored bytes. Keep whole titles out of model selection. Score whether answers change exactly when they should.",
    )
    y = b.par(
        y + 6,
        "Read each record directly, with the true equation and with generated fields. Freeze output length while refining the grid. Then freeze numerical precision while expanding the answer. Count all sources, learned weights, indexes, fitting and verification.",
    )
    y = title(b, y + 24, "02", "Which reading gains transfer?")
    y = b.par(
        y,
        "Start with separated evidence on novels and selective verification of source pairs. Allow the rival to link passages and to stop early. Require source fidelity, answer quality and real service time. Preserve impossible and difficult cases in the denominator.",
    )
    y = title(b, y + 24, "03", "What would change the decision?")
    for label, desc in [
        (
            "Keep the solver",
            "It adds verified quality, or reduces time or memory at matched quality against direct evaluation of the same record.",
        ),
        (
            "Keep the writer",
            "A better stored record preserves meaning on new titles, even if direct evaluation still wins.",
        ),
        (
            "Split the project",
            "The evidence reader succeeds without the mechanism. Give it its own performance claims and budget.",
        ),
    ]:
        b.line(L, y - 8, R, y - 8)
        b.label(L, y + 10, label, 10.05, BOLD, TEAL)
        y = b.par(y + 10, desc, L + 137, U - 137, 10.0, 14.4, color=INK) + 15
    y = b.note(
        y + 5,
        "Evidence boundary. The rechecks use familiar data and 10,000 paired book or article resamples. Two-title ranges describe those titles only. No pending result or unmeasured public comparison earns credit.",
    )
    y = note(
        b,
        y + 24,
        "Recommendation",
        "Keep the original goals unchanged. The reader merits a stronger benchmark now. The second model has yet to justify broader investment.",
    )
    end(
        b,
        y,
        [
            ("Decision record", REPO + "REVIEW.md"),
            ("Scoring rules", REPO + "zoom/GOALS-UPDATE.md"),
            ("Attention Matching", "https://arxiv.org/abs/2602.16284"),
            ("Adaptive-k", "https://aclanthology.org/2025.emnlp-main.1017/"),
        ],
    )


def main():
    check_data()
    b = Book(TARGET)
    b.c.setTitle("VectorAI | Should the research continue?")
    b.c.setSubject("What the original field contributes and which reading gains have held up")
    for f in (
        decision,
        route,
        example,
        resolution,
        writer,
        semantic,
        inference,
        adaptive,
        benchmark,
        funding,
    ):
        f(b)
    b.finish()


if __name__ == "__main__":
    main()
