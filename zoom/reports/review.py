"""Decision review. Rebuild with python -m reports.review from zoom."""

import csv
import math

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
    ("formula", "How the field works"),
    ("question", "A passage"),
    ("resolution", "Resolution"),
    ("writer", "The memory"),
    ("titles", "Which book?"),
    ("evidence", "Which passage?"),
    ("restored", "Full attention"),
    ("nonlinear", "Twenty novels"),
    ("zoom", "Semantic zoom"),
    ("negation", "Negation"),
    ("quartets", "All four versions"),
    ("editions", "Two editions"),
    ("papers", "The 7-point lead"),
    ("cost", "Repeated inference"),
    ("adaptive", "Adaptive reading"),
    ("allocation", "Bids or answers?"),
    ("limits", "The missing checks"),
    ("benchmark", "Public comparisons"),
    ("stopping", "Early decisions"),
    ("books", "Book benchmarks"),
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
        b.label(L, 815, "19 DECEMBER   /   EVIDENCE REVIEW", 8.1, MONO, SLATE)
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
        "Retire both passage scores and the current answer score. Benchmark the evidence reader separately. Test what the stored vectors preserve before adding applications.",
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
        b.label(
            R,
            y + 29,
            "SEE P. " + str(1 + [name for name, _ in PATHS].index(tag)),
            8.65,
            MONO,
            TEAL,
            "right",
            link=tag,
        )
        b.par(y + 51, body, L + 42, U - 42, 10.5, 15.2, color=MID)
    y = note(
        b,
        665,
        "The most important distinction",
        "The stronger original field found a supporting passage for 447 of 1,953 questions. Direct similarity on the same stored vectors found 1,047. A perfect grid choice added zero hits.",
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
        "The prototype connected these steps in miniature. A second diffusion model predicted velocities from score gaps. The same field table served different novels. The fitted keys and values carried the book’s information.",
    )
    y = title(b, y + 21, "B", "The reading system that emerged")
    y = b.par(
        y,
        "The first 25 application releases contained 3,712 distinct versions of implementation files. We found no explicit call to the original field generator. Other equations, passage indexes and selective verification drove later results. We brought the generator back for this review.",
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
        length = (len(PATHS) - 2 + 2) // 3
        assert length <= 9
        x = L + (i // length) * 173
        yy = y + 23 + (i % length) * min(20, 93 / (length - 1))
        b.label(x, yy, f"{i + 3:02d}", 9.8, MONO, SLATE)
        b.label(x + 23, yy, name, 9.7, BOLD, TEAL, link=key, limit=135)
    end(
        b,
        y + 121,
        [
            ("First pilot", REPO + "PILOT.md"),
            ("Book design", REPO + "bookfield/THEORY.md"),
            ("Three goals", REPO + "zoom/PROTOCOL.md"),
            ("Release history", evidence("HISTORY-TRACE")),
        ],
    )


def formula(b):
    y = start(
        b,
        "formula",
        "The original equation   /   a worked example",
        "How does a book become a field?",
        "Imagine two sentences. Noor sends Jon a key. Jon sends Noor a key. The words are the same. A useful memory must retain who did what, so the same question can have a different answer.",
    )
    y = title(b, y, "A", "What goes into the equation")
    y = b.par(
        y,
        "In the book study, an encoder reads short blocks. A writer fits a smaller set of keys, values and weights for each attention head. A new question supplies a query. Its match to each stored key produces a score. A large gap below the best score means that entry should count less.",
    )
    y = title(b, y + 21, "B", "The field for one score gap")
    left, bottom, width, height = L + 31, y + 129, 218, 122
    b.box(L, y - 8, 269, 170, PALE)
    for i in range(3):
        q = i * 0.5
        yy = bottom - q * height
        b.line(left, yy, left + width, yy, LINE, 0.55)
        b.label(left - 8, yy + 3, f"{q:g}", 8.35, MONO, SLATE, "right")
        xx = left + width * q
        b.line(xx, bottom, xx, bottom - height, LINE, 0.55)
        b.label(xx, bottom + 15, f"{q:g}", 8.35, MONO, SLATE, "center")
    for j in range(8):
        v = (j + 0.5) / 8
        dy = height * (1 - v * v) / width
        dx = 5.8 / math.hypot(1, dy)
        for i in range(12):
            xx = left + width * (i + 0.5) / 12
            yy = bottom - height * v
            b.arrow(xx - dx, yy + dy * dx, xx + dx, yy - dy * dx, "#709894", 0.8, 2.1)
    b.polyline(
        [(left + width * i / 120, bottom - height * math.tanh(i / 120)) for i in range(121)],
        TEAL,
        2.15,
    )
    for t in (0, 1):
        b.dot(left + width * t, bottom - height * math.tanh(t), 3.7, RUST)
    a = L + 287
    b.label(a, y + 6, "GAP OF EIGHT SCORE UNITS", 8.65, MONO, TEAL)
    b.label(a, y + 33, "dz/dt = 1 - z²", 14.4, SER, INK)
    b.par(
        y + 55,
        "The arrows give the slope for a state z at time t. Starting from zero, the solution is tanh(t). At t = 1 it reaches 0.7616.",
        a,
        U - 287,
        10.05,
        14.4,
    )
    b.par(
        y + 124,
        "The drawing uses the known velocity. The second model learned to approximate it.",
        a,
        U - 287,
        9.55,
        13.6,
        color=MID,
    )
    b.label(left + width / 2, bottom + 28, "TIME   t", 8.2, MONO, SLATE, "center")
    y = b.par(
        y + 191,
        "Raise (1 - z) / (1 + z) to the fourth power at the endpoint. The exact relative weight is exp(-8), about 0.000335. For any gap d, multiplying the slope above by d / 8 gives exp(-d) after the same transformation.",
    )
    y = title(b, y + 20, "C", "What comes back")
    y = b.par(
        y,
        "Normalize the weights and average the stored values. That gives the numerical attention response of the fitted record. A separate rule still has to find a passage or choose a word. We must test each transition, especially whether roles and negation survive it.",
    )
    y = note(
        b,
        y + 24,
        "The test the second model faces",
        "Direct exponentiation gives this same weight without drawing a field. A generator has to preserve the answer and save time or memory to justify its role here.",
    )
    end(
        b,
        y,
        [
            ("Attention and flow", REPO + "bookfield/THEORY.md"),
            ("Model comparison", REPO + "bookfield/results/field_comparison.csv"),
            ("Role reversal", REPO + "bookfield/ATTRIBUTION-ROLES-RESULTS.md"),
            ("First study", REPO + "bookfield/README.md"),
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
        "Response error covers 847 query rows versus full attention. A hit finds a marked passage in the first three. This reader differs from the one on page 4.",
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
        "On four more novels, we compared 72 records of 399,360 bytes each. The best derivative fit had 4.55% error on ordinary queries. Two adapted published selectors reached 5.78% at best. A simple direct fit won with 3.08%. The derivative fit led only in part of an artificial mix of ordinary and amplified queries.",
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
            ("72 records", evidence("MATCHING")),
            ("Precision", REPO + "bookfield/results/attribution_rayleigh.csv"),
        ],
    )


def title_test(b):
    def entry(name, strength="1.0"):
        return row("matching_title_exact", record=name, strength=strength, rule="first")

    y = start(
        b,
        "titles",
        "Four novels   /   a limit we can prove",
        "Did the reader favor one book?",
        "The attention score sent every question to This Side of Paradise. Correcting a preference for a title helps. We can calculate exactly how much.",
    )
    y = title(b, y, "A", "Two questions and two books")
    y = b.par(
        y,
        "Imagine two questions. One comes from Sherlock Holmes and the other from Sense and Sensibility. Which is which? Give each book the same bonus for every question. Each assignment uses each bonus once, so they cancel. Only the relationship to the question matters.",
    )
    y = table(
        b,
        y + 18,
        ["Match each question to its title", "Success", "95% interval"],
        [
            ("Chance with two assignments", "50.00%", ""),
            ("Uncompressed attention score", "67.27%", "62.72 to 71.66"),
            ("Mean hidden-state cosine", "99.35%", "98.96 to 99.65"),
        ],
        [269, 91, 145],
        (3,),
        step=23,
    )
    y = b.note(
        y,
        "Average of six book pairs. The 61,093 combinations come from only 406 questions. The intervals resample questions within each title 20,000 times.",
    )
    y = title(b, y + 24, "B", "One question at a time, with all four books available")
    values = []
    for label, record, scale in (
        ("Full attention, ordinary strength", "original", "1.0"),
        ("Full attention, double strength", "original", "2.0"),
        ("Compact derivative fit, ordinary", "fixed_slope256", "1.0"),
        ("Mean hidden-state cosine", "centroid", ""),
        ("Best paragraph by hidden-state cosine", "nearest", ""),
    ):
        r = entry(record, scale)
        values.append((label, r["first"], r["correct"]))
    assert [int(r[2]) for r in values] == [182, 193, 174, 375, 400]
    y = table(
        b,
        y,
        ["Correct titles out of 406", "Observed", "Best with key"],
        values,
        [289, 90, 126],
        (1, 4),
        step=23,
    )
    y = b.par(
        y,
        "We gave each reader the correct answers and searched for the best constant bonus per title. A correct answer imposes three inequalities on those bonuses. We proved the maximum by ruling out incompatible choices and checked the winning numbers with exact fractions.",
    )
    y = note(
        b,
        y + 23,
        "Where this leaves the equation",
        "Even perfect calibration of the scalar score falls well short of the simpler reader. A different part of the stored response might still be useful.",
    )
    end(
        b,
        y,
        [
            ("Pair test", evidence("TITLE-PAIR")),
            (
                "Proof",
                REPO + "zoom/THEORY.md#1055-exact-oracle-calibration-of-one-offset-per-title",
            ),
            ("All offsets", REPO + "zoom/results/matching_title_exact.csv"),
            ("Earlier study", evidence("RAYS")),
        ],
    )


def response_test(b):
    def hits(name):
        return int(float(row("response_ranked", record=name, part="all")["any3"]))

    def menu(count):
        r = row(
            "response_oracle", menu="all_packed_response", part="all", stage="rank", outcome="any3"
        )
        assert int(r["choices"]) == 184
        return int(r[count])

    y = start(
        b,
        "evidence",
        "Four novels   /   the original method at work",
        "What does the field actually retrieve?",
        "Give the reader the right book. Ask it to find a supporting paragraph in the first three. We tested all 406 questions with the original second model and the same projection used to write the passage addresses.",
    )
    y = title(b, y, "A", "How many questions had a hit?")
    rows = [
        ("Best single choice of 184", menu("best"), RUST),
        ("Perfect routing among 184", menu("possible"), RUST),
        (
            "All resolutions, with key",
            int(
                row("response_grid_menu", book="pooled", part="all", choices="all_with_direct")[
                    "upper"
                ]
            ),
            RUST,
        ),
        ("Mean of hidden states", hits("hidden__hidden__hidden__packed"), TEAL),
        ("BM25", hits("bm25"), SLATE),
        ("Trained reranker", hits("old_local"), SLATE),
    ]
    assert [r[1] for r in rows] == [7, 14, 16, 231, 285, 368]
    for name, value, color in rows:
        b.label(L, y, name, 9.95, BOLD if color in (RUST, TEAL) else SANS, INK, limit=172)
        x = L + 180
        b.box(x, y - 8, 267, 9, PALE)
        b.box(x, y - 8, 267 * value / 406, 9, color)
        b.label(R, y, f"{value:3}", 10, MONO, color, "right")
        y += 20
    y = b.note(
        y + 4,
        "The compact response and hidden-state mean use four bits per address coordinate. BM25 and the reranker use different indexes. The allowance here is three passages, whose lengths vary.",
    )
    y = title(b, y + 24, "B", "The cost of choosing the wrong score")
    y = b.par(
        y,
        "Then we tested every grid from 2 to 256 nodes and bounded the effects of all finer grids. Even picking the best grid for each question with one fixed record and the learned velocity reached only 12. Allow different records and the true velocity too, and the limit is 16. The average found 220 cases that none of them did.",
    )
    y = table(
        b,
        y + 16,
        ["All marked paragraphs, out of 406", "48 words", "112 words", "224 words"],
        [
            ("Possible with locations supplied", "24", "81", "176"),
            ("Best packed response", "0", "0", "1"),
            ("Mean of hidden states, four bits", "13", "26", "47"),
            ("Best archived direct reader", "23", "48", "92"),
        ],
        [248, 80, 87, 90],
        (2, 4),
        step=23,
    )
    y = b.note(
        y,
        "The three budgets use nested paragraphs. We show the best single method per allowance across the four titles, including alternatives with additional reading. This tests evidence coverage.",
    )
    y = note(
        b,
        y + 22,
        "Decision",
        "Retire this score. The bound fixes the query, passage vectors, time steps and ranking rule. It covers the four books under stated numerical tolerances.",
    )
    end(
        b,
        y,
        [
            ("Reader test", evidence("RESPONSE-AUDIT")),
            ("Every resolution", evidence("GRID-LIMIT")),
            ("Numerical proof", REPO + "zoom/GRID-LIMIT-BOUND.md"),
            (
                "Routing proof",
                REPO + "zoom/THEORY.md#1056-the-maximum-a-choice-among-saved-readers-can-achieve",
            ),
            ("Earlier rankings", evidence("BEARINGS")),
        ],
    )


def restored(b):
    def score(code):
        x = row(
            "response_full_effects",
            cluster="questions",
            scope="all",
            stage="rank",
            outcome="any3",
            part="hidden",
            first=f"full__full__full__{code}",
        )
        a, b = [round(4.06 * float(x[s])) for s in ("first_pct", "second_pct")]
        return a, b, -float(x["delta_pp"]), -float(x["hi_pp"]), -float(x["lo_pp"])

    y = start(
        b,
        "restored",
        "Four novels   /   remove the compression",
        "What if we keep every key and value?",
        "We restored the original projections on both sides of the search. Every question and source position could attend to every position in its book. We repeated all 892 billion attention scores in a second order.",
    )
    y = title(b, y, "A", "Support in the first three passages, out of 406")
    rows = []
    for label, code in (
        ("Four bits", "packed"),
        ("Float32", "means"),
        ("Float32, centered", "center"),
    ):
        a, c, lead, lo, hi = score(code)
        rows.append((label, str(a), str(c), f"{lead:.2f}  [{lo:.2f}, {hi:.2f}]"))
    assert [t[1:3] for t in rows] == [("4", "231"), ("10", "232"), ("7", "212")]
    y = table(
        b,
        y,
        ["Paragraph vectors", "Attention", "Simple mean", "Mean lead, points"],
        rows,
        [152, 80, 103, 170],
        (1,),
        step=25,
    )
    y = b.note(
        y,
        "The simple mean uses the encoder’s hidden states. Intervals use 20,000 paired draws of questions within books. All four attention hits at four bits also worked with the simple mean.",
    )
    y = title(b, y + 24, "B", "The part of a book that every paragraph shares")
    for label, share in [("Full attention", 97.81), ("Hidden states", 21.99)]:
        b.label(L, y, label, 10.15, BOLD, INK)
        x = L + 129
        b.box(x, y - 9, 299, 11, PALE)
        b.box(x, y - 9, 299 * share / 100, 11, SLATE)
        b.label(R, y, f"{share:.2f}%", 10.15, MONO, SLATE, "right")
        y += 23
    y = b.par(
        y + 1,
        "The bars show how much of the squared vector length belongs to the book’s average paragraph. A reader returning just that average would preserve the entire dark region while giving every passage the same score. Removing it still left full attention far behind.",
    )
    y = title(b, y + 24, "C", "What did we actually save?")
    y = b.par(
        y,
        "The original book coefficients and four-bit paragraph vectors used 826.87 MB in all. Fitting the compact memory reduced that to 3.34 MB. The simple mean used 1.74 MB. Each reader still needs the shared encoder and access to source words.",
    )
    y = note(
        b,
        y + 21,
        "Decision",
        "The memory shrank by a factor of 248. For this retrieval task, the cheaper alternative preserved more useful distinctions. Require a test of what changes when the answer changes.",
    )
    end(
        b,
        y,
        [
            ("Full test", evidence("RESPONSE-FULL")),
            ("Rankings", REPO + "zoom/results/response_full_ranked.csv"),
            ("Uncertainty", REPO + "zoom/results/response_full_effects.csv"),
            ("Energy", REPO + "zoom/results/response_full_pooled.csv"),
            ("Costs", REPO + "zoom/results/response_full_components.csv"),
        ],
    )


def nonlinear(b):
    def stage(name):
        return row("book_roots_steps", part="primary", target="any3", step=name)

    q = row("book_roots_oracle", part="all", opportunity="ideal_upper", comparison="generated33")
    assert (q["success"], q["new"]) == ("447", "0")
    assert (
        row("book_roots_coverage", schedule="ranks", part="all", rule="cosine", cap=3)["any"]
        == "1047"
    )
    y = start(
        b,
        "nonlinear",
        "Twenty novels   /   second original passage score",
        "Where did we lose the evidence?",
        "The stronger original reader used local similarities and a second model trained to draw a nonlinear field. We kept each question and book fixed and changed one operation at a time.",
    )
    y = title(b, y, "A", "How often did a supporting passage reach the first three?")
    steps = [
        ("Four-bit similarity", "packing", TEAL),
        ("Mix three neighbors", "neighbors", SLATE),
        ("Cap scores before mixing", "clip_weighted", SLATE),
        ("Apply the nonlinear map", "saturation", RUST),
        ("Solve for the equilibrium", "iterate", RUST),
        ("Use the generated field", "generator", RUST),
    ]
    b.label(L, y, "Ranking step", 9.05, BOLD, SLATE)
    b.label(L + 170, y, "Hits out of 1,861", 9.05, BOLD, SLATE)
    b.label(R, y, "Gained / lost", 9.05, BOLD, SLATE, "right")
    for j, (label, k, c) in enumerate(steps):
        t = stage(k)
        n = int(t["after_count"])
        assert n == [1000, 934, 763, 434, 420, 424][j]
        y += 22
        b.label(L, y, label, 9.95, BOLD if j in (0, 5) else SANS, INK, limit=166)
        b.box(L + 170, y - 8, 181, 9, PALE)
        b.box(L + 170, y - 8, 181 * n / 1100, 9, c)
        b.label(L + 402, y, f"{n:,}", 10.1, MONO, c, "right")
        b.label(R, y, f"+{t['won']} / -{t['lost']}", 9.7, MONO, MID, "right")
    y = b.note(
        y + 20,
        "Primary panel of 19 books. The first row compares with full precision. All bars start at zero. The order of operations affects the breakdown. Each row keeps the same questions.",
    )
    y = b.par(
        y + 10,
        "Clipping and the nonlinear map together cost 500 net hits. The generated field recovered four over the exact equation. It still trailed direct similarity by 30.50 points [26.46, 34.51] in 10,000 paired title resamples.",
    )
    y = title(b, y + 21, "B", "Would an enormous grid bring them back?")
    y = b.par(
        y,
        "Across all 20 novels, 447 of 1,953 questions had support in the top three, against 1,047 using direct similarity. Even choosing a separate grid with the answer key could add zero hits. The bound covers every uniform grid with at least two nodes for the frozen draw and solver.",
    )
    y = b.par(
        y + 5,
        "The largest probe had 65,537 nodes, equivalent to over 603 billion velocities. We evaluated only the entries needed for each trajectory. Changing the number of source addresses did matter. Finer grids and finer storage have different effects.",
    )
    y = note(
        b,
        y + 24,
        "The diagnosis",
        "The generator reproduced the equation accurately. The main loss came from which passages that equation favored. The numerical result alone cannot justify this score.",
    )
    end(
        b,
        y,
        [
            ("Full test", evidence("BOOK-ROOTS")),
            ("Stage changes", REPO + "zoom/results/book_roots_steps.csv"),
            ("All grids", REPO + "zoom/BOOK-ROOTS-GRIDS.md"),
            ("Independent check", REPO + "zoom/BOOK-ROOTS-CHECK.md"),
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
        "Earlier words can stay visible while the answer changes. The next test asks if a gradient can tell us when one sentence reverses the answer, even with the right passage supplied.",
    )
    y = note(
        b,
        y + 22,
        "A stronger comparison",
        "When every reader could link passages, the original scored 54.27%, a direct alternative scored 54.51% and another reader with extra review scored 55.25%.",
    )
    end(
        b,
        y,
        [
            ("First windows", evidence("GUTEN")),
            ("Latest selector", evidence("ACACIA-BOOKS")),
            ("Nested rivals", evidence("LINEAGE")),
            ("Linked passages", evidence("SCROLL")),
            ("Linked rivals", evidence("NOVEL-CONTROLS")),
            ("Negation", evidence("LANTANA")),
        ],
    )


def negation(b):
    a = row("lantana_limit", arm="many_energy", width=224, target="reversals")
    assert [int(a[k]) for k in ("base", "optimum", "local", "n")] == [426, 469, 894, 1107]
    assert row("lantana_limit", arm="many_energy", width=224, target="groups")["optimum"] == "820"
    y = start(
        b,
        "negation",
        "Goal 01   /   understanding an exception",
        "The score moves. Is the answer right?",
        "Read every combination of visible sentences. Measure how restoring a sentence changes the reader’s scores. Integrate its marginal effect as more sentences return. Here the equation describes a reader already shown the words.",
    )
    y = title(b, y, "A", "Getting all available versions right, including shorter groups")
    y = table(
        b,
        y,
        ["All available versions, 2,057 groups", "48 words", "112 words", "224 words"],
        [
            ("Gradient of the reader response", "665", "770", "777"),
            ("Direct pooling, same observations", "646", "778", "788"),
            ("Best fixed rival on average", "710", "822", "831"),
            ("Best rival at each width", "710", "823", "835"),
        ],
        [245, 84, 88, 88],
        (1,),
        step=24,
    )
    y = b.par(
        y + 3,
        "The first two methods tied on average. Each recovered 2,212 of 6,171 combinations of group and width. The gradient trailed the strongest alternatives by 2.53 points on average [1.68, 4.31] after adjusting for all four comparisons.",
    )
    y = b.note(
        y + 3,
        "Exploratory results from 7,240 items on 700 passages of CondaQA. The selected methods used the same eleven streams and 833,426 subset readings. We resampled whole passages 10,000 times.",
    )
    y = title(b, y + 20, "B", "Why 894 promising changes produced just 426 correct pairs")
    for label, v, c in [
        ("Both answers right", 426, RUST),
        ("Best global adjustment", 469, TEAL),
        ("Right direction", 894, SLATE),
    ]:
        b.label(L, y, label, 10.05, BOLD, INK)
        b.box(L + 155, y - 9, 270, 11, GRAY)
        b.box(L + 155, y - 9, 270 * v / 1107, 11, c)
        b.label(R, y, f"{v:,} / 1,107", 9.85, MONO, c, "right")
        y += 24
    y = b.par(
        y + 1,
        "At 224 words, 1,107 edits required a different answer. In 894 pairs the correct margin improved. Even giving the system the answer key to set a common bias for yes, no and unknown raises complete pairs by at most 43. The intervals needed for different pairs conflict.",
    )
    y = b.par(
        y + 6,
        "The same calculation caps success at 820 of 2,057 groups at 224 words. A direct reader got 835. Neither selected method ever answered unknown. The answer key required it 431 times.",
    )
    y = note(
        b,
        y + 23,
        "What the experiment cost",
        "Enumerating subsets required 43 times the ordinary reader’s input tokens. A short approximation changed 40 of 7,240 final answers and cost two groups.",
    )
    end(
        b,
        y,
        [
            ("Study", evidence("LANTANA")),
            (
                "Threshold proof",
                REPO + "zoom/THEORY.md#1063-how-much-can-fixed-answer-preferences-repair",
            ),
            ("Exact bounds", REPO + "zoom/results/lantana_limit.csv"),
            ("CondaQA", "https://aclanthology.org/2022.emnlp-main.598/"),
            ("Published comparison", "https://aclanthology.org/2026.findings-acl.578.pdf#page=6"),
        ],
    )


def quartets(b):
    vals = []
    for w in (48, 112, 224):
        g, d, c = [
            row("conda_four_scores", role=r, metric="quartets", width=w)
            for r in ("gradient", "direct", "strongest")
        ]
        bound = row("lantana_limit", arm="many_energy", width=w, target="quartets")
        assert int(g["n"]) == 1402 and bound["base"] == g["correct"]
        assert int(bound["optimum"]) < int(c["correct"])
        vals.append((f"{w} words", g["correct"], d["correct"], bound["optimum"], c["correct"]))
    off = row("conda_four_paired", metric="quartets", width="mean", against="strongest")
    assert round(float(off["delta"]), 2) == -3.54
    y = start(
        b,
        "quartets",
        "Goal 01   /   benchmark correction",
        "What counts as a complete group?",
        "CondaQA asks one question about a passage and three edits. The published test requires all four versions to be present. Our broader score included 655 incomplete groups. That changes the comparison.",
    )
    y = title(b, y, "A", "The same reader under two rules, at 224 words")
    for caption, k, n, c in [
        ("All available versions", 777, 2057, SLATE),
        ("Four versions required", 482, 1402, TEAL),
    ]:
        b.label(L, y, caption, 10.05, BOLD, INK)
        b.box(L + 142, y - 9, 194, 11, GRAY)
        b.box(L + 142, y - 9, 194 * k / n, 11, c)
        b.label(R, y, f"{k:,} / {n:,}   {100 * k / n:.2f}%", 9.95, MONO, c, "right")
        y += 25
    y = b.note(
        y - 3,
        "Both bars run from 0 to 100%. The 295 successful incomplete groups lifted the earlier figure. All 7,240 items still count for individual accuracy. All comparisons retain unsupported labels.",
    )
    y = title(b, y + 21, "B", "The strongest direct alternatives still lead at each width")
    y = table(
        b,
        y,
        ["Among 1,402", "Gradient", "Direct", "Best calibration", "Highest rival"],
        vals,
        [112, 87, 77, 122, 107],
        (3,),
        step=24,
    )
    y = b.par(
        y + 1,
        "The first two readers were selected earlier. Perfect calibration can choose the best fixed offset for each of three answer scores with access to the labels. Even this upper bound misses the highest rival at every width.",
    )
    y = b.par(
        y + 7,
        "We restored 3,177 settings and reselected the best of 3,057 eligible alternatives in 10,000 paired passage draws. The gradient trailed by 3.54 points on average [2.37, 5.63] after adjustment. Each selected reader got 345 groups right at all three widths.",
    )
    y = title(b, y + 21, "C", "Which published percentages can we compare?")
    y = b.par(
        y,
        "Our strongest 224-word control scored 38.16%. The original study reports 42.18% for supervised UnifiedQA-v2-3B, averaged over five seeds. A later study reports 34.4% for GPT-4o and 43.3% for Llama 3.1 70B with examples in the prompt.",
    )
    y = note(
        b,
        y + 23,
        "Why these are reference points",
        "We matched all five public files to the same 700 passages. Weighting them equally changes our 34.38% to 34.33%. Supervision, prompts and word allowances still differ.",
    )
    end(
        b,
        y,
        [
            ("Original rule", "https://aclanthology.org/2022.emnlp-main.598.pdf#page=6"),
            ("Table 4", "https://aclanthology.org/2022.emnlp-main.598.pdf#page=8"),
            ("Table 3", "https://aclanthology.org/2026.findings-acl.578.pdf#page=6"),
            ("Correction", evidence("CONDA-SPLITS")),
            ("Scores", REPO + "zoom/results/conda_four_scores.csv"),
            ("Weighting", REPO + "zoom/CONDA-SPLITS-LIMIT.md"),
        ],
    )


def editions(b):
    def get(tab, m, **kw):
        return row("scope_pair_" + tab, method=m, strength=1, subset="required", **kw)

    fixed = "fixed_slope256@"
    names = [
        ("Full keys, log mass", "exact"),
        ("Ordinary compact fit", "fixed_ordinary256@direct"),
        ("Derivative fit, direct", fixed + "direct"),
        ("Same fit, 33 nodes", fixed + "draw33"),
        ("Same fit, 65,537 nodes", fixed + "draw65537"),
        ("Nearest passage", "passage"),
    ]
    items = []
    for label, m in names:
        a = get("answers", m)
        k = get("limits", m)
        items.append(
            (label, a["changed"], a["both"], f"{float(a['assignment_pct']):.2f}%", k["upper"])
        )
    assert [int(r[2]) for r in items] == [0, 0, 2, 2, 2, 3]
    assert items[3][-2:] == ("50.32%", "19")
    y = start(
        b,
        "editions",
        "Goal 01   /   fixed question, different answer",
        "Did the reader follow the edit?",
        "We distributed 700 passages and their human edits between two books of about 81,000 words. Of 1,568 fixed questions, 1,107 required a different answer.",
    )
    y = title(b, y, "A", "Two ways to ask the same question")
    y = b.par(
        y,
        "Each reader scores yes, no and unknown as endings to the question. First let it choose. Then supply both answers and ask which belongs to which book.",
    )
    y = table(
        b,
        y + 11,
        ["On 1,107 reversals", "Changed", "Both right", "Assigned", "Offset limit"],
        items,
        [173, 78, 79, 80, 95],
        (4,),
        step=22,
        pt=9.35,
    )
    y = b.note(
        y + 1,
        "Even with the answer key, constant preferences for each label can achieve at most the offset limit. Assignment gives ties half. Twelve unsupported answers score zero.",
    )
    y = b.par(
        y + 10,
        "Random assignment earns 49.46%. At 33 nodes the gain was +0.86 points [-1.99, +3.72]. Against direct reading of the same fit it was -1.08 [-4.74, +2.58] after adjustment.",
    )
    y = title(b, y + 20, "B", "The small difference that matters can disappear")
    y = b.par(
        y,
        "The exact vectors differed by only 2.29% of their typical size. Predicting no change gives 100% error in the last column.",
    )
    diffs = []
    for label, m in names[1:4]:
        v = get("energy", m, measure="vector")
        diffs.append(
            (label, f"{float(v['error_pct']):.2f}%", f"{float(v['change_error_pct']):.2f}%")
        )
    assert diffs[-1][2] == "346.13%"
    y = table(
        b,
        y + 9,
        ["Same coefficient budget", "Response error", "Error on change"],
        diffs,
        [219, 140, 146],
        (3,),
        step=22,
        pt=9.5,
    )
    y = note(
        b,
        y + 19,
        "Decision",
        "Retire this answer score. The full scalar rule failed before compression. Require a richer decoder to demonstrate that it can use the vectors.",
    )
    end(
        b,
        y,
        [
            ("Paired test", evidence("SCOPE-PAIR")),
            ("Scores", REPO + "zoom/results/scope_pair_answers.csv"),
            ("Error analysis", REPO + "zoom/results/scope_pair_energy.csv"),
            ("Data", "https://aclanthology.org/2022.emnlp-main.598/"),
        ],
    )


def papers(b):
    original = row(
        "ladder_trace_breakdown",
        group="primary96",
        subset="all",
        middle="similar_avg",
        control="qwen_length",
        level="macro",
    )
    assert [round(float(original[k]), 2) for k in ("total", "remaining", "solver")] == [
        7.08,
        7.02,
        0.06,
    ]
    y = start(
        b,
        "papers",
        "Goal 01   /   attribution on scientific papers",
        "What produced the seven-point lead?",
        "The supervised reader selects nested quotations. Qwen3 4B generated summaries from the same 96 scientific papers. We measured ordered word overlap with three different reference summaries using ROUGE-L.",
    )
    y = title(b, y, "A", "Keep the reader and remove its graph solve")
    y = table(
        b,
        y,
        ["Reader", "48 words", "112 words", "224 words", "Mean"],
        [
            ("Qwen, length prompt", "28.89", "25.85", "22.05", "25.60"),
            ("One weighted update", "30.08", "41.70", "26.09", "32.62"),
            ("Solved ratings", "30.31", "41.70", "26.03", "32.68"),
        ],
        [168, 85, 90, 90, 72],
        (2, 3),
    )
    y = b.par(
        y + 2,
        "The reader predicted how much better one quotation would be than another. We kept the predictions, weights and search fixed. Replacing the complete graph solution with one weighted update retained 7.02 of the 7.08 points over Qwen. Solving contributed +0.06 points [-0.26, +0.34].",
    )
    y = title(b, y + 21, "B", "Why the middle answer made such a difference")
    y = table(
        b,
        y,
        ["Wording shared with source", "Papers", "Reader", "Qwen", "Difference"],
        [
            ("At least half", "32", "77.23", "27.82", "+49.40"),
            ("Less than half", "64", "23.93", "24.86", "-0.93"),
        ],
        [202, 63, 76, 71, 93],
        (1,),
    )
    y = b.note(
        y + 2,
        "A reference word counts if it belongs to a run of eight or more matching normalized words. This split also tracks how the reference was produced. The effects cannot be separated here. Changes use unrounded values.",
    )
    y = b.par(
        y + 13,
        "An independent sentence encoder gave a mean similarity advantage of +0.32 points [-1.05, +1.63]. Neither word overlap nor this similarity can establish whether a summary is faithful.",
    )
    y = title(b, y + 19, "C", "Does solving help on the full panel?")
    y = b.par(
        y,
        "On all 1,044 main papers the solve changed 437 paths. It helped 215, hurt 209 and tied on 13. The mean gain over one update was -0.02 points [-0.12, +0.09].",
    )
    y = note(
        b,
        y + 21,
        "What survives",
        "The reader finds useful quotations, especially when the reference shares the source wording. The graph solve adds little. This test never used the original generated field.",
    )
    end(
        b,
        y,
        [
            ("Attribution", evidence("PAPER-TRACE")),
            ("Original run", evidence("LADDER")),
            ("Cache fix", evidence("TRIANGLE")),
            ("SciZoom paper", "https://arxiv.org/pdf/2603.16131#page=5"),
            ("Similarity", REPO + "zoom/results/ladder_trace_similarity_paired.csv"),
        ],
    )


def inference(b):
    y = start(
        b,
        "cost",
        "Goal 02   /   cheaper repeated inference",
        "A large saving becomes a tie",
        "Each of three collections received 10,000 fresh questions. The earlier timer included index creation and span checks during formatting. A second source and purchase check ran after it.",
    )
    y = title(b, y, "A", "Total seconds across the three collections")
    for i, (name, v, c) in enumerate(
        [
            ("Eight reads per request", 769.875, SLATE),
            ("Earlier direct reader", 264.905367, SLATE),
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
        y + 158,
        "The queue reached 4.61× against eight reads, 1.586× against a direct two-wave reader and 0.999× against the cheapest qualifying rival. That rival shares some field features with the queue.",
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
        "Would more reuse get us to twice the speed?",
        "At today’s delivery rates and quality, spreading setup across more requests still limits the pooled ratio against the earlier direct reader to 1.685×.",
    )
    end(
        b,
        y,
        [
            ("Service clock", evidence("QUEUE-LIVE")),
            ("Direct rival", evidence("SERVICE-TRACE")),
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


def allocation(b):
    which = ("solve", "step", "direct")
    what = ("Equilibrium", "One update", "Independent gains")
    r = row("switch_effects", against="best", metric="f1")
    assert [round(float(r[k]), 3) for k in ("delta", "lo", "hi")] == [0.231, -0.155, 0.405]
    a = [
        row("switch_paths_effects", track="own", rival="step", metric="f1", component=k)
        for k in ("allocation", "proposal")
    ]
    assert [round(float(t["delta"]), 3) for t in a] == [0.237, -0.005]
    y = start(
        b,
        "allocation",
        "Goal 03   /   attribution",
        "Who gets the next full read?",
        "Replace the equilibrium reader without changing its inputs, capacity or allowance. Train each confidence estimate on separate articles. The solver could help by proposing better words or by giving the next call to the right question.",
    )
    y = title(b, y, "A", "Most of the gain survives replacing the equilibrium")
    data = []
    for name, m in zip(what, which, strict=True):
        score = row("switch_paired", mode=m, against="mixture", metric="f1")
        clock = row("switch_time", mode=m, shuffle=0)
        data.append(
            (
                name,
                f"{float(score['mine']):.2f}",
                f"+{float(score['delta']):.2f}",
                f"{float(clock['service1']):.2f} / {float(clock['service2']):.2f} s",
            )
        )
    y = table(
        b,
        y,
        ["Live reader", "F1", "Gain over mixture", "Both service clocks"],
        data,
        [164, 68, 124, 149],
        (1,),
        step=24,
    )
    y = b.par(
        y + 1,
        "The equilibrium led the stronger replacement by 0.23 points [-0.15, +0.41]. Each policy built its own index, bought 1,535 checks for 2,048 questions and verified the quoted intervals. Reversing the order changed times enough to rule out a firm speed claim.",
    )
    y = title(b, y + 21, "B", "Keep the schedule. Exchange the suggested answer.")
    grid = []
    for name, m in zip(what, which, strict=True):
        grid.append(
            (
                name,
                *(
                    f"{float(row('switch_paths_scores', track='own', bids=m, shuffle=0, proposal=k)['f1']):.3f}"
                    for k in which
                ),
            )
        )
    y = table(
        b,
        y,
        ["Schedule / suggestion", "Equilibrium", "One update", "Independent"],
        grid,
        [182, 105, 107, 111],
        (1,),
        step=24,
    )
    y = b.note(
        y + 1,
        "F1 on the same questions. The diagonal reproduces the deliveries. Other cells replay the final decision using the full checks in that row and the compact proposal in that column.",
    )
    y = b.par(
        y + 14,
        "Compared with one update, the schedule contributed +0.237 points [-0.093, +0.559]. The proposed words contributed -0.005 [-0.075, +0.029]. We averaged both orders of exchange. Fixing the full reader’s observations separately for each question gave the same point estimates.",
    )
    y = note(
        b,
        y + 23,
        "Where the larger difference came from",
        "All three readers beat a random shuffle of their priorities by 3.55 to 3.99 points. Deciding where to spend work helped on this collection. The solver’s contribution remains uncertain.",
    )
    end(
        b,
        y,
        [
            ("Live replacement", evidence("SWITCH")),
            ("Crossed decisions", evidence("SWITCH-PATHS")),
            ("Intervals", REPO + "zoom/results/switch_paths_effects.csv"),
            ("Timing", REPO + "zoom/results/switch_time.csv"),
        ],
    )


def limits(b):
    def cases(tier, mode="union", rep=0):
        return int(
            row("switch_support_limits", mode=mode, tier=tier, rep=rep, tolerance="0.01")["passes"]
        )

    assert [cases("terminal", "solve"), cases("purchased"), cases("locator", rep=1)] == [
        5605,
        6614,
        9992,
    ]
    assert (
        int(
            row("switch_limit_limits", group="all", tolerance="0.01", test="any_repair")["failures"]
        )
        == 5989
    )
    y = start(
        b,
        "limits",
        "Goal 03   /   limits of the existing choices",
        "What if we knew when to stop?",
        "Give an evaluator the answers. Can it rescue the existing queue just by choosing a different budget? On 5,989 of 10,000 resampled queues, even an optimistic allowance for future checks cannot get there.",
    )
    y = title(b, y, "A", "Require quality, half the checks and a gain at equal work")
    y = table(
        b,
        y,
        ["Choice at the one-point allowance", "Passing draws out of 10,000"],
        [
            ("Equilibrium with 1,535 checks per 2,048 requests", "86"),
            ("Best common allowance up to 1,535", "119"),
            ("Choose a measured stopping point per draw", "398"),
            ("Choose any budget and any of nine pairings", "At most 4,011"),
        ],
        [334, 171],
        (4,),
        pt=9.35,
        step=23,
    )
    y = b.par(
        y + 1,
        "The first three rows keep one ordering. The last row also allows different pairings of scores and suggestions. Even after the last measured check, the evaluator gets credit for every plausible rescue. A single new check can fix at most one answer.",
    )
    y = title(b, y + 21, "B", "Keep the original purchases and ask about quality alone")
    y = b.par(
        y,
        "Suppose we can choose words separately for each question. We ignore cost and allow the best answer and best citation to differ. The bars show the most draws that could meet all four one-point quality floors.",
    )
    y += 12
    for s, k, c in [
        ("Any equilibrium prefix", 5605, SLATE),
        ("All three readers’ purchases", 6614, TEAL),
        ("Add replies for 27 hard cases", 9992, TEAL),
    ]:
        b.label(L, y, s, 9.95, BOLD, INK)
        b.box(L + 186, y - 9, 248, 11, GRAY)
        b.box(L + 186, y - 9, 248 * k / 10000, 11, c)
        b.label(R, y, f"{k:,}", 10.1, MONO, c, "right")
        y += 25
    y = b.note(
        y - 2,
        "The scale runs from 0 to 10,000 draws. Here each question keeps the same available passages when repeated. Part A instead reallocates the work each time.",
    )
    y = b.par(
        y + 12,
        "The 27 questions came from 17 articles. Their source ranked fourth or later. Each service opened all 27 but failed to check the right passage for ten. Low confidence flagged 23 among the first 191, versus 11 for the equilibrium bid.",
    )
    y = note(
        b,
        y + 21,
        "Decision",
        "The hard decision is which passage to read next. These calculations used the answer key. Neither ceiling is a measured service result.",
    )
    end(
        b,
        y,
        [
            ("Stopping points", evidence("SWITCH-LIMIT")),
            ("Available replies", evidence("SWITCH-SUPPORT")),
            ("Missed passages", evidence("SWITCH-ACCESS")),
            (
                "Proof",
                REPO
                + "zoom/THEORY.md#1067-can-a-different-stopping-point-rescue-the-same-adaptive-queue",
            ),
            ("Costs", evidence("SUNDEW")),
        ],
    )


def benchmark(b):
    def contrast(panel, reference="authors"):
        e = row(
            "pair_release_comparisons",
            panel=panel,
            group="all",
            cluster="questions",
            first="local_2wiki" if panel == "twowiki" else "gate_10",
            second=reference,
            metric="index_exact" if panel == "twowiki" else "exact",
        )
        return f"{float(e['delta']):+.2f} [{float(e['lo']):+.2f}, {float(e['hi']):+.2f}]"

    y = start(
        b,
        "benchmark",
        "Independent comparisons   /   passage selection",
        "The comparison that changed sign",
        "On MuSiQue we beat a transferred HotpotQA model by 8.71 points. Against the authors’ MuSiQue predictions on the same questions, we trailed by 23.88.",
    )
    y = title(b, y, "A", "Did we select the complete set of sources?")
    y = table(
        b,
        y,
        ["Question set", "Published", "Ours", "Our gain in points, 95%"],
        [
            ("HotpotQA, 7,405", "7,204", "7,231", contrast("test")),
            ("MuSiQue, 1,252", "1,051", "752", contrast("musique")),
            ("2Wiki, 12,576", "12,569", "12,496", contrast("twowiki")),
        ],
        [146, 83, 74, 202],
        (2,),
    )
    y = b.note(
        y + 1,
        "The table scores published predictions. MuSiQue covers two-hop items. On 2Wiki our reader predicts the count of sources. The published procedure uses question type.",
    )
    y = b.par(
        y + 12,
        "The local wider Beam got 7,220 HotpotQA pairs. Our gain was +0.15 points [-0.07, +0.36]. Its 643 on MuSiQue reflects transfer. The released file reproduced both paper scores on all 2,417 questions.",
    )
    y = title(b, y + 22, "B", "The speed comparison used the model running here")
    y = table(
        b,
        y,
        ["768 HotpotQA questions", "Correct", "Seconds", "Time ratio"],
        [
            ("Beam, width two", "748", "817.31", "13.02×"),
            ("Simple gap, same allowance", "752", "67.51", "1.08×"),
            ("Our primary rule", "752", "62.78", "1.00×"),
            ("Our rule, higher allowance", "752", "54.57", "0.87×"),
            ("Simple gap, higher allowance", "751", "44.62", "0.71×"),
        ],
        [247, 75, 92, 91],
        (3,),
        step=23,
    )
    y = b.note(
        y + 2,
        "Ratio = row time divided by the primary rule’s time. The higher allowances change the error policy. The task starts with a supplied set of candidates. It ends with two passages, before generating an answer.",
    )
    y = b.par(
        y + 11,
        "Keeping observed quality and time together, zero of 10,000 paired block draws gave us both adequate quality and twice the speed of the cheapest qualifying alternative.",
    )
    y = note(
        b,
        y + 22,
        "Decision",
        "The live advantage over one search model is real. It shrinks to 1.075× against a simple stopping rule at the same allowance. We have no general lead.",
    )
    end(
        b,
        y,
        [
            ("Beam paper", "https://aclanthology.org/2024.naacl-long.96.pdf#page=7"),
            (
                "Published files",
                "https://github.com/canghongjian/beam_retriever/tree/902980bfb5bd47a963569ab9c3621fd5ae81204a/results/retrieval",
            ),
            ("Score audit", evidence("PAIR-RELEASE")),
            ("Local clocks", REPO + "zoom/results/pair_release_clocks.csv"),
            ("2Wiki", evidence("TWOWIKI")),
        ],
    )


def stopping(b):
    for group, n, paid in (("test", 7211, 2820), ("musique", 1051, 1076)):
        v = row("pair_release_swap_panels", group=group, rule="gate_5_safe", final="authors")
        assert int(v["correct"]) == n and int(v["delegated"]) == paid and int(v["losses"]) == 0
    y = start(
        b,
        "stopping",
        "Adaptive work   /   changing only the final reader",
        "Should we keep the early decisions?",
        "On MuSiQue, our reader stopped early on 250 questions. It got 249 right against 247 for the release. On the other 1,002 it got only 503 against 804. Almost the entire deficit came after the decision to keep reading.",
    )
    y = title(b, y, "A", "Keep the screen and substitute the published result")
    y = table(
        b,
        y,
        ["Supplied pool and rule", "Correct", "Small calls", "Full decisions"],
        [
            ("HotpotQA, release", "7,204", "0", "7,384"),
            ("Primary screen", "7,212", "4,264", "1,937"),
            ("Conservative screen", "7,211", "7,261", "2,820"),
            ("Conservative gap rule", "7,211", "3,982", "3,075"),
            ("MuSiQue, release", "1,051", "0", "1,252"),
            ("Primary screen", "1,053", "1,187", "1,002"),
            ("Conservative screen", "1,051", "1,252", "1,076"),
        ],
        [201, 77, 102, 125],
        (3, 7),
        step=22,
    )
    y = b.note(
        y + 1,
        "Every early choice stays fixed. Only deferred cases receive the archived final result. All 7,405 HotpotQA questions count. For 21 there is only one possible pair. Neither side pays for a full decision there.",
    )
    y = title(b, y + 17, "B", "The hard cases change the picture")
    y = b.par(
        y,
        "On 88 HotpotQA cases whose correct pair was missing from the proposals, the primary rule loses two correct pairs. An existing conservative rule lost none. We singled it out after seeing the results. It beat the best fixed mixture at equal full calls by 0.95 points [0.54, 1.37] in a check spanning all 50 rules.",
    )
    y = b.par(
        y + 6,
        "Its 2.62-fold reduction against calling every time hides 7,261 small calls. The simpler conservative gap rule is cheaper if a small pass costs more than 7.78% of a full one. Even the full-pass comparison loses its twofold advantage above 12.01%.",
    )
    y = b.par(
        y + 6,
        "On MuSiQue, even the most aggressive rule needed 678 full decisions. The twofold target allows at most 626. This rules out the entire menu and any fixed lottery over it.",
    )
    y = note(
        b,
        y + 23,
        "Evidence boundary",
        "These counts refer to whole pair decisions. The reduction assumes each costs the same. We have no measured time for a service making the substitutions.",
    )
    end(
        b,
        y,
        [
            ("Replayed decisions", evidence("PAIR-FALLBACK")),
            ("50 settings", REPO + "zoom/results/pair_release_swap_scope.csv"),
            (
                "Work proof",
                REPO
                + "zoom/THEORY.md#1061-what-does-the-best-query-independent-mix-of-early-decisions-cost",
            ),
            ("Historical rules", REPO + "zoom/TICKET.md"),
        ],
    )


def books(b):
    def vs(arm):
        return row("guten_controls_comparisons", method="original__all", against=arm, k=1)

    assert [int(vs("gaussian36")[k]) for k in ("mine", "other", "gains", "losses")] == [
        2001,
        2001,
        31,
        31,
    ]
    assert vs("omit")["other"] == "1979"
    y = start(
        b,
        "books",
        "Independent comparisons   /   evidence in books",
        "How strong is the book result?",
        "Three different tests ask whether the first result contains a quotation, whether a longer display covers it and whether a whole answer fits the desired word budget. Each needs its own denominator.",
    )
    y = title(b, y, "A", "GutenQA on 100 books and 3,000 questions")
    y = table(
        b,
        y,
        ["First retrieved passage", "Passages", "Share of 3,000"],
        [
            ("Contains the literal evidence", "2,001", "66.70%"),
            ("Also fits within 48 words", "14", "0.47%"),
            ("Also fits within 112 words", "93", "3.10%"),
            ("Also fits within 224 words", "449", "14.97%"),
        ],
        [275, 103, 127],
        (1,),
        step=23,
    )
    y = b.par(
        y + 1,
        "The average first result had 363 words. A short exact phrase might fit without the rest of the passage. LumberChunker reports 48.28% recall at one, but that mean cannot come from rounding a binary hit count out of these 3,000 questions. We cannot infer a lead from the two numbers.",
    )
    y = title(b, y + 21, "B", "One set of contexts, three evaluation rules")
    for j, (k, r, c) in enumerate(
        [
            ("Planned comparison", 55.70, TEAL),
            ("Full literal quote", 79.37, SLATE),
            ("Normalize both sides", 86.63, SLATE),
        ]
    ):
        t = y + j * 25
        b.label(L, t + 2, k, 10.05, BOLD, INK)
        b.box(L + 143, t - 8, 292, 11, GRAY)
        b.box(L + 143, t - 8, 292 * r / 100, 11, c)
        b.label(R, t + 2, f"{r:.2f}%", 10.25, MONO, c, "right")
    y = b.note(
        y + 72,
        "All bars use a 0 to 100% scale. Each uses the identical 3,000 returned contexts at a budget of 4,096 tokens. Those limits use the comparison tokenizer. They are different from the 4,096 words used for the novels.",
    )
    y = b.par(
        y + 13,
        "The HiChunk paper reports 65.53% against our planned 55.70%. The comparison evaluator changes one side of the match. The reported lengths of the books also differ. We keep the original score and flag the mismatch.",
    )
    y = b.par(
        y + 6,
        "On the shortlist, ordinary distance arithmetic reproduced the analytic field’s peak and location in all 4,323,000 book regions tested.",
    )
    y = note(
        b,
        y + 22,
        "What positions bought",
        "Adding positions before reranking lifted first hits from 1,979 to 2,001. Gaussian distance also reached 2,001. Each method found 31 answers the other missed.",
    )
    end(
        b,
        y,
        [
            ("Data audit", evidence("GUTEN-AUDIT")),
            ("LumberChunker", "https://aclanthology.org/2024.findings-emnlp.377.pdf#page=4"),
            ("HiChunk", "https://aclanthology.org/2026.acl-long.1372.pdf#page=7"),
            ("Replay", evidence("WISTERIA")),
            ("Positions", evidence("GUTEN-CONTROLS")),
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
        "First require a decoder of the full vector response to recover the changed answer and its source. Use unseen titles and edits that swap a person, reverse a negation or alter an exception. Only then compare direct and derivative fitting at equal stored bytes.",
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
            "The evidence reader produces useful results independently. Give it its own claims and budget.",
        ),
    ]:
        b.line(L, y - 8, R, y - 8)
        b.label(L, y + 10, label, 10.05, BOLD, TEAL)
        y = b.par(y + 10, desc, L + 137, U - 137, 10.0, 14.4, color=INK) + 15
    y = b.note(
        y + 5,
        "Most rechecks use familiar data and 10,000 paired draws of questions, books or articles. Intervals describe sample variation. They cannot capture every development choice. We count only completed tests.",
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
        formula,
        example,
        resolution,
        writer,
        title_test,
        response_test,
        restored,
        nonlinear,
        semantic,
        negation,
        quartets,
        editions,
        papers,
        inference,
        adaptive,
        allocation,
        limits,
        benchmark,
        stopping,
        books,
        funding,
    ):
        f(b)
    b.finish()


if __name__ == "__main__":
    main()
