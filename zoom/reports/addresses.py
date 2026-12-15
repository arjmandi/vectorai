"""What makes a source address worth retaining?"""

from .layout import (
    BOLD,
    INK,
    LINE,
    MID,
    MONO,
    PALE,
    RUST,
    SKY,
    TEAL,
    L,
    R,
    U,
    row,
)


def pooled(b):
    y = b.section(
        "pooled",
        "D   /   Repeated judgments      11",
        "The cost of a complete view",
        "What if the fast first reader has already done enough? We timed the full service on 123 contracts. The same 17 questions recur on each new document.",
    )
    y = b.heading(y, "One document, three views per statement")
    y = b.par(
        y,
        "Each policy reads the document, chooses specialist windows, combines scores, computes three nested views and delivers the quotations. Word allowances can move between answers within one document. Application work is repeated for each reader.",
    )
    t = [["Reader", "Seconds", "F1", "With sign", "Complete"]]
    for k, label in [
        ("none", "First pass"),
        ("mixed10_32", "Review 393 windows"),
        ("constant_16", "Constant price, 800"),
        ("mixed10_16", "Mixed objective, 800"),
        ("mixed10_8", "Mixed objective, 1,611"),
        ("all", "All 13,004 windows"),
        ("batch17", "Laya, 17 statements together"),
        ("laya", "Laya, four at a time"),
    ]:
        score = row("elastic_live_scores", reader=k, rule="elastic", split="clean")
        sec = row("elastic_live_time", reader=k, rule="elastic")
        t.append(
            [
                label,
                f"{float(sec['seconds']):,.2f}",
                f"{100 * float(score['f1']):.2f}",
                f"{100 * float(score['signed']):.2f}",
                f"{float(score['zoom']):.2%}",
            ]
        )
    y = b.table(y + 6, [U - 291, 74, 57, 79, 81], t, emph=(3, 4), height=22, pt=9.1)
    y = b.note(
        y + 14,
        "Time covers 2,091 decisions on the entire collection. Scores use 109 less overlapping documents. F1 measures evidence links. With sign also requires the correct polarity. Complete counts the views showing every marked passage among 1,047 statements with evidence.",
    )
    y = b.two(
        y + 16,
        (
            "A useful saving",
            "The 800-window reader was 5.24 times as fast as the quicker Laya run [4.91, 5.58]. Evidence F1 gained 2.25 points [1.05, 3.50]. The benefit with signs required was uncertain.",
        ),
        (
            "A simpler competitor",
            "A fixed price matched the main scores and cost slightly less. Buying all 13,004 windows gained another 0.88 F1 points. Most of the time went to the specialist.",
        ),
    )
    y = b.callout(
        y + 8,
        "When quotations are the product",
        "The first pass came within 0.51 points of the mixed reader on complete views. Adding the 800 reviews cost another 99.96 seconds. Reserve that expense for decisions where identifying the relevant passages is worth more than displaying them.",
    )
    b.stop(y)
    b.foot(
        "ELASTIC-LIVE.md   /   elastic_live_time.csv   /   elastic_live_scores.csv   /   31 CPU groups"
    )


def addresses(b):
    y = b.section(
        "addresses",
        "E   /   Finding a fact      01",
        "The right article, the wrong line",
        "A film page names a director. Another article gives a birth date. To receive credit, the reader must return every marked sentence, and no others. A plausible date is beside the point.",
        2,
    )
    y = b.heading(y, "12,576 public 2Wiki questions")
    y = b.par(
        y,
        "Each request supplies ten candidate articles in an order determined by their text. The reader predicts the number and names of the sources, then the lines to show. The answers, question types and annotations are withheld. The primary panel uses the April release.",
    )
    y += 12
    b.stat(L, y + 9, "99.36%", "exact set of titles")
    b.stat(L + 173, y + 9, "88.98%", "exact supporting sentences", color=RUST)
    b.stat(L + 348, y + 9, "94.41", "support F1 out of 100", color=SKY)
    y += 64
    use = [
        ("First line only", "first"),
        ("Initial sentence classifier", "initial"),
        ("Conditional lexical model", "linear"),
        ("Combined, no article table", "plain"),
        ("Full model", "learned"),
    ]
    t = [["Same proposed articles", "Exact", "Support F1"]]
    for label, k in use:
        g = row("twowiki_apr_score", method=k)
        t.append([label, f"{float(g['em']):.2%}", f"{float(g['f1']) * 100:.2f}"])
    y = b.table(y, [U - 180, 86, 94], t, emph=(5,), height=23)
    y = b.two(
        y + 21,
        (
            "What worked",
            "Following a possible link repaired 58 title sets and damaged eight. Three ways of combining link probabilities made identical choices. Learning the links mattered more than the last calculation.",
        ),
        (
            "What failed",
            "The 95% exact and 98 F1 targets both failed. Exact support reached 98.05% on questions needing only opening lines and 81.06% when at least one later line was required.",
        ),
    )
    y = b.callout(
        y + 9,
        "How strong is the external comparison?",
        "On the aligned December edition, published Beam Retrieval outputs found 12,569 title sets, versus 12,496 here. Supplying those titles raised our December sentence score only from 91.09% to 91.58%. Beam used the supplied question type to set the hop count. We inferred it.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "TWOWIKI-FIT.md   /   twowiki_apr_score.csv   /   twowiki_beam_pairs.csv   /   Theory 312-313"
    )


def orders(b):
    y = b.section(
        "orders",
        "E   /   Finding a fact      02",
        "Which articles merit another read?",
        "The first pass can accept a one-line answer, reuse consistent training history or search with a term model. A second reader can correct errors. Sometimes it reverses a good answer.",
        2,
    )
    y = b.heading(y, "A separate question for the cheaper route")
    y = b.par(
        y,
        "Keep the fast title selector fixed. Estimate the chance of all lines being right under each review plan, less a price for the work. On 12,576 questions the chosen rule reread 23,770 of 152,883 lines. The 10% allowance used in training became 15.55% on these harder questions.",
    )
    y += 9
    for label, method in [
        ("No review", "none"),
        ("Static mixture", "mix"),
        ("Joint decision", "joint"),
        ("Estimated risk", "risk"),
        ("Full review", "full"),
    ]:
        if method == "mix":
            v = float(row("twowiki_apr_fixed", method="joint")["mix"])
        else:
            v = float(row("twowiki_apr_score", method=method)["em"])
        color = TEAL if method == "joint" else (RUST if method == "mix" else SKY)
        pos = L + 123
        end = R - 72
        b.label(L, y + 10, label, 9.3, BOLD if method in ("joint", "mix") else MONO, INK)
        b.line(pos, y + 7, end, y + 7, LINE, 1.3)
        x = pos + (v - 0.865) / 0.025 * (end - pos)
        b.dot(x, y + 7, 4.2, color)
        b.label(R, y + 10, f"{v:.2%}", 9.4, BOLD, color, "right")
        y += 20
    b.label(pos, y + 8, "86.5%", 8, MONO, MID, "center")
    b.label(end, y + 8, "89%", 8, MONO, MID, "center")
    b.label((pos + end) / 2, y + 8, "Exact support", 8.5, MONO, MID, "center")
    y = b.note(
        y + 30,
        "The fixed mixture can use the labels to choose among 64 plans at the same expected review volume as the joint decision. Estimated risk spent 3,125 more lines. All intervals below use paired sampling.",
    )
    y = b.two(
        y + 16,
        (
            "The gain from choice",
            "Exact support gained 1.37 points [0.80, 1.75] over that mixture and fell 0.17 points relative to full review. The intervals adjust for nine planned comparisons.",
        ),
        (
            "The cost of choice",
            "On 10,000 fresh requests the joint rule took 6.80 seconds against 18.79 for full review. A cheaper risk rule took 4.87 seconds with 0.45 points less exact support.",
        ),
    )
    y = b.heading(y + 12, "At a million decisions")
    y = b.par(
        y,
        "With independent outcomes, sort the gains in log reliability per unit cost. One prefix of that order is optimal at a given price, or buy nothing. We proved this and checked it against all 25,152 decisions across both editions.",
    )
    y = b.note(
        y + 7,
        "The planner took 0.129 seconds for 1,048,576 simulated choices. The real service enumerated all subsets of two or four articles per question. Its time includes prediction and serialization.",
    )
    y = b.callout(
        y + 7,
        "What did the extra review change?",
        "Compared with accepting the first pass, the joint rule corrected 308 evidence sets and damaged 88. A direct sum of predicted gains tied its overall score at a slightly higher volume.",
    )
    b.stop(y)
    b.foot(
        "twowiki_apr_effects.csv   /   twowiki_live_apr.csv   /   twowiki_scale.csv   /   Theory 316-317"
    )


def edition(b):
    y = b.section(
        "edition",
        "E   /   Finding a fact      03",
        "A citation that survives a new edition",
        "Keep the words of one article. Change where a sentence ends. A saved sentence number can now identify something else, even when the evidence itself never moved.",
        0,
    )
    y = b.heading(y, "Separate finding evidence from carrying a known quote")
    y = b.par(
        y,
        "Both 2Wiki editions retained the order of every non-whitespace character in all 125,237 paired articles. Count one unit per visible character. The integral of that density gives two endpoint ranks for a quotation. These ranks survive a change of sentence boundaries.",
    )
    y += 4
    b.box(L, y, U, 111, PALE)
    b.label(
        L + 14, y + 18, "ILLUSTRATION     /     SAME CHARACTERS, NEW SENTENCE CUT", 8.5, MONO, MID
    )
    for i, (tag, suffix) in enumerate([("Old", "Second segment"), ("New", "End of first segment")]):
        pos = y + 44 + i * 39
        b.label(L + 14, pos, tag, 9.4, BOLD, INK)
        x = L + 64
        if not i:
            b.box(x, pos - 14, 85, 21, "#DFE4E4")
            b.box(x + 89, pos - 14, 109, 21, "#D2E9DF")
            b.line(x, pos + 9, x + 84, pos + 9, MID, 1)
            b.line(x + 90, pos + 9, x + 198, pos + 9, TEAL, 1)
        else:
            b.box(x, pos - 14, 198, 21, "#DFE4E4")
            b.box(x + 89, pos - 14, 109, 21, "#D2E9DF")
            b.line(x, pos + 9, x + 198, pos + 9, MID, 1)
        b.label(x + 6, pos, "The gate shut.", 8.9, MONO, INK)
        b.label(x + 95, pos, "At noon it opened.", 8.9, MONO, TEAL)
        b.label(x + 217, pos, suffix, 9.5, BOLD, MID)
    y = b.note(
        y + 127,
        "The highlighted positions stay fixed. A verbatim quotation still needs its original whitespace. For example, “now here” and “nowhere” have identical streams under this normalization.",
    )
    y = b.heading(y + 14, "Refining each endpoint")
    data = [["Precision", "Exact sets", "Extra characters", "Missing"]]
    for k, label in [
        ("ordinal", "Reuse numbers"),
        ("d4", "4 bits"),
        ("d8", "8 bits"),
        ("d12", "12 bits"),
        ("d13", "13 bits"),
        ("d20", "20 bits"),
    ]:
        g = row("twowiki_coordinates_rules", rule=k)
        data.append([label] + [f"{int(g[v]):,}" for v in ("exact", "extra", "missing")])
    y = b.table(y, [U - 312, 92, 134, 86], data, height=21, emph=(5,), pt=9.1)
    y = b.par(
        y + 20,
        "All 30,687 supplied quotations were located exactly by direct offsets, and by searching for the normalized substring. No quotation repeated in its own article. Adaptive precision saved 3.92% of endpoint bits against direct offsets, before storing any source text.",
    )
    b.stop(y)
    b.foot(
        "COORDINATES.md   /   twowiki_coordinates_rules.csv   /   twowiki_cross.csv   /   Theory 314-315"
    )
