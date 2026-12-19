"""What optimizing the distribution of reading paths does for text."""

from .layout import BOLD, GRAY, INK, MID, MIST, RUST, TEAL, WHITE, L, R, U, row

TOPIC = "BF   /   Expanding a quotation     "


def path(b):
    y = b.section(
        "expand_path",
        TOPIC + "01",
        "What makes a sentence seem important?",
        "One sentence has a single possible expansion. Another fits into many different paragraphs. Counting their paths gives the second sentence more weight, even before we have read either one.",
        0,
    )
    y = b.heading(y, "Seven legal ways to show more words")
    cx = [L + 54, L + U * 0.5, R - 54]
    for j, title in enumerate(("Opening", "Paragraph", "Larger view")):
        b.label(cx[j], y + 3, title, 9.7, BOLD, MID, "center")
    vertices = [
        (0, 0, "A"),
        (0, 2, "B"),
        (1, 0, "A1"),
        (1, 1, "B1"),
        (1, 2, "B2"),
        (1, 3, "B3"),
        (2, 0, "A1a"),
        (2, 1.3, "B left"),
        (2, 2.7, "B right"),
    ]
    points = [(cx[j], y + 32 + k * 38, title) for j, k, title in vertices]
    for first, last in (
        [(0, 2), (2, 6)] + [(1, i) for i in (3, 4, 5)] + [(i, j) for i in (3, 4, 5) for j in (7, 8)]
    ):
        x1, y1, _ = points[first]
        x2, y2, _ = points[last]
        b.line(x1 + 32, y1, x2 - 32, y2, TEAL if first in (0, 2) else MID, 1.35)
    for i, (x, h, label) in enumerate(points):
        b.box(x - 32, h - 11, 64, 22, TEAL if i in (0, 2, 6) else MIST)
        b.label(x, h + 3, label, 9.65, BOLD, WHITE if i in (0, 2, 6) else INK, "center")
    y = b.note(
        y + 180,
        "Each edge means the next excerpt preserves every earlier source word. In this example A starts one complete path. B starts three times two, or six. The graph counts possibilities, independent of quality.",
    )
    y = b.two(
        y + 15,
        (
            "A difference that cancels",
            "Suppose the reader overvalues A by five points and undervalues A1 by five. That mistake changes neither the score of the full path nor which path wins.",
        ),
        (
            "A difference that can matter",
            "Overvaluing just A by five can change the winning path. We trained the reader to care about errors in differences between the scores of complete paths.",
        ),
    )
    y = b.callout(
        y + 17,
        "The question behind the experiment",
        "How should we weight the seven possibilities? Sampling complete paths uniformly gives A only one chance in seven. We can calculate weights that protect unusual paths against large errors. Whether this helps readers is a separate test.",
    )
    b.stop(y)
    b.foot(
        "HICKORY.md   /   Illustrative graph with two openings, four paragraphs and three large views"
    )


def design(b):
    y = b.section(
        "expand_design",
        TOPIC + "02",
        "Covering the unusual choices",
        "A path’s leverage tells us how large its forecast error could be relative to the typical error. The largest leverage divided by the number of independent score coordinates is at least one.",
        0,
    )
    y = b.heading(y, "A differential equation for coverage")
    y = b.par(
        y,
        "Move probability toward paths with above-average leverage. We proved that one can make the calculation using only adjacent pairs. Each pair probability acts like a conductance in an electrical network. Effective resistances on successive pairs determine the leverage of a whole path.",
    )
    y = b.par(
        y + 5,
        "The discrete solver reweights paths by leverage, retains the new adjacent frequencies and completes them into a chain of conditional probabilities. At fixed frequencies this completion maximizes the information determinant.",
    )
    y = b.heading(y + 12, "Worst leverage relative to rank on 1,647 article graphs")
    table = [["Steps", "Fit median", "Fit worst", "Below 1.10", "Select median", "Select worst"]]
    for n in (0, 1, 2, 4, 8, 16):
        a, c = [row("hickory_design_summary", group=k, iteration=str(n)) for k in ("fit", "valid")]
        table.append(
            [
                str(n),
                f"{float(a['median']):.3f}",
                f"{float(a['worst']):.3f}",
                f"{int(a['passed']) + int(c['passed']):,}",
                f"{float(c['median']):.3f}",
                f"{float(c['worst']):.3f}",
            ]
        )
    y = b.table(y, [U - 403, 74, 69, 82, 91, 87], table, height=21, emph=(5, 6))
    y = b.note(
        y + 13,
        "The fitting group had 1,263 papers and the selection group had 384. The graphs offered 978,811 complete paths. Choosing the weights required only the graphs, without seeing any target summaries.",
    )
    y = b.callout(
        y + 13,
        "A check on every possible path",
        "On 512 smaller graphs we listed all 9,448 paths. The calculation on adjacent pairs agreed with the independent leverage calculation to within 0.000000000000025 in scaled error. The displayed ratio checks coverage, while readers care about the words.",
    )
    b.stop(y)
    b.foot("hickory_check.csv   /   hickory_design_summary.csv   /   THEORY §§858 to 862")


def accuracy(b):
    y = b.section(
        "expand_text",
        TOPIC + "03",
        "Did the better coverage help the reader?",
        "We taught the model to score each offered quotation. It chose the sequence with the largest sum. On 1,044 familiar papers this training rule failed to improve on any of five primary competitors.",
        0,
    )
    y = b.heading(y, "Word overlap on three targets, from 0 to 100")
    table = [["Choice of excerpts", "48 words", "112 words", "224 words", "Mean"]]
    for name, key in (
        ("Paths, joint training", "primary"),
        ("Independent errors", "independent"),
        ("Ordinary regression", "regression"),
        ("Earlier direct forecast", "direct"),
        ("Earlier projection", "projection"),
        ("Earlier interval field", "subview"),
        ("Other path weights", "unrestricted"),
        ("Replace words freely", "primary_free"),
        ("Best legal with key", "oracle"),
        ("Best free with key", "oracle_free"),
    ):
        x = row("hickory_summary", panel="main", method=key)
        table.append([name, *[f"{float(x[k]):.2f}" for k in ("short", "medium", "long", "macro")]])
    y = b.table(y, [U - 288, 72, 78, 78, 60], table, emph=(1, 5, 9), height=20)
    y = b.note(
        y + 15,
        "The three targets are a short statement, the main contributions and the abstract. Numbers in each column compare readers at the same cap. The joint model actually used 16.8, 103.9 and 203.6 words on average.",
    )
    y = b.heading(y + 15, "Where do the four missing points come from?")
    y = b.par(
        y,
        "The joint model scored 4.10 points below the best legal selection from the same menu. Even the best selection could gain another 1.51 points by replacing earlier words. The first loss concerns prediction. The second follows from the promise to preserve evidence.",
    )
    y = b.callout(
        y + 10,
        "A stronger bound barely moved the score",
        "Returning to uniform path probabilities with the same model settings changed the output for 611 papers. It lowered the mean by just 0.0008 points. The errors we could protect against mattered little to the final score.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "hickory_summary.csv   /   hickory_difference.csv   /   945 possible settings on 384 selector papers"
    )


def intervals(b):
    y = b.section(
        "expand_diff",
        TOPIC + "04",
        "What would count as an improvement?",
        "We required a gain at all three sizes and a positive lower bound on the mean gain over each of five other readers. The result fell short on both tests.",
        0,
    )
    y = b.heading(y, "Joint path training minus each alternative")

    def x(v):
        return L + 167 + (v + 0.30) * (U - 179) / 0.50

    for v in (-0.30, -0.20, -0.10, 0, 0.10, 0.20):
        b.line(x(v), y + 5, x(v), y + 146, INK if v == 0 else GRAY, 1 if v == 0 else 0.7)
        b.label(x(v), y + 163, f"{v:+.1f}" if v else "0", 8.8, color=MID, align="center")
    for j, (name, key) in enumerate(
        (
            ("Independent errors", "independent"),
            ("Regression", "regression"),
            ("Earlier direct", "direct"),
            ("Earlier projection", "projection"),
            ("Earlier intervals", "subview"),
        )
    ):
        a = row("hickory_difference", panel="main", metric="macro", compare=key)
        lo, mid, hi = [x(float(a[k])) for k in ("low", "difference", "high")]
        h = y + 20 + j * 28
        b.label(L, h + 3, name, 9.5, BOLD, INK)
        b.line(lo, h, hi, h, MID, 1.8)
        b.box(mid - 3.4, h - 3.4, 6.8, 6.8, RUST)
    y = b.note(
        y + 183,
        "Differences in mean ROUGE-L points with 95% simultaneous intervals. We resampled complete papers 10,000 times and allowed for five comparisons. A value above zero favors the new training.",
    )
    y = b.heading(y + 13, "A second measure and two other article sets")
    y = b.par(
        y,
        "The independent sentence encoder gave a mean cosine of 0.78239 for joint training and 0.78205 for independent errors. The nominal interval for that difference ran from -0.00099 to +0.00172. The earlier interval field scored 0.78259.",
    )
    table = [["Other papers", "Joint", "Independent", "Earlier projection", "Best legal"]]
    for label, group in (("176 transfer", "transfer"), ("919 others", "remaining")):
        table.append(
            [
                label,
                *[
                    f"{float(row('hickory_summary', panel=group, method=k)['macro']):.2f}"
                    for k in ("primary", "independent", "projection", "oracle")
                ],
            ]
        )
    y = b.table(y + 2, [U - 335, 56, 89, 116, 74], table, height=20)
    y = b.callout(
        y + 13,
        "Why retain earlier words?",
        "The model could gain 0.45 points by choosing each size separately on the main set. That decision dropped 35,674 prior words over the two expansions and affected 979 papers. The linked selections kept every earlier word.",
    )
    b.stop(y)
    b.foot(
        "hickory_semantic_summary.csv   /   hickory_semantic_difference.csv   /   All panels previously studied"
    )


def deep(b):
    y = b.section(
        "expand_deep",
        TOPIC + "05",
        "When there are thousands of levels",
        "The largest artificial graph offered 32 choices at each of 2,048 levels. A full description uses about 16.8 MB for one set of adjacent probability tables, plus the graph and workspace.",
        0,
    )
    y = b.heading(y, "An exponential step can move many levels together")
    y = b.par(
        y,
        "Imagine two independent options at every level. The first starts with a 75% chance and the second with 25%. A single ordinary update at 2,048 levels leaves the first option at 74.976%. An exponential update with a known step for this example brings it directly to 50%.",
    )
    y = b.par(
        y + 6,
        "On a general graph we multiply each probability by the exponential of its leverage times the step size, then normalize. We expand the step after progress and shrink it after a failure. Every proposal counts.",
    )
    y = b.heading(y + 14, "Peak leverage divided by rank at 2,048 levels")
    table = [["Proposals", "Ordinary", "Exponential", "Ordinary time", "Exp. time"]]
    for n in (0, 1, 2, 4, 8, 16):
        a, c = [
            row("juniper_scale", levels="2048", method=k, iteration=str(n)) for k in ("unit", "exp")
        ]
        table.append(
            [
                str(n),
                f"{float(a['relative']):.3f}",
                f"{float(c['relative']):.3f}",
                f"{float(a['wall']):.2f} s",
                f"{float(c['wall']):.2f} s",
            ]
        )
    y = b.table(y, [U - 350, 79, 97, 96, 78], table, height=20.5, emph=(4, 6))
    y = b.note(
        y + 12,
        "The number of possible paths has 1,314 decimal digits. The paths share choices, so their count says little about how many independent facts can be stored. These are numerical tests on a synthetic graph.",
    )
    y = b.callout(
        y + 14,
        "A comparison that needed another test",
        "A different rule extrapolating the same derivative looked weaker. On four deep graphs it lost 45 of 64 attempts to numerical errors. We repeated the test with a corrected calculation. The ordinary update still won on 1,598 of 1,647 real three-level graphs against the exponential method.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "juniper_scale.csv   /   juniper_binary.csv   /   juniper_paired.csv   /   THEORY §§877 to 880"
    )


def replay(b):
    y = b.section(
        "expand_replay",
        TOPIC + "06",
        "Repairing the comparison changed the winner",
        "At 2,048 levels, the previous rule subtracted two numbers near 63,489. A tiny error in the result could make the probabilities fail to sum to one on the next step.",
        0,
    )
    y = b.heading(y, "Subtract the means before summing")
    y = b.par(
        y,
        "We took out the average at each transition before combining information across levels. In exact arithmetic this gives the same derivative. We also used the actual length of a failed step when deciding how far to go on the next attempt.",
    )
    y = b.par(
        y + 6,
        "On fourteen artificial graphs, the old extrapolation failed 69 probability checks in 224 attempts. The corrected calculation passed all 448. It still turned down steps that made too little progress.",
    )
    y = b.heading(y + 12, "Distance from the ideal ratio of one")
    table = [["Levels", "Ordinary", "Exponential", "Corrected", "Exp. at 32", "Fixed at 32"]]
    for depth in (256, 512, 1024, 2048):
        line = [f"{depth:,}"]
        for k, it in (("unit", 16), ("exp", 16), ("center", 16), ("exp", 32), ("center", 32)):
            v = float(
                row("redwood_scale", levels=str(depth), method=k, iteration=str(it))["relative"]
            )
            line.append(f"{v - 1:.5f}")
        table.append(line)
    y = b.table(y, [U - 401, 70, 89, 82, 80, 80], table, height=22, emph=(4,))
    y = b.note(
        y + 10,
        "Each entry subtracts one from peak leverage divided by rank. Smaller is better. The first three columns use 16 attempts. The last two use 32 attempts, including every rejection.",
    )
    y = b.heading(y + 13, "An earlier stop also took less time")
    y = b.par(
        y,
        "Summed over all four large graphs, the corrected rule took 9.04 seconds to reach a ratio below 1.02, against 10.94 for the exponential step. The ordinary rule never got there within 32 attempts.",
    )
    y = b.callout(
        y + 11,
        "What this correction changes",
        "The exponential method still beat the ordinary step on the deep graphs. The corrected control beat the exponential step on all four at 16 attempts and three at 32. None of these timings establishes better summaries on real papers.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "redwood_scale.csv   /   redwood_replay.csv   /   redwood_threshold.csv   /   THEORY §881"
    )
