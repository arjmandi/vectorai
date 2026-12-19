"""What can be skipped inside a new request to a prepared article?"""

from .layout import BOLD, GRAY, INK, MID, RUST, TEAL, L, U, row

TOPIC = "BD   /   Reading the question     "
PRIMARY = "influence_24_12_freeze"


def effect(b):
    y = b.section(
        "suffix_effect",
        TOPIC + "01",
        "Which words change a response?",
        "The reader has already stored the entire article. Now let it see all four options. Can it work out which parts of this new request need to travel all the way through the model?",
        0,
    )
    y = b.heading(y, "Consider one attention head and three positions")
    y = b.par(
        y,
        "An attention head takes a weighted average. Our first position receives more than half the attention. Yet removing it leaves the average exactly where it was.",
    )
    y += 10
    x = L + 78
    w = 129
    y0 = y + 24
    z = L + 372
    b.label(x, y, "Attention", 9.75, BOLD, MID)
    b.label(L + 216, y, "Value", 9.75, BOLD, MID)
    b.label(z, y, "Effect of a small increase", 9.75, BOLD, MID, "center")
    for j, (p, v, change) in enumerate(((0.55, "0", 0), (0.35, "-1", -0.35), (0.10, "+3.5", 0.35))):
        h = y0 + j * 33
        b.label(L, h + 3, f"Word {j + 1}", 10.15, BOLD, INK)
        b.box(x, h - 7, w * 0.80, 9, GRAY)
        b.box(x, h - 7, w * 0.80 * p / 0.6, 9, TEAL)
        b.label(x + w, h + 2, f"{p:.0%}", 9.15, color=MID, align="right")
        b.label(L + 241, h + 2, v, 9.95, color=INK, align="right")
        if change:
            b.box(
                z + min(change, 0) * 136, h - 7, abs(change) * 136, 9, RUST if change < 0 else TEAL
            )
        b.label(
            z + (-57 if change < 0 else 57 if change else 8),
            h + 2,
            ("-0.35" if change < 0 else "+0.35" if change else "0"),
            9.4,
            BOLD,
            RUST if change < 0 else TEAL,
            "right" if change < 0 else "left",
        )
    b.line(z, y0 - 13, z, y0 + 74, MID, 1)
    y = b.note(
        y0 + 97,
        "The output is 0.55 × 0 + 0.35 × (-1) + 0.10 × 3.5 = 0. The final column gives the derivative with respect to the corresponding log weight. Values in this illustration have one coordinate.",
    )
    y = b.heading(y + 16, "A different signal from the same head")
    y = b.par(
        y,
        "The derivative equals the probability of a position times its displacement from the current average. Word 3 has only 10% of the weight. Its displacement is large enough to give it just as much local influence as word 2.",
    )
    y = b.par(
        y + 10,
        "Across a real question, add the squared lengths of these changes over the last eight queries, all 32 heads and four consecutive blocks. Keep the highest scoring positions and always keep the final one.",
    )
    y = b.callout(
        y + 15,
        "The test must include a real intervention",
        "Words 2 and 3 together have zero effect on this average. Their individual scores are large. A local derivative cannot predict every group deletion, or how the following layers will respond.",
        warm=True,
    )
    b.stop(y)
    b.foot("ELM.md   /   THEORY §§847 to 850   /   Worked illustration with three scalar values")


def freeze(b):
    y = b.section(
        "suffix_freeze",
        TOPIC + "02",
        "Freeze, discard or keep reading?",
        "At a chosen layer we let twelve positions continue to change. Every other position in the question can disappear or keep supplying information from its last available state.",
    )
    y = b.heading(y, "The stored article stays available to every question")
    a = L + 124
    w = (U - 124) / 28
    for j, (name, tag) in enumerate(
        (("Read all", "all"), ("Discard the rest", "omit"), ("Freeze the rest", "freeze"))
    ):
        h = y + 11 + j * 42
        b.label(L, h + 5, name, 9.7, BOLD, INK)
        for k in range(28):
            x = a + k * w
            b.box(x, h - 4, w - 2, 9, TEAL)
            b.box(
                x,
                h + 7,
                w - 2,
                9,
                TEAL if k < 24 or tag == "all" else RUST if tag == "freeze" else GRAY,
            )
    y = b.note(
        y + 129,
        "Each column is a model layer. The top strip shows active positions. The lower strip shows the others. A frozen position in orange still supplies a fresh key and value in each later block.",
    )
    y = b.heading(y + 15, "Answers on the first 180 questions")
    table = [["Layer of decision", "Discard", "Freeze", "Hard, discard", "Hard, freeze"]]
    for depth in (8, 12, 15, 20, 24):
        d, e = [
            row("elm_screen_all", method=f"influence_{depth}_12_{k}") for k in ("omit", "freeze")
        ]
        table.append([str(depth), d["correct"], e["correct"], d["hard"], e["hard"]])
    y = b.table(y, [U - 332, 66, 65, 101, 100], table, emph=(5,), height=20)
    y = b.note(
        y + 12,
        "The ordinary vote at layer 28 gave 145 correct answers, including 41 on the 55 difficult questions. Each option was a letter in a four-way choice.",
    )
    y = b.par(
        y + 14,
        "At layer 24, freezing recovered 24 more correct answers than deleting. Cutting at layer 8 left both versions near the 45 successes expected from uniform random guesses.",
    )
    y = b.callout(
        y + 12,
        "A limit on the possible saving",
        "Even eliminating every operation in the final four blocks would save only four of 28 blocks of work. Scoring the positions and continuing to project frozen states both cost extra.",
    )
    b.stop(y)
    b.foot("elm_screen_all.csv   /   10 QuALITY articles used to choose the settings")


def finalists(b):
    y = b.section(
        "suffix_select",
        TOPIC + "03",
        "What survived the screening?",
        "We tested 120 ways to shorten the question. On a second group of 19 articles we chose one of two finalists for each way of scoring the positions.",
    )
    y = b.heading(y, "Six rules, all making the cut at layer 24")
    table = [["Priority", "Active", "Correct", "Difficult", "Same vote", "Work"]]
    base = row("elm_confirm_all", method="vote28")
    table.append(
        ["Continue fully", "All", base["correct"], base["hard"], base["vote_same"], "100.0%"]
    )
    for label, rule in (
        ("Differential effect", "influence"),
        ("Question structure", "structure"),
        ("Last positions", "tail"),
        ("Even spacing", "uniform"),
        ("Four attention layers", "cross"),
        ("One attention layer", "single"),
    ):
        n = 24 if rule == "structure" else 12
        z = row("elm_confirm_choices", method=f"{rule}_24_{n}_freeze")
        table.append(
            [
                label,
                str(n),
                z["correct"],
                z["hard"],
                z["vote_same"],
                f"{float(z['macs']) / float(base['macs']):.1%}",
            ]
        )
    y = b.table(y, [U - 314, 47, 51, 64, 88, 64], table, emph=(2,), height=21)
    y = b.note(
        y + 12,
        "The 354 questions included 137 difficult ones. Work counts the main multiply-accumulates, including the score probes, frozen projections and masked attention products. It excludes the cost of writing the article.",
    )
    y = b.heading(y + 15, "A strong simple comparison")
    y = b.par(
        y,
        "The single attention layer got four more answers right than the differential score. The four-layer version uses the maximum aggregate attention across the four blocks. We tested that scoring rule on the new question only.",
    )
    y = b.par(
        y + 10,
        "The visible structure is another clue. Keeping four positions from each of six parts gives the question, every option and the final instructions a voice in the remaining computation.",
    )
    y = b.callout(
        y + 15,
        "What we fixed before looking at new articles",
        "Freeze after layer 24 and continue on 12 positions selected by differential influence. Compare with all five other rules at equal width and with the ordinary readers. Count time on separate calls.",
    )
    b.stop(y)
    b.foot(
        "elm_confirm_all.csv   /   elm_confirm_choices.csv   /   ELM.md   /   Mcdanel et al., 2026"
    )


def result(name):
    return row("elm_summary", source="all", method=name)


def transfer(b):
    y = b.section(
        "suffix_transfer",
        TOPIC + "04",
        "Did the earlier answer still win?",
        "We kept 31 other articles separate until all settings were fixed. A forecast of the change in answer through layer 28 did best among the cheaper readers. The complete model gave four more correct answers.",
    )
    y = b.heading(y, "All 509 questions, including 190 difficult ones")
    table = [["Which positions changed?", "Right", "Hard", "Read", "Total", "Pass"]]
    methods = (
        ("All positions, 36 layers", "tile"),
        ("Vote at 20", "vote20"),
        ("Vote at 24", "vote24"),
        ("Raw result at 28", "raw28"),
        ("Vote at 28", "vote28"),
        ("Change forecast at 28", "change28"),
        ("Differential effect", PRIMARY),
        ("Structure, 12 active", "structure_24_12_freeze"),
        ("Structure, 24 active", "structure_24_24_freeze"),
        ("Last positions", "tail_24_12_freeze"),
        ("Even spacing", "uniform_24_12_freeze"),
        ("One attention layer", "single_24_12_freeze"),
        ("Four attention layers", "cross_24_12_freeze"),
    )
    for name, key in methods:
        v = result(key)
        table.append(
            [
                name,
                v["correct"],
                v["hard"],
                f"{float(v['reader']):.2f}",
                f"{float(v['total']):.2f}",
                "Yes" if int(v["sample_joint"]) else "No",
            ]
        )
    y = b.table(y, [U - 260, 45, 46, 63, 61, 45], table, emph=(1, 6, 7), height=19.5)
    y = b.note(
        y + 13,
        "Times in seconds for 81 groups of questions. Read includes selecting the positions and returning one of four letters. Total adds the full cost of writing each article once at the depth needed. Common model startup and preparing token IDs are separate.",
    )
    y = b.heading(y + 16, "What counted as passing?")
    y = b.par(
        y,
        "Lose at most one percentage point against both the full model and the complete vote at 28, on both subsets. That required 390 correct overall and 129 on difficult questions.",
    )
    y = b.callout(
        y + 12,
        "The ranking changed",
        "On the earlier 29 articles, the layer-28 vote got 15 more right than the full model. On these articles it got ten fewer. The single change forecast passed on observed counts. Its uncertainty still allows a loss greater than one point.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "elm_summary.csv   /   QuALITY training articles 1 through 31 outside the Gutenberg collection"
    )


def difference(b):
    y = b.section(
        "suffix_difference",
        TOPIC + "05",
        "What did the derivative contribute?",
        "Give both readers the same positions to choose from, the same number of active words, the same layers and the same final vote. Which score is better at choosing the twelve words?",
        2,
    )
    y = b.heading(y, "The two readers disagreed on 16 of 509 questions")
    x = L
    w = U / 16
    for i in range(16):
        h = y + 11
        b.box(x + i * w + 1, h, w - 3, 26, TEAL if i < 5 else RUST if i < 15 else GRAY)
    y = b.note(
        y + 54,
        "From left to right, the differential score repaired five errors made by four-layer attention, lost ten correct decisions and changed one wrong answer to another.",
    )
    y = b.heading(y + 18, "Change in accuracy, percentage points")
    y += 18
    zero = L + U * 0.72
    step = 37
    for j in range(-6, 3, 2):
        xx = zero + j * step
        b.line(xx, y - 8, xx, y + 77, MID if j == 0 else GRAY, 1)
        b.label(xx, y - 14, f"{j:+d}" if j else "0", 8.6, color=MID, align="center")
    for j, (label, col) in enumerate((("All questions", "correct"), ("Difficult", "hard"))):
        z = row("elm_effects", method=PRIMARY, reference="cross")
        value, lo, hi = [float(z[p + col]) * 100 for p in ("", "lo_", "hi_")]
        h = y + 13 + j * 41
        b.label(L, h + 3, label, 9.7, BOLD, INK)
        b.line(zero + step * lo, h, zero + step * hi, h, RUST, 1.8)
        b.box(zero + step * value - 3.5, h - 3.5, 7, 7, RUST)
        b.label(L + U, h + 3, f"{value:+.2f}", 9.7, BOLD, RUST, "right")
    y = b.note(
        y + 96,
        "The 95% ranges come from resampling the 31 articles as units. The overall interval spans -2.40 to +0.40 points. The difficult interval runs from -5.56 to 0.00.",
    )
    y = b.two(
        y + 20,
        (
            "Where the difference came from",
            "The differential rule lost one correct answer on the 22 Slate articles. On the other nine articles it lost four. On difficult questions alone it corrected two errors and made seven new ones.",
        ),
        (
            "What it cost",
            "The attention score took 143.86 seconds to answer all the questions. The differential version took 144.48. The accuracy difference is uncertain. Neither result supports a practical advantage for the derivative.",
        ),
    )
    y = b.callout(
        y + 17,
        "The right comparison for a new score",
        "A complete vote changes every question position. It cannot tell us whether the derivative selected better positions than another ranking at the same width. That comparison requires keeping the rest of the computation fixed.",
    )
    b.stop(y)
    b.foot("elm_effects.csv   /   elm_summary.csv   /   10,000 paired article resamples")


def reuse(b):
    y = b.section(
        "suffix_limit",
        TOPIC + "06",
        "Can more questions pay for the article?",
        "Ask a second set of questions from the same distribution. The reader can reuse all its work on the article. Its work on each new question remains.",
        1,
    )
    y = b.heading(y, "Seconds for 31 articles and 509 questions")
    x = L + 123
    w = (U - 172) / 581
    for i, (label, k) in enumerate(
        (("Full model", "tile"), ("Change forecast", "change28"), ("Differential effect", PRIMARY))
    ):
        r = result(k)
        a, c = [float(r[name]) for name in ("writer", "reader")]
        h = y + 11 + 41 * i
        b.label(L, h + 4, label, 9.9, BOLD, INK)
        b.box(x, h - 12, w * a, 25, TEAL)
        b.box(x + w * a, h - 12, w * c, 25, RUST)
        for t, xx in ((a, x + w * a / 2), (c, x + w * (a + c / 2))):
            b.label(xx, h + 4, f"{t:.2f}", 9.3, BOLD, "#ffffff", "center")
        b.label(x + w * (a + c) + 7, h + 4, f"{a + c:.2f}", 9.2, BOLD, INK)
    y = b.note(
        y + 131,
        "Green shows a single writing pass. Orange shows processing the questions. For matched comparisons, each method was charged its own required depth, including when another method used that same depth.",
    )
    y = b.heading(y + 16, "Relative speed of the differential reader")
    table = [["Other reader", "One set", "Ten sets", "Limit", "2× possible?"]]
    for label, k in (
        ("Full model", "tile"),
        ("Vote at 28", "vote28"),
        ("Change forecast", "change28"),
        ("Four attention layers", "cross_24_12_freeze"),
    ):
        v = row("elm_crossover", method=PRIMARY, control=k, factor=2)
        table.append(
            [
                label,
                *[f"{float(v[a]):.3f}×" for a in ("once", "ten", "limit")],
                "No" if v["region"] == "never" else "Yes",
            ]
        )
    y = b.table(y, [U - 300, 61, 72, 64, 103], table, emph=(3,), height=20)
    y = b.note(
        y + 11,
        "Ten sets and the limit are projections at the measured rates. The ratio divides the other reader’s time by the differential reader’s. It ignores whether the answers met the quality requirement.",
    )
    y = b.par(
        y + 16,
        "Freezing saves 157,468 updates out of 1,273,300. It reduces arithmetic on the question by 11.55%. Both the vote and differential reader still store 10.46 GiB for these articles in aggregate.",
    )
    y = b.callout(
        y + 15,
        "Where savings must come from",
        "At these rates the differential reader needs more than half the time of the full model both to prepare the articles and to answer new questions. A larger gain has to change what happens before layer 24.",
        warm=True,
    )
    b.stop(y)
    b.foot("elm_crossover.csv   /   elm_summary.csv   /   45,475 request tokens")
