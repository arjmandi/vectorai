"""What higher resolution preserves, loses or fails to reveal."""

from .layout import BOLD, LINE, MONO, RUST, SANS, SLATE, TEAL, L, R, U, row, rows

TOPIC = "V   /   What resolution buys      "


def depths(b):
    y = b.section(
        "depths",
        TOPIC + "01",
        "Can 99 depths serve a million sites?",
        "For a field of independent inspections we bounded the sum of errors across all prices. That also bounds the error of any subtotal, even a subset selected after seeing the estimates. The placement of samples matters.",
        2,
    )
    y = b.heading(y, "How many common samples are sufficient?")
    pts = [x for x in rows("shore_scalar") if x["method"] == "packed" and x["a"] == "0.25"]
    left, top = L + 33, y + 5

    def xy(x, p):
        return left + (R - left - 10) * (x - 4) / 46, top + 119 - p * (119 / 250)

    for n in (0, 100, 200):
        xx, yy = xy(4, n)
        b.label(left - 8, yy + 3, str(n), 8.55, MONO, SLATE, "right")
        b.line(xx, yy, R - 10, yy, LINE)
    for x in (4, 10, 20, 30, 40, 50):
        xx, yy = xy(x, 0)
        b.label(xx, yy + 15, str(x), 8.55, MONO, SLATE, "center")
    curve = [xy(int(t["n"]).bit_length() - 1, int(t["nodes"])) for t in pts]
    b.polyline(curve, TEAL, 1.8)
    for x, p in curve:
        b.dot(x, p, 2.4, TEAL)
    x, p = xy(20, 99)
    b.dot(x, p, 4, RUST)
    b.label(x - 12, p - 16, "99 depths", 9.3, BOLD, RUST, "right")
    b.label(x - 12, p - 4, "1,048,576 sites", 8.65, MONO, RUST, "right")
    b.label(
        R - 15,
        top + 100,
        "Horizontal axis gives log base 2 of site count",
        8.25,
        SANS,
        SLATE,
        "right",
    )
    y = b.note(
        top + 156,
        "These are checks of a scalar formula for equal sites with two possible outcomes. At 2 to the power 50 we tested only the formula. We computed full vectors up to 1,048,576 sites.",
    )
    y = b.heading(y + 12, "What happened on the full million-entry calculation?")
    table = [["Rule", "Points", "Equal error", "Seconds", "Skew error", "Seconds"]]
    for key, name in (
        ("fast_sinc", "Earlier grid"),
        ("lattice", "Log odds"),
        ("packed", "Compressed"),
        ("stable", "Compensated"),
    ):
        a, z = [
            row("shore_vectors", problem=m, n=1048576, method=key) for m in ("symmetric", "skew")
        ]
        table.append(
            [
                name,
                a["nodes"],
                *[
                    s
                    for r in (a, z)
                    for s in (f"{float(r['l1']):.2e}", f"{float(r['seconds']):.3f}")
                ],
            ]
        )
    y = b.table(y, [U - 367, 55, 89, 67, 89, 67], table, height=22, pt=9.25, emph=(4,))
    y = b.note(
        y + 14,
        "Sum of absolute errors. Ordinary rounding on the compressed grid missed the skewed target of 1 in 100 billion. Preserving lost digits in long sums and products repaired it, with a higher time cost.",
    )
    y = b.callout(
        y + 7,
        "The number of useful depths and the amount of work differ",
        "The required sample count grows logarithmically in the worst case for fixed positive rules in this family. Writing out all the prices still requires at least one operation per site.",
    )
    b.stop(y)
    b.foot(
        "evidence/SHORE.md   /   shore_scalar.csv   /   shore_vectors.csv   /   THEORY.md §§475 to 480"
    )


def disappearing(b):
    y = b.section(
        "disappearing",
        TOPIC + "02",
        "A paragraph can leave and return",
        "Group 32 question directions. One word must answer all the directions in its group. Splitting a group lets each half choose a better word. Every paragraph's score can only rise. Its place in the ranking can still fall.",
        0,
    )
    y = b.heading(y, "One question about The Last Man")
    sample = [r for r in rows("fans_test_bounds") if r["book"] == "34" and r["query"] == "4"]
    if len(sample) != 8:
        raise ValueError("Check refinement samples")
    top = y + 17
    left = L + 24
    b.label(
        L, y + 1, "How many of the final eight passages are already visible?", 9.25, SANS, SLATE
    )
    for i in (0, 2, 4, 6, 8):
        line_y = top + 12 * (8 - i)
        b.line(left, line_y, R - 10, line_y, LINE)
        b.label(left - 6, line_y + 3, str(i), 8.75, MONO, SLATE, "right")
    pts = []
    for i, s in enumerate(sample):
        x = left + i * (R - 10 - left) / 7
        pts.append((x, top + 96 * (1 - float(s["overlap"]))))
        b.label(x, top + 111, s["width"], 8.7, MONO, SLATE, "center")
    b.polyline(pts, TEAL, 2)
    b.line(*pts[1], *pts[2], RUST, 2.3)
    for i, (x, v) in enumerate(pts):
        b.dot(x, v, 3.8, RUST if i == 2 else TEAL)
    b.label(pts[2][0] + 11, pts[2][1] + 6, "Three of eight", 9.15, BOLD, RUST)
    b.label(R - 10, top + 84, "Groups of question directions", 8.7, SANS, SLATE, "right")
    y = b.note(
        top + 133,
        "The fifth question of edition 34, chosen to show a large reversal. Moving from two groups to four lowered the mean score error from 0.0084 to 0.0067. The number of final winners present fell from five to three.",
    )
    y = b.heading(y + 11, "What did 1,953 searches cost after encoding?")
    table = [["Search", "Groups", "Seconds", "Exact lists", "Addresses"]]
    for k, name in (
        ("direct", "Scan original vectors"),
        ("full__margin2959", "All directions and margin"),
        ("inflated_16__fixed63", "Sixteen groups, 63 checks"),
        ("pool_16__fixed62", "Simple groups, 62 checks"),
    ):
        t = row("fans_test_outcomes", group="all", method=k)
        table.append(
            [
                name,
                f"{float(t['width']):.0f}",
                f"{float(t['seconds']):.3f}",
                f"{int(t['n_exact']):,}",
                f"{100 * float(t['overlap']):.2f}%",
            ]
        )
    y = b.table(y, [U - 293, 58, 72, 78, 85], table, height=23, emph=(3,))
    y = b.note(
        y + 15,
        "The primary recovered 15,535 of 15,624 individual addresses. The adjusted lower limit for whole lists was 94.996%, just short of 95%. Verification requires keeping the original vectors too.",
    )
    y = b.callout(
        y + 6,
        "Does a smoother trajectory help?",
        "In 100 examples, 58 temporarily lost an eventual winner along the discrete refinement. We saw 13 losses when sampling the continuous path at nine points. Nine samples could miss other reversals.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "evidence/FANS.md   /   fans_test_bounds.csv   /   fans_test_outcomes.csv   /   THEORY.md §§467 to 470"
    )


def additions(b):
    y = b.section(
        "additions",
        TOPIC + "03",
        "Do earlier answers stay put?",
        "Each of 1,959 requests asks for all distinct answers in a document. A score for each name measures its chance of occurring at least once. After a name appears, both the text and the location of its quotation stay fixed.",
        0,
    )
    y = b.heading(y, "What changed when the user asked for more?")
    table = [["View", "Shown", "Missing", "Extra", "Exact F1", "Whole sets"]]
    for name, key in (
        ("Short", "ends_any_strict"),
        ("Primary", "ends_any"),
        ("Long", "ends_any_wide"),
    ):
        r = row("enumeration_scores", method=key, panel="expanded")
        table.append(
            [
                name,
                *[f"{int(r[v]):,}" for v in ("n_output", "omitted", "added")],
                f"{100 * float(r['em_f1']):.2f}",
                f"{100 * float(r['whole']):.2f}%",
            ]
        )
    y = b.table(y, [U - 373, 68, 70, 62, 81, 92], table, height=25, emph=(2,))
    y = b.note(
        y + 15,
        "The first increase added 53 correct names and 55 extras. The second added 54 correct names and 76 extras. The longer view improved pooled F1 and lost three completely correct sets.",
    )
    y = b.heading(y + 16, "Where does the published reader still lead?")
    table = [["Reader", "All", "Multiple", "Unseen text", "Whole sets"]]
    for k, name in (
        ("bio_argmax", "Independent tags"),
        ("chain_count", "Constrained tags"),
        ("same_span", "Strongest single mention"),
        ("ends_any", "All mentions of a name"),
        ("paper", "Released SpanQualifier"),
    ):
        vals = [
            row("enumeration_scores", method=k, panel=p) for p in ("expanded", "multi", "unseen")
        ]
        table.append(
            [
                name,
                *[f"{100 * float(v['em_f1']):.2f}" for v in vals],
                f"{100 * float(vals[0]['whole']):.2f}%",
            ]
        )
    y = b.table(y, [U - 311, 53, 78, 93, 87], table, height=24, emph=(4, 5), pt=9.15)
    y = b.note(
        y + 15,
        "Exact F1 uses the official scoring rule, including credit for correctly empty answers. The expanded validation set has 653 questions each with zero, one and several answers. For 1,691 questions the exact passage was absent from fitting and selection.",
    )
    y = b.callout(
        y + 9,
        "What would knowing just one fact buy?",
        "Giving our reader the true yes or no answer to whether the document contained any answer raised F1 to 73.50. Supplying the exact count reached 73.92. Neither fact is normally known in advance.",
    )
    b.label(
        L,
        y + 21,
        "MultiSpanQA evaluation     >",
        9.0,
        BOLD,
        TEAL,
        link="https://multi-span.github.io/",
    )
    b.label(
        R,
        y + 21,
        "Released model     >",
        9.0,
        BOLD,
        TEAL,
        "right",
        link="https://huggingface.co/ivabojic/deberta-v3-base_MultiSpanQA/tree/e30b0b5d2dc4b89fb96eb0cd601fe4123ca86f72",
    )
    b.stop(y + 23)
    b.foot("evidence/ENUMERATION.md   /   enumeration_scores.csv   /   enumeration_nesting.csv")


def charges(b):
    y = b.section(
        "charges",
        TOPIC + "04",
        "What does the next view cost?",
        "A model can score the start and end of an answer once. The next display can change which answers qualify without paying to read the entire question again. A new question still requires a new pass.",
    )
    y = b.heading(y, "A fresh read on the released SpanQualifier model")
    y = b.table(
        y,
        [U - 296, 74, 72, 72, 78],
        [
            ["192 questions", "Setup", "Encoder", "Head", "Service"],
            ["Full grid", "2.64", "31.31", "38.57", "72.91"],
            ["Gather only valid pairs", "3.00", "31.05", "5.49", "39.79"],
            ["Share linear products", "2.58", "30.84", "4.88", "38.55"],
        ],
        height=25,
        emph=(3,),
    )
    y = b.note(
        y + 16,
        "Seconds for the wider configuration, including other service overhead. All answer strings and addresses agreed. The direct competitor uses the same restriction on which pairs can appear. Its runtime was only 3.2% longer.",
    )
    y = b.heading(y + 15, "Changing 17 displays after computing these scores")
    y = b.par(
        y,
        "Preparing the list of addresses and returning all 3,264 displays took 41.15 ms. Checking every score again at each cutoff took 473.77 ms. Both the direct reader and the factored one could reuse the display calculation.",
    )
    y = b.heading(y + 16, "A different reader with 120,000 previously scored requests")
    table = [["Method", "1 price", "3 prices", "65 prices", "257 prices"]]
    for k, label in (
        ("online", "Solve again"),
        ("restart", "Two checks then solve"),
        ("trim_restart", "Discard then solve"),
        ("trim_compiled", "Discard then look up"),
    ):
        t = [row("latch_test_results", mode="common", prices=n, method=k) for n in (1, 3, 65, 257)]
        table.append([label, *[f"{1000 * float(x['elapsed']):,.2f}" for x in t]])
    y = b.table(y, [U - 319, 67, 72, 81, 99], table, height=23, emph=(3, 4), pt=9.15)
    y = b.note(
        y + 15,
        "Milliseconds for the whole schedule, including preparing and writing the result. The last two methods can discard events below a fixed minimum price. Only 341,345 of 30,840,000 decisions needed more than two checks.",
    )
    y = b.callout(
        y + 8,
        "What did the comparison isolate?",
        "A stored field improved on rerunning the whole calculation by a factor of 31. Its five timing runs overlapped with those of the best direct alternative. The twofold gain against a matched competitor remains open.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "evidence/DIAGONAL.md   /   evidence/LATCH.md   /   diagonal_valid_services.csv   /   latch_test_results.csv"
    )
