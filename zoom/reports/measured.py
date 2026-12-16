"""What still costs time when the solution is already known."""

from math import log, log10

from .layout import BOLD, INK, LINE, MONO, RUST, SKY, SLATE, TEAL, L, R, U, row, rows

TOPIC = "T   /   Time and resolution      "


def omissions(b):
    y = b.section(
        "omission_clock",
        TOPIC + "01",
        "What did half the calls actually save?",
        "Remove a sentence from an article and return every surviving claim. The field chose 1,973 of 3,947 requests to recompute. Including the first read, it took 306 seconds. Recomputing every response took 521 seconds.",
    )
    y = b.heading(y, "Five readers on the same 500 articles")
    table = [["Action before selecting calls", "Prepare", "Deliver", "Total", "Recall", "F1"]]
    for key, name in (
        ("full", "Always reread"),
        ("plain", "Document features"),
        ("focus", "Add pair attention"),
        ("field", "Use all layer changes"),
        ("depth0", "Replay selected classifier rows"),
    ):
        t = row("occlusion_test_live", method=key)
        a = row("occlusion_test_quality", method=key)
        prep = float(t["source"]) + float(t["prepare"])
        deliver = float(t["plan"]) + float(t["deliver"])
        table.append(
            [
                name,
                f"{prep:.2f}",
                f"{deliver:.2f}",
                f"{float(t['cold']):.2f}",
                f"{100 * float(a['recall']):.2f}%",
                f"{100 * float(a['f1']):.2f}",
            ]
        )
    y = b.table(y, [U - 321, 66, 66, 64, 69, 56], table, emph=(4,), height=24, pt=9.4)
    y = b.note(
        y + 16,
        "Time in seconds. Prepare includes the source read. Deliver includes the purchasing decision. Total also includes loading. Both grades measure changes in the original article reader’s claims.",
    )
    y = b.heading(y + 10, "Why the speed ratio fell to 1.70×")
    y = b.par(
        y,
        "With the articles prepared, the ratio for choosing and delivering answers was 1.97×. Preparing the field required an additional 10.60 seconds relative to the ordinary full reader. All methods needed an initial pass over the articles.",
    )
    y = b.two(
        y + 13,
        (
            "Storage during a batch",
            "The counted arrays took 189 MB with the field, 78 MB for document features and 1.34 MB for the exhaustive comparison. The trained network and temporary activations are extra.",
        ),
        (
            "Decisions near a threshold",
            "The selective classifier replay differed from the earlier all-row calculation on three cutoff decisions and exchanged one purchase. Its actual F1 was 91.54. The earlier estimate was 91.56.",
        ),
    )
    y = b.callout(
        y + 15,
        "The remaining quality gap",
        "The field found 6,470 of 7,547 changes. It missed 1,077 and proposed 229 false changes. Its full response was correct on 3,073 requests, 39 more than the simpler document predictor. The target was 95% recall as well as 95% precision.",
        warm=True,
    )
    b.stop(y)
    b.foot("evidence/OCCLUSION.md   /   occlusion_test_live.csv   /   occlusion_test_quality.csv")


def attention_clock(b):
    y = b.section(
        "projection_clock",
        TOPIC + "02",
        "When does fitting the book pay off?",
        "The compact attention calculation can answer 10,000 token queries in about 32 milliseconds. The first 10,000 still cost more than evaluating the original book vectors once we include the fitting search.",
    )
    y = b.heading(y, "Time for 10,000 distinct inputs per novel")
    table = [["Operation", "Alice", "Oz", "Alice error", "Oz error", "Fit both"]]
    for rule, name in (
        ("full", "Original keys and values"),
        ("direct128", "Direct, 128"),
        ("field128", "Derivative fit, 128"),
        ("field128_steps32", "Same fit, 32 steps"),
        ("field512", "Derivative fit, 512"),
    ):
        a = [row("tangent_clock", book=k, rule=rule) for k in ("alice", "oz")]
        table.append(
            [
                name,
                *[f"{1000 * float(x['seconds']):,.1f}" for x in a],
                *[f"{100 * float(x['relative']):.2f}%" for x in a],
                f"{sum(float(x['construction']) for x in a):.2f} s",
            ]
        )
    y = b.table(y, [U - 358, 70, 69, 76, 71, 72], table, emph=(3,), height=23, pt=9.1)
    y = b.note(
        y + 16,
        "Ready times in milliseconds for Alice and Oz. The last column charges all candidates at that capacity in seconds. Errors compare the outputs of the 12 heads on vectors taken from the novels themselves.",
    )
    y = b.heading(y + 12, "With the search already paid for")
    y = b.par(
        y,
        "Compact attention ran 197× as fast as the original calculation for Alice and 272× for Oz. Fitting without derivatives was about as fast. Both use the same direct calculation after fitting. Integrating numerically with 32 steps took about 43% longer.",
    )
    y = b.heading(y + 14, "Estimated break-even in token positions")
    table = [["Entries per head", "Alice", "Oz", "Coefficient bytes per book"]]
    for n in (128, 512):
        data = [row("tangent_clock", book=k, rule=f"field{n}") for k in ("alice", "oz")]
        table.append(
            [str(n), *[f"{int(t['crossover']):,}" for t in data], f"{int(data[0]['bytes']):,}"]
        )
    y = b.table(y, [133, 85, 87, U - 305], table, height=22, emph=(1,))
    y = b.note(
        y + 15,
        "Extrapolation uses observed setup and per-row costs at batch size 256. Fitting was measured under other load. A single chosen fit could cost less than the entire search.",
    )
    y = b.callout(
        y + 7,
        "The unit is a single attention query",
        "The timer starts with the book’s projections and token vectors. A new question needs encoding and may contain many tokens. The compact field still found a marked passage in its first three on just three of 72 earlier questions.",
        warm=True,
    )
    b.stop(y)
    b.foot("evidence/TANGENTS.md   /   tangent_clock.csv   /   tangent_blocks.csv")


def retrieved(b):
    y = b.section(
        "raw_query",
        TOPIC + "03",
        "From a typed question to eight sources",
        "Once we include what happens before passage selection, a 2.22× speed advantage falls to 1.13×. In this experiment we can separate all three costs because the readers returned identical scores and addresses.",
    )
    y = b.heading(y, "Where 32.16 seconds went")
    z = rows("stream_long_totals")
    timings = {(t["input"], t["method"]): t for t in z if t["book"] == "all"}
    labels = (
        ("encode", "Question", SKY),
        ("form", "Word comparisons", TEAL),
        ("search", "Search", RUST),
    )
    a = L + 96
    for i, (_, label, color) in enumerate(labels):
        x = a + [0, 101, 255][i]
        b.box(x, y - 8, 8, 8, color)
        b.label(x + 13, y, label, 8.7, BOLD, color)
    for i, (k, name) in enumerate(
        (("block08", "Scan all"), ("post4", "Four types"), ("mean_take8", "Mean first"))
    ):
        yy = y + 23 + 29 * i
        r = timings["context", k]
        x = a
        b.label(L, yy + 5, name, 9.2, BOLD, INK)
        for key, _, color in labels:
            w = float(r[key]) * (R - a - 52) / 32.2
            b.box(x, yy - 7, w, 17, color)
            x += w
        b.label(R, yy + 5, f"{float(r['seconds']):.2f}", 9.2, MONO, INK, "right")
    y = b.note(
        y + 110,
        "Two passes in opposite order on 1,547 raw questions across 16 editions of 15 works. Every request starts from text. Book arrays and models are ready. Timing ends when eight addresses and scores have been computed.",
    )
    y = b.heading(y + 10, "The tightest bound cost more to compute")
    table = [["Selection rule", "Opened", "Selection", "Total", "Median", "95th pct."]]
    for k, name in (
        ("block08", "Scan eight terms at a time"),
        ("post4", "Four strongest terms"),
        ("mean_take8", "Mean and first eight"),
    ):
        r = timings["context", k]
        table.append(
            [
                name,
                f"{100 * float(r['fraction']):.2f}%",
                f"{float(r['search']):.2f} s",
                f"{float(r['seconds']):.2f} s",
                f"{1000 * float(r['median']):.2f} ms",
                f"{1000 * float(r['p95']):.2f} ms",
            ]
        )
    y = b.table(y, [U - 332, 63, 69, 61, 68, 71], table, emph=(3,), height=22, pt=9.2)
    y = b.par(
        y + 21,
        "The winning rule spent 13.22 seconds on the questions, 12.32 on word comparisons and 2.98 on selection. Even free selection would buy at most another 1.12×. Grouping the two editions of one story gave an adjusted interval from 1.09× to 1.18× for total speed versus scanning.",
    )
    y = b.callout(
        y + 9,
        "Changing the scoring function",
        "At eight passages the contextual reader completed 452 questions. Substituting a word table took 16.20 seconds and completed 445. BM25 took 0.72 seconds and completed 365. A trained ranker reached 547 in a separate comparison without a matching clock.",
    )
    y = b.note(
        y + 14,
        "The same 16 editions needed 16.92 MB of saved book files and a shared 24.62 MB table. Expanded arrays would total 668 MB if all were resident. The service loaded one edition at a time.",
    )
    b.stop(y)
    b.foot("evidence/WATER.md   /   stream_long_totals.csv   /   stream_long_sensitivity.csv")


def prices(b):
    y = b.section(
        "depth_prices",
        TOPIC + "04",
        "What is another observation worth?",
        "Take 512 candidates. The reader already knows the result of eight reviews. It wants to select the next group. A single initial derivative missed five purchases that a five-sample calculation recovered.",
    )
    y = b.heading(y, "One price for each candidate")
    y = b.par(
        y,
        "Imagine inspecting the remaining candidates in a random order. For each one, ask how much it improves the expected reward when you reach it. In this experiment we score the best surviving option, with each candidate’s survival tied to its reading cost.",
    )
    y = b.two(
        y + 12,
        (
            "Evaluate at several depths",
            "At depth t, each rival is inspected with probability t. Integrate the candidate’s marginal improvement over t from zero to one. The resulting prices add to the gain from inspecting everyone.",
        ),
        (
            "Differentiate one integral",
            "A second calculation builds a polynomial for the expected maximum, sharing work between adjacent score ranges. Integrate first and trace the sensitivities backward to recover all prices together.",
        ),
    )
    y = b.heading(y + 15, "One question from each of 20 book editions")
    table = [["Calculation", "Total ms", "Bought", "Matched", "Same decisions"]]
    all_rows = rows("strips_books")
    for rule, name in (
        ("initial", "Initial derivative"),
        ("fast_five", "Five points with cutoff"),
        ("fast_sinc", "149 in log odds with cutoff"),
        ("full", "256 Gaussian points"),
        ("circuit", "Polynomial and reverse pass"),
    ):
        data = [r for r in all_rows if r["method"] == rule]
        if len(data) != 20:
            raise ValueError("Check book prices")
        table.append(
            [
                name,
                f"{1000 * sum(float(x['seconds']) for x in data):.2f}",
                *[str(sum(int(x[k]) for x in data)) for k in ("bought", "shared")],
                f"{sum(int(x['same']) for x in data)} / 20",
            ]
        )
    y = b.table(y, [U - 317, 68, 70, 72, 107], table, height=22, emph=(2,), pt=9.4)
    y = b.note(
        y + 16,
        "The reference uses 256 Gaussian points. Times sum per-request medians over three repeats. Every integral method differed from the reference by less than 0.00000000000008 per candidate.",
    )
    y = b.callout(
        y + 8,
        "Resolving the field versus resolving a question",
        "The clock measures the price calculation given a model’s forecasts. It excludes forecasting and evaluating the passages. On these 20 questions there was no decision gain from using more than five points.",
    )
    b.stop(y)
    b.foot("evidence/STRIPS.md   /   THEORY.md   /   Sections 452 to 457   /   strips_books.csv")


def edge_mass(b):
    y = b.section(
        "million_edge",
        TOPIC + "05",
        "A gain almost every sample missed",
        "Give each of a million candidates an initial score of one. A review reveals zero or two with equal probability. Each candidate survives half the time. The expected maximum rises from nearly one to nearly two.",
    )
    y = b.heading(y, "Where does the gain occur?")
    y = b.par(
        y,
        "The first few reviews almost exhaust it. Even the earliest of 160 standard Gaussian samples arrives too late. In the example below each tick increases the chance of reviewing any one candidate tenfold.",
    )
    n = 1048576
    a, z = L + 41, R - 23
    top = y + 13

    def pos(t):
        return a + (log10(t) + 8) * (z - a) / 5

    def scale(u):
        return top + 110 * (1 - u)

    for u in (0, 0.5, 1.0):
        yy = scale(u)
        b.label(L, yy + 3, f"{100 * u:.0f}%", 8.6, MONO, SLATE)
        b.line(a, yy, z, yy, LINE)
    for e in range(-8, -2):
        xx = pos(10.0**e)
        b.label(xx, scale(0) + 14, "1e" + str(e), 8.6, MONO, SLATE, "center")
    curve = []
    for i in range(251):
        t = 10 ** (-8 + i / 50)
        gain = 1 - (1 - t / 4) ** n - (0.5 + t / 4) ** n
        curve.append((pos(t), scale(gain)))
    b.polyline(curve, TEAL)
    xx = pos(float(row("strips_resolution", n=n, method="gauss", nodes=160)["first"]))
    b.line(xx, top - 5, xx, scale(0), RUST)
    b.dot(xx, top, 3.8, RUST)
    b.label(xx + 9, top + 23, "First of 160", 8.6, BOLD, RUST)
    b.label(xx + 9, top + 35, "samples", 8.6, BOLD, RUST)
    b.label(pos(3e-8), top + 22, "Cumulative gain", 9.6, BOLD, TEAL)
    b.label(pos(3e-8), top + 36, "1,048,576 candidates", 8.8, MONO, SLATE)
    xx = pos(4 * log(2) / n)
    b.dot(xx, scale(0.5), 3.5, TEAL)
    b.label(xx + 8, scale(0.5) + 15, "Half by 2.65e-6", 8.7, BOLD, TEAL)
    y = b.note(
        scale(0) + 35,
        "Chance of review per candidate, on a logarithmic scale. The curve is the analytic expectation. The 160-point estimate was 0.0000154. Moving 149 samples onto a grid in log odds gave 0.99999954.",
    )
    y = b.heading(y + 9, "Seconds for all 1,048,576 prices")
    table = [
        ["Synthetic scores", "Five points", "149 points", "Polynomial", "Error in total at 149"]
    ]
    for problem, label in (
        ("random", "Random"),
        ("close", "Nearly tied"),
        ("symmetric", "Symmetric"),
    ):
        data = [
            row("strips_scale", problem=problem, n=n, method=k)
            for k in ("fast_five", "fast_sinc", "circuit")
        ]
        table.append(
            [
                label,
                *[f"{float(t['seconds']):.3f}" for t in data],
                f"{float(data[1]['total_error']):.2e}",
            ]
        )
    y = b.table(y, [U - 372, 78, 87, 83, 124], table, height=22, emph=(3,))
    y = b.note(
        y + 17,
        "Single runs, one CPU thread. Both sampling rules cut off the lower scores once a rival is sufficiently likely to win. The independent totals come from the endpoints. These cases measure numerical accuracy on generated scores.",
    )
    y = b.callout(
        y + 8,
        "What made the new calculation fast?",
        "On random scores, the cutoff reduced the number of events to sort from 3,145,728 to 7,820. Without this shortcut the 149-point calculation took 7.33 seconds. Near ties left over a million events to sort.",
    )
    b.stop(y)
    b.foot("evidence/STRIPS.md   /   THEORY.md   /   Section 458   /   strips_resolution.csv")
