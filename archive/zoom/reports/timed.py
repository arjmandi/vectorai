"""Repeat a question, reuse a sentence or change a price."""

from .layout import BOLD, INK, LINE, MONO, RUST, SKY, SLATE, TEAL, L, R, U, row

TOPIC = "S   /   What can we reuse?      "


def density(b):
    y = b.section(
        "density_clock",
        TOPIC + "01",
        "Three questions about one sentence",
        "Take a source and ask for three different facts. A reader trained for 25 named properties can prepare all of them at the first visit. On 9,812 sources, the third round of requests is where the saving exceeded twofold.",
        1,
    )
    y = b.heading(
        y,
        "Seconds from a fresh start",
        "Every system returned the same words and positions on all 245,300 distinct calls.",
    )
    labels = [
        ("native", "Ask again", RUST),
        ("compact", "Compact", TEAL),
        ("strings", "Stored text", SKY),
    ]
    table = [["Calls", "Recompute", "Raw scores", "Compact", "Stored replies", "Gain"]]
    for k in (1, 2, 3, 8, 25):
        a = {
            m: row("density_test_report", method=m, control="direct", round=k)
            for m in ("native", "scores", "compact", "strings")
        }
        table.append(
            [
                f"{int(a['compact']['served']):,}",
                *[f"{float(z['s']):.3f}" for z in a.values()],
                f"{float(a['compact']['ratio']):.2f}×",
            ]
        )
    y = b.table(y + 2, [74, 91, 87, 81, 103, U - 436], table, emph=(3,), height=22.5)
    y = b.note(
        y + 17,
        "Gain divides the cost of recomputing by the cost of compact addresses. All times include loading, processing and returning the replies. Three orders, two CPU threads, batches of up to 512.",
    )
    y = b.heading(y + 12, "When is it worth keeping the whole answer?")
    # Show the part of the curve where two different ranking changes happen.
    a, z = L + 32, R - 117

    def abscissa(k):
        return a + (k - 1) / 7 * (z - a)

    def ordinate(x):
        return y + 94 - (x - 1.45) / 0.5 * 94

    for v in (1.5, 1.7, 1.9):
        yy = ordinate(v)
        b.label(L, yy + 3, f"{v:.1f}", 8.6, MONO, SLATE)
        b.line(a, yy, z, yy, LINE)
    p0 = ordinate(
        float(row("density_test_report", method="native", control="direct", round=1)["s"])
    )
    b.dot(a, p0, 3.2, RUST)
    for i, (name, label, color) in enumerate(labels[1:]):
        p = [
            (
                abscissa(k),
                ordinate(
                    float(row("density_test_report", method=name, control="direct", round=k)["s"])
                ),
            )
            for k in range(1, 9)
        ]
        b.polyline(p, color)
        for x, yy in p:
            b.dot(x, yy, 2.45, color)
        ordinate_label = y + 36 + i * 35
        b.line(z + 4, p[-1][1], z + 21, ordinate_label - 3, color)
        b.label(z + 26, ordinate_label, label, 9.4, BOLD, color)
    for k in range(1, 9):
        b.label(abscissa(k), y + 107, str(k), 9, MONO, INK, "center")
    y = b.note(
        y + 126,
        "Cumulative seconds in the first eight rounds. The orange dot is recomputation at round one. Its second round took 2.858 seconds and would fall outside this chart.",
    )
    y = b.callout(
        y + 8,
        "Fastest at high demand",
        "At 25 requests per source, saved text beat compact addresses by 0.248 seconds. The compact payload used 222 kB in binary, against 3.14 MB as JSON for full replies. Only the original 10,000 calls have independent answer labels.",
    )
    b.stop(y)
    b.foot("evidence/DENSITY.md   /   density_test_report.csv   /   density_test_memory.csv")


def half(b):
    y = b.section(
        "half_clock",
        TOPIC + "02",
        "What do six layers cost in accuracy?",
        "For a new kind of relationship, the reader must find the right value or withhold the answer. We trained four six-layer alternatives. Two were also taught to reproduce the predictions of a larger reader.",
        1,
    )
    y = b.heading(y, "Across all ten tests")
    tab = [["Six-layer reader", "Answer F1", "Correct positives", "False positives"]]
    for key, label in (
        ("plain_many", "Sets of quotations"),
        ("plain_ends", "One quotation"),
        ("taught_many", "Taught sets"),
        ("taught_ends", "Taught single"),
    ):
        d = row("half_grade", group="all", method=key)
        tab.append(
            [
                label,
                f"{100 * float(d['f1']):.2f}",
                f"{int(d['correct']):,}",
                f"{int(d['failures']):,}",
            ]
        )
    y = b.table(y, [U - 306, 82, 117, 107], tab, height=22.5, emph=(3,))
    y = b.par(
        y + 21,
        "For sets, teaching gained 2,919 correct positives but returned 1,468 more false positives. It raised F1 by 2.88 points, with an adjusted interval of 1.48 to 4.43. The teacher still scored 66.06. The same 120 relationships enter the test twice each.",
    )
    y = b.heading(y + 15, "A separate clock for 10,000 different requests")
    table = [["Reader", "Seconds", "Answer F1", "Correct or refused", "Changed"]]
    for key, label in (
        ("many", "Full sets"),
        ("ends", "Full single"),
        ("cap_flow_reserve_500", "Adaptive half"),
        ("taught_many", "Taught sets"),
        ("taught_ends", "Taught single"),
    ):
        r = row("half_test_times", arm=key)
        c = row("half_test_details", run=0, arm=key)
        table.append(
            [
                label,
                f"{float(r['total_s']):.2f}",
                f"{100 * float(r['f1']):.2f}",
                f"{float(r['em']):.2%}",
                f"{int(c['changed_full']):,}",
            ]
        )
    y = b.table(y, [U - 346, 75, 79, 119, 73], table, height=22.5, emph=(3,))
    y = b.note(
        y + 17,
        "Changed counts replies differing from full sets, including their coordinates. Correct or refused gives credit for a correct positive or a correct refusal. Times include loading and serving. We ran twice in opposite orders.",
    )
    y = b.callout(
        y + 9,
        "Did we halve the cost at the same quality?",
        "The full single reader was the fastest to stay within one point on both measures. At almost half its time, the taught set reader lost 9.17 F1 points against full sets on this subset. Adaptive reading recovered 4.32 of them for 2.37 seconds more.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "evidence/HALF.md   /   half_grade.csv   /   half_test_times.csv   /   half_test_details.csv"
    )


def fee(b):
    y = b.section(
        "fee_clock",
        TOPIC + "03",
        "A faster path for simple answers",
        "We already have a model score for opening or closing a quotation at every wordpiece. How long would it take to retrieve all the optimal quotations if we changed the cost of an extra quotation 257 times?",
        1,
    )
    y = b.heading(y, "Milliseconds for the whole collection")
    table = [["Computation", "1 price", "9", "33", "257", "MB"]]
    for method, label in (
        ("direct", "Fresh solve"),
        ("first", "Skip empty answers"),
        ("second", "Also skip single quotes"),
        ("scan", "Full threshold scan"),
        ("tree", "Threshold tree"),
        ("reduced", "Restart on survivors"),
        ("short", "Compile survivors"),
    ):
        data = [row("rates_test_profile", method=method, points=p) for p in (1, 9, 33, 257)]
        table.append(
            [
                label,
                *[f"{1000 * float(t['elapsed']):,.2f}" for t in data],
                f"{float(data[-1]['bytes_kept']) / 1e6:.2f}",
            ]
        )
    y = b.table(y, [U - 332, 62, 62, 65, 84, 59], table, emph=(3,), height=24, pt=9.4)
    y = b.note(
        y + 17,
        "Medians of three runs include construction and return every endpoint in order. MB counts the retained arrays. The last two methods can plan around a known minimum price of -2. The others support any price.",
    )
    y = b.heading(y + 16, "What happened on the difficult requests?")
    y = b.par(
        y,
        "An exact rule for zero or one quotation lets the direct solver skip all but 341,345 of 30,840,000 request and price combinations. It keeps two prices and one pair of coordinates per row in addition to the original scores. Repeating the full calculation on the hard cases was affordable.",
    )
    y = b.two(
        y + 15,
        (
            "Changing the comparator",
            "The tree was 15.63× as fast as solving from scratch. The direct shortcut was 32.69× as fast. Both had to return exactly the same 14,946,588 endpoint addresses.",
        ),
        (
            "Changing the contract",
            "A known price floor tells us which endpoints could ever matter. Compiling just these cut the record to 2.42 MB. The direct shortcut retained 39.67 MB.",
        ),
    )
    y = b.callout(
        y + 7,
        "What these numbers exclude",
        "The tests begin after the model has read the source and question. A different question can still require another model call. All nine calculations agreed on the returned addresses across all three passes.",
    )
    b.stop(y)
    b.foot("evidence/RATES.md   /   rates_test_profile.csv   /   rates_test_verification.csv")


def long_row(b):
    y = b.section(
        "fee_scale",
        TOPIC + "04",
        "A field of 33,554,432 boundaries",
        "Take a single artificial sequence of 16,777,216 positions. Give each a possible opening and closing weight. Can the field answer a new price without visiting every position?",
        1,
    )
    y = b.heading(y, "How the index works")
    y = b.par(
        y,
        "Each endpoint has a critical price. Make the endpoint with the highest price the root of a tree and divide the remaining sequence to its left and right. Apply the same rule to the two pieces. A stack can construct this entire index in one scan.",
    )
    y = b.two(
        y + 15,
        (
            "Skip a whole branch",
            "If the root’s price is too low, every endpoint below it also fails. Otherwise visit its two children and emit the endpoint in source order.",
        ),
        (
            "Count what the reader touched",
            "A single sequence returning E endpoints needs at most 2E + 1 visits. Each active endpoint can introduce at most two new nodes in the search.",
        ),
    )
    y = b.heading(y + 19, "Milliseconds for one new price after setup")
    table = [["Weights", "Compile", "Build tree", "Read", "Direct", "Returned", "Visited"]]
    for shape, label in (
        ("constant", "Constant"),
        ("increasing", "Rising"),
        ("cascade", "Late change"),
        ("irregular", "Irregular"),
    ):
        r = row("rates_test_scale", shape=shape, power=24)
        table.append(
            [
                label,
                *[
                    f"{1000 * float(r[k + '_s']):.{prec}f}"
                    for k, prec in (("field", 1), ("tree", 1), ("read", 3), ("direct", 1))
                ],
                f"{int(r['returned']):,}",
                f"{int(r['visits']):,}",
            ]
        )
    y = b.table(y, [U - 411, 69, 77, 64, 62, 75, 64], table, emph=(4,), height=24, pt=9.35)
    y = b.note(
        y + 17,
        "Each row used a fresh process. Compile and Build tree are separate setup charges. Direct solves one price from the weights. Every set of addresses was checked independently by the direct computation.",
    )
    y = b.par(
        y + 12,
        "The irregular case reaches the bound exactly. After 580 ms of setup the high-price read took 0.648 ms. A direct solve took 97.3 ms. This favors an index only for repeated use. The largest observed process used 1.38 GB at its peak.",
    )
    y = b.callout(
        y + 8,
        "What kind of scale does this represent?",
        "These are numerical coordinates in one dimension. No language model had to read a book containing 16 million words. No number here estimates how much meaning that book would retain.",
        warm=True,
    )
    b.stop(y)
    b.foot("THEORY.md   /   Section 383   /   evidence/RATES.md   /   rates_test_scale.csv")
