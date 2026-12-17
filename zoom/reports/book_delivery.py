"""Follow the live reading plan from a service comparison to the cost floor."""

from .layout import BOLD, GRAY, INK, MID, RUST, TEAL, WHITE, L, R, U, row

TOPIC = "BE   /   The cost of the new plan     "
MAIN = "twice_sort_8"


def result(key):
    return row("cedar_live_summary", method=key)


def duration(key):
    return row("cedar_live_components", method=key)


def readers(b):
    y = b.section(
        "service_twice",
        TOPIC + "01",
        "What did two decisions buy?",
        "On prepared books, the planner decides whether to inspect the first passage. After seeing that reply it can choose more passages to read together. All 30 services used the same fitted models for ranking and reading.",
        2,
    )
    y = b.heading(y, "1,800 questions on 60 complete books")
    table = [["Reading strategy", "Reads", "Batches", "Matches", "Seconds"]]
    for title, key in (
        ("Two fixed", "fixed2"),
        ("Three fixed", "fixed3"),
        ("Four fixed", "fixed4"),
        ("Nine fixed", "fixed9"),
        ("Earlier, after each", "next_1_8_6"),
        ("Earlier, twice", "second_1_8_5"),
        ("Plan one batch", "batch_sort_8"),
        ("Replan after each", "step_sort_8"),
        ("Plan twice", MAIN),
        ("Learn next change", "heat_next"),
        ("Learn future choices", "heat_option"),
    ):
        v = result(key)
        table.append(
            [
                title,
                *[f"{int(v[a]):,}" for a in ("pairs", "batches", "hits")],
                f"{float(v['seconds']):.2f}",
            ]
        )
    y = b.table(y, [U - 298, 72, 76, 80, 70], table, emph=(2, 9), height=20)
    y = b.note(
        y + 13,
        "Each request returned three nested excerpts at 48, 112 and 224 words. A match requires the entire supporting phrase in one excerpt, giving 5,400 chances per policy. The initial criterion required 2,682.",
    )
    y = b.two(
        y + 19,
        (
            "Compared with three reads",
            "The plan took 3.75 seconds less. It repaired 64 misses and lost 47 matches. The difference was +0.31 percentage points, with an interval of -0.17 to +0.81.",
        ),
        (
            "Compared with deciding twice before",
            "The plan took 2.39 seconds less and needed 713 fewer joint reads. It regained 24 matches and lost 36. The change was -0.22 points [-0.67, +0.19].",
        ),
    )
    y = b.callout(
        y + 15,
        "What the clock covers",
        "Every method starts with raw questions, runs the networks, resolves the locations and returns the words. Common model setup, opening the indices in 8.20 seconds and checking the receipts are separate.",
    )
    b.stop(y)
    b.foot(
        "cedar_live_summary.csv   /   cedar_live_comparisons.csv   /   Earlier book preparation excluded"
    )


def price(b):
    y = b.section(
        "service_price",
        TOPIC + "02",
        "Who should get the next read?",
        "Suppose the reader could mix fixed budgets. It can choose two reads for one question and three for the next, without knowing which question would benefit more.",
        2,
    )
    y = b.heading(y, "Complete quotations at the same expected time")
    x = L + 64
    w = U - 88
    bottom = y + 172

    def a(t):
        return x + w * (t - 14) / 8

    def h(v):
        return bottom - 1.6 * (v - 2620)

    for value in (2640, 2680, 2720):
        b.line(x, h(value), x + w, h(value), GRAY, 0.85)
        b.label(x - 12, h(value) + 3, f"{value:,}", 9.2, color=MID, align="right")
    for value in (14, 16, 18, 20, 22):
        b.label(a(value), bottom + 16, f"{value} s", 9, color=MID, align="center")
    b.line(x, bottom, x + w, bottom, MID)
    xy = []
    for k in ("fixed2", "fixed3", MAIN):
        v = result(k)
        xy.append((a(float(v["seconds"])), h(int(v["hits"]))))
    (left, p), (r, q), (j, w0) = xy
    mix = row("cedar_live_mixtures", method=MAIN)
    low = h(float(mix["expected"]))
    b.line(left, p, r, q, MID, 1.8)
    b.line(j, w0, j, low, RUST, 1.6)
    for xx, yy in ((left, p), (r, q), (j, low), (j, w0)):
        b.box(xx - 3.5, yy - 3.5, 7, 7, TEAL if yy == w0 else RUST if yy == low else INK)
    b.label(left + 7, p + 17, "Two reads", 9.25, BOLD, INK)
    b.label(r + 5, q - 12, "Three reads", 9.25, BOLD, INK, "right")
    b.label(j + 9, w0 + 3, "2,701 with the plan", 9.55, BOLD, TEAL)
    b.label(j + 9, low + 16, "2,652 expected", 9.45, BOLD, RUST)
    b.label(j - 8, (w0 + low) / 2 + 4, "+49", 10.5, BOLD, RUST, "right")
    y = b.note(
        bottom + 40,
        "The line joins two measured costs. The mixture with the same expected time as the planner gives three reads to 31.93% of questions. The ratio uses this population and its observed costs.",
    )
    y = b.heading(y + 16, "Three different questions about the same plan")
    table = [["Comparison", "Fixed strategy", "Planner"]]
    table.extend(
        [
            ["Matches in 16.54 seconds", "2,652.01 expected", "2,701"],
            ["Seconds for 2,701 matches", "24.80 expected", "16.54"],
            ["Seconds to meet the 2,682 floor", "20.05 expected", "16.54"],
        ]
    )
    y = b.table(y, [U - 233, 139, 94], table, height=21, emph=(1,))
    y = b.callout(
        y + 15,
        "An advantage at a fixed price",
        "At the same expected time, the planner gained 0.91 points [0.32, 1.42]. To reach the minimum acceptable score the best fixed mixture cost only 1.21 times as much. Matching the planner’s actual score cost 1.50 times as much.",
    )
    b.stop(y)
    b.foot(
        "cedar_live_mixtures.csv   /   cedar_live_limits.csv   /   10,000 paired whole-book resamples"
    )


def threshold(b):
    y = b.section(
        "service_floor",
        TOPIC + "03",
        "What if the three reads fall short?",
        "The third fixed read put the control just two matches above the original threshold. With different books the first acceptable reading count could move in either direction.",
        3,
    )
    y = b.heading(y, "Cheapest qualifying fixed budget in 10,000 samples")
    table = [["Fixed reads", "Original floor", "Stricter floor"]]
    for i in ("1", "2", "3", "4", "5", "6", "7", "8", "9", "empty"):
        values = [
            row("cedar_live_winners", condition=c, method=i if i == "empty" else "fixed" + i)
            for c in ("primary", "strict")
        ]
        table.append(
            [i if i != "empty" else "None qualified", *[f"{int(v['times']):,}" for v in values]]
        )
    y = b.table(y, [U - 270, 134, 136], table, emph=(3, 4), height=18.5)
    y = b.note(
        y + 11,
        "Each sample draws 60 books with replacement. Recompute the allowable loss of 54 from either earlier exhaustive reference. The strict comparison also requires being within 54 of the best observed fixed quality.",
    )
    y = b.two(
        y + 14,
        (
            "Original floor of 2,682",
            "Three fixed reads took 1.23 times as long as the plan. Letting the control change with the sample gives a range of 0.88 to 2.52 among the 9,912 defined comparisons.",
        ),
        (
            "Stricter floor of 2,695",
            "Four fixed reads took 1.56 times as long. The range goes from 1.20 to 2.52 after reselecting the budget. The planner passed only 5,273 of the 10,000 samples.",
        ),
    )
    y = b.callout(
        y + 16,
        "How much uncertainty remains?",
        "The plan met the original target 7,115 times. Its lower accuracy limit was 1.93 points below the reference. A twofold improvement at comparable quality would require a time ratio above two and a loss within one point at the lower limits.",
        warm=True,
    )
    b.stop(y)
    b.foot("cedar_live_winners.csv   /   cedar_live_fastest.csv   /   cedar_live_limits.csv")


def resolution(b):
    y = b.section(
        "service_bins",
        TOPIC + "04",
        "Does more precision improve delivery?",
        "Hold the scoring model and reading price fixed. Vary only the resolution of the forecast and how we compute a decision. Every method runs its own reader.",
        1,
    )
    y = b.heading(y, "Cost of computing the plan and acting on it")
    table = [["Bins", "Solver", "Reads", "Decide, ms", "Total, s", "Hits"]]
    for k, methods in (
        (8, "sort merge enclose"),
        (128, "sort merge enclose"),
        (4096, "merge enclose"),
        (0, "enclose"),
    ):
        for method in methods.split():
            key = f"twice_{method}_{k}"
            v = result(key)
            table.append(
                [
                    f"{k:,}" if k else "Continuous",
                    {"sort": "Sort", "merge": "Merge", "enclose": "Bounds"}[method],
                    f"{int(v['pairs']):,}",
                    f"{float(duration(key)['decide']) * 1000:,.1f}",
                    f"{float(v['seconds']):.2f}",
                    f"{int(v['hits']):,}",
                ]
            )
    y = b.table(y, [U - 368, 72, 69, 94, 71, 62], table, emph=(1, 6, 8), height=21, left=(0, 1))
    y = b.note(
        y + 11,
        "The time in the decision column includes scheduling work. At each resolution, switching solvers changed none of the observations, chosen locations or outcomes. One decision used exact fallback at 4,096 bins.",
    )
    y = b.heading(y + 15, "The first increase bought eighteen more observations")
    y = b.par(
        y,
        "At 128 bins the reader moved seven excerpts, preserving every earlier success and gaining two complete phrases. The 4,096-bin planner and the continuous version bought exactly the same observations and returned the same words as at 128.",
    )
    y = b.callout(
        y + 14,
        "A 58-fold reduction in the time spent deciding",
        "At 4,096 bins the whole service became 1.11 times as fast. The eight-bin version already ran in about 16.5 seconds. The extra precision bought little once we counted every stage of delivery.",
    )
    b.stop(y)
    b.foot("cedar_live_components.csv   /   cedar_live_matched.csv   /   cedar_live_summary.csv")


def remaining(b):
    y = b.section(
        "service_left",
        TOPIC + "05",
        "Can a faster solver halve the time?",
        "Three fixed reads took 20.29 seconds. A twofold gain requires a whole delivery in 10.14 seconds. The adaptive reader ran for 16.54.",
        1,
    )
    y = b.heading(y, "Seconds per 1,800 questions on prepared books")
    start = L + 114
    unit = (U - 157) / 20.3
    target = start + unit * float(duration("fixed3")["seconds"]) / 2
    for i, (name, key) in enumerate(
        (("Three fixed", "fixed3"), ("Earlier, twice", "second_1_8_5"), ("New plan", MAIN))
    ):
        v = duration(key)
        a, c = [float(v[x]) for x in ("neural", "host")]
        z = y + 49 * i + 26
        b.label(L, z + 4, name, 10, BOLD, INK)
        b.box(start, z - 13, a * unit, 26, TEAL)
        b.box(start + a * unit, z - 13, c * unit, 26, RUST)
        for tag, x in ((a, start + unit * a / 2), (c, start + unit * (a + c / 2))):
            b.label(x, z + 3.5, f"{tag:.2f}", 9.5, BOLD, WHITE, "center")
        b.label(R, z + 3.5, f"{a + c:.2f}", 9.5, BOLD, INK, "right")
    b.line(target, y, target, y + 146, INK, 1)
    b.label(target, y - 6, "2× target", 9.1, BOLD, INK, "center")
    y = b.note(
        y + 163,
        "Green includes question encoding and calls to the joint model. Orange covers the other work, such as ranking, resolving and returning the text. The vertical line marks the twofold goal against three reads.",
    )
    y = b.heading(y + 17, "How much more time must be saved?")
    y = b.par(
        y,
        "All decisions together took 29 milliseconds in the chosen configuration. Eliminating that cost would leave over six seconds to save. Just executing the layers of the joint model took 11.91 seconds.",
    )
    y = b.two(
        y + 20,
        (
            "If the networks stay unchanged",
            "The whole service cannot get below 13.80 seconds even after removing every other operation. Cheaper decisions by themselves cannot reach the target.",
        ),
        (
            "If the other costs stay unchanged",
            "Neural calls must fall from 13.80 seconds to at most 7.40. A smaller reader still needs to preserve the evidence in all three views.",
        ),
    )
    y = b.callout(
        y + 15,
        "A separate expense for a new book",
        "Adding 8.20 seconds to open the existing book indices once reduces the measured advantage over three reads from 1.23× to 1.15×. Creating those indices in the first place is another expense.",
        warm=True,
    )
    b.stop(y)
    b.foot("cedar_live_components.csv   /   cedar_live_books.csv   /   cedar_live_limits.csv")
