"""The return on a second answer or a complete quotation."""

from .layout import BOLD, INK, LINE, MID, MONO, RUST, SANS, SKY, TEAL, L, R, U, row

TOPIC = "AC   /   Buying a second answer      "
CROP = "AD   /   Recovering omitted words      "


def pct(v):
    return f"{100 * float(v):.2f}"


def second(b):
    y = b.section(
        "finish_first",
        TOPIC + "01",
        "Finish the small reader first",
        "At half the arithmetic, a small model that finished reading could ask for help on 594 of 1,959 questions. The score rose from 61.05 with the previous depth rule to 70.23.",
        2,
    )
    y = b.heading(y, "When the first answer is already useful")
    y = b.par(
        y,
        "Four layers of the large network scored 35.41 exact F1. A narrower network with twelve layers cost less and started at 67.35. When it needed help, we ran the larger network from the beginning and used both sets of scores. We charged for every repeated word.",
    )
    y = b.heading(y + 10, "Exact F1 on questions that can require several names")
    items = [["Work", "Second reads", "Best fixed mix", "Adaptive", "With answers"]]
    for budget in (350, 400, 500, 625, 750, 875, 1000):
        d = row("graft_frontier", size=512, budget=budget)
        items.append(
            [
                pct(d["work"]) + "%",
                f"{int(d['paid']):,}",
                pct(d["fixed"]),
                pct(d["actual"]),
                pct(d["exact"]),
            ]
        )
    y = b.table(y, [86, 105, 107, 86, U - 384], items, height=24, pt=9.15, emph=(3,))
    y = b.note(
        y + 14,
        "Work is the share of the large model’s unpadded transformer multiply-adds. The fixed mix can use aggregate validation grades of 23 operating points. The last column also sees each answer key and allows a fractional last purchase.",
    )
    y = b.two(
        y + 16,
        (
            "Benefit at half work",
            "The gain over fixed plans was 1.58 points [0.35, 2.66]. A simpler rule predicting the signed gain scored 70.49.",
        ),
        (
            "Remaining loss",
            "Full depth alone got 71.45. Using both on every question got 72.56. The half-budget reader missed the one-point target.",
        ),
    )
    y = b.callout(
        y + 8,
        "The strongest claim is about routing",
        "A stronger initial reader makes it possible to spend extra work selectively. The added complexity of the particular gain formula has yet to earn its cost.",
    )
    y = b.note(
        y + 17,
        "The interval uses 10,000 paired passage resamples and adjusts for twelve tests. Arithmetic excludes padding, transfer and scheduling. Time must be measured independently.",
    )
    b.stop(y)
    b.foot(
        "GRAFT.md   /   graft_frontier.csv   /   graft_effects.csv   /   Expanded MultiSpanQA public validation."
    )


def another(b):
    y = b.section(
        "buy_replies",
        TOPIC + "02",
        "Should we ask the model again?",
        "We can decide when to generate a second or third answer. With a search, selective buying cut mean generation time to 5.54 seconds. With the evidence supplied, it wasted time.",
        0,
    )
    y = b.heading(y, "First find the evidence in a novel")
    items = [["Generation plan", "Calls", "Seconds", "F1", "Any decline"]]
    for k, label in (
        ("fixed_3_1_single", "256 words only"),
        ("fixed_3_4_single", "1,536 words only"),
        ("fixed_3_3_single", "256 then 512 words"),
        ("fixed_3_7_single", "All three views"),
        ("commit_4", "Commit after the first"),
        ("posted_4", "Single cutoff for the last"),
        ("option_4", "Choose a continuation"),
    ):
        d = row("surplus_scores", panel="found", key=k)
        items.append(
            [
                label,
                f"{float(d['calls']):.2f}",
                f"{float(d['seconds']):.2f}",
                pct(d["f1"]),
                pct(d["falls"]) + "%" if float(d["calls"]) > 1 else "-",
            ]
        )
    y = b.table(y, [U - 277, 54, 71, 58, 94], items, emph=(7,), height=24, pt=9.2)
    y = b.note(
        y + 14,
        "We replayed the actual Qwen calls on 1,366 questions. Only a purchased answer and its features become visible. Time is summed from the original generation logs. Retrieval, routing and service costs are additional.",
    )
    y = b.heading(y + 15, "Which comparison should count?")
    y = b.two(
        y,
        (
            "All three replies",
            "The ratio is 2.61 times. The loss is 0.86 points, with a descriptive 95% interval ranging from 0.14 to 1.67 points.",
        ),
        (
            "Cheapest qualifying fixed mix",
            "The ratio falls to 1.49 times. At equal seconds the adaptive gain is 0.65 points [0.14, 1.37] over the best fixed mix.",
        ),
    )
    y = b.par(
        y + 10,
        "We used the same answer scorer in all seven fixed plans. They could even skip the first call. Using more display scorers brought the estimated speed ratio down to 1.39. Choosing the entire plan after the first call did about as well as deciding in stages.",
    )
    y = b.callout(
        y + 7,
        "Now give the reader the four correct sources",
        "On 464 questions, the staged policy took 4.92 seconds for 29.86 F1. Reading all four immediately took 3.58 seconds for 30.16. The short opener rarely paid for itself.",
        warm=True,
    )
    y = b.note(
        y + 18,
        "Training excluded each test book in turn. The equal-time interval resamples 19 books 20,000 times, refits the fixed mixture per draw and adjusts for ten tests.",
    )
    b.stop(y)
    b.foot(
        "SURPLUS.md   /   surplus_scores.csv   /   surplus_minimum.csv   /   surplus_effects.csv   /   Replayed time."
    )


def threshold(b):
    y = b.section(
        "answer_price",
        TOPIC + "03",
        "What is a second worth?",
        "Suppose you value one extra second at 0.30 F1 points. A further answer that takes eight seconds should improve the expected score by more than 2.4 points to be worth buying.",
        2,
    )
    y = b.heading(y, "As the price rises, fewer searches go further")
    for x, label, align in [
        (L, "Points / s", "left"),
        (L + 77, "512 words", "left"),
        (L + 239, "1,536 words", "left"),
        (R - 57, "Time", "right"),
        (R, "F1", "right"),
    ]:
        b.label(x, y, label, 8.7, BOLD, MID, align)
    for i, k in enumerate([0, 2, 3, 4, 5, 7, 9, 11]):
        d = row("surplus_scores", panel="found", key="option_" + str(k))
        yy = y + 24 + 24 * i
        color = TEAL if k == 4 else INK
        b.label(L, yy, pct(d["price"]), 9.5, BOLD if k == 4 else SANS, color)
        for x, key, tint in [(L + 77, "middle_paid", TEAL), (L + 239, "last_paid", RUST)]:
            v = float(d[key])
            b.line(x, yy - 3, x + 87, yy - 3, LINE, 2.1)
            if v > 0:
                b.box(x, yy - 7, max(1, 87 * v), 7, tint)
            b.label(x + 131, yy, f"{v * 100:.1f}%", 8.8, MONO, tint, "right")
        b.label(R - 57, yy, f"{float(d['seconds']):.2f}", 9.0, MONO, color, "right")
        b.label(R, yy, pct(d["f1"]), 9.0, MONO, color, "right")
    y = b.note(
        y + 215,
        "All searches start with 256 words. Bars show shares of 1,366 questions. A query may buy both views, just one or neither. Time is mean generation seconds and excludes planning.",
    )
    y = b.heading(y + 17, "The cost of a mistaken cutoff")
    y = b.par(
        y,
        "Suppose the expected change in fractional F1 is g and expected duration is c. A price p justifies the final call if g exceeds p times c. The best cutoff is g divided by c. When both the predicted and optimal cutoffs lie within the tested range, the loss integrated across prices is the area of a triangle.",
    )
    y = b.callout(
        y + 7,
        "Area lost = half the expected time times the squared cutoff error",
        "The exact formula also accounts for optimal cutoffs outside the tested interval. Thus an error on an expensive call can deserve a larger weight in training.",
    )
    y = b.par(
        y + 19,
        "We tested this prediction against equal weights and separate forecasts of benefits and duration. Neither comparison gave clear evidence that time weighting improved the decisions.",
    )
    b.stop(y)
    b.foot(
        "SURPLUS-PRICE.md   /   THEORY.md §§561-563   /   surplus_final.csv   /   Prices displayed in points per second."
    )


def edges(b):
    y = b.section(
        "edge_context",
        CROP + "01",
        "Can context cross a cut edge?",
        "A short quotation can omit the words that explain it. We kept the original question and the neighborhood of a likely answer, then passed messages in from both sides.",
        1,
    )
    y = b.heading(y, "Each omitted side sends one vector per distance scale")
    left = L + 143
    right = R - 143
    b.box(L, y, U, 54, LINE)
    b.box(left, y, right - left, 54, TEAL)
    b.label(L + 71, y + 20, "Earlier words", 10.2, BOLD, INK, "center")
    b.label(R - 71, y + 20, "Later words", 10.2, BOLD, INK, "center")
    from .layout import PAPER

    b.label((L + R) / 2, y + 20, "48 visible tokens", 10.2, BOLD, PAPER, "center")
    for side, x, edge in ((1, L + 20, left - 9), (-1, R - 20, right + 9)):
        b.arrow(x, y + 36, edge, y + 36, RUST, 1.3, 5)
        for j in range(10):
            z = edge + side * (17 + 8 * j)
            h = 12 * (0.78**j)
            b.box(z - 1.6, y + 36 - h / 2, 3.2, h, PAPER)
    y = b.par(
        y + 77,
        "Sum the omitted contextual features, discounting them with distance from the edge. For each further word inside, apply the same decay to that sum. The two boundary vectors reproduce every omitted contribution for that exponential kernel. The nonlinear reader still needs to interpret it.",
    )
    y = b.heading(y + 12, "Answer F1 with identical source windows")
    items = [["Reader", "Layers", "One read", "Four", "Eight"]]
    for k, label, depth in [
        ("original", "Original", 12),
        ("plain", "Trained on cuts", 12),
        ("local", "Local features", 12),
        ("average", "Outside averages", 12),
        ("decay", "Transport", 12),
        ("average", "Outside averages", 7),
        ("decay", "Transport", 7),
    ]:
        items.append(
            [label, str(depth)]
            + [
                pct(
                    row(
                        "outside_scores",
                        panel="check",
                        kind=k,
                        width=48,
                        depth=depth,
                        rule="adjusted",
                        count=i,
                    )["f1"]
                )
                for i in [1, 4, 8]
            ]
        )
    y = b.table(y, [U - 306, 61, 91, 77, 77], items, emph=(5,), height=23, pt=9.4)
    y = b.note(
        y + 14,
        "The four new models each trained for three passes over 74,546 pairs. All were tested on the same 3,072 design questions. The two models carrying outside information have equal parameter counts.",
    )
    y = b.callout(
        y + 13,
        "Only one of ten adjusted comparisons excluded zero",
        "At four reads the improvement over the original reader was 1.56 points [0.58, 2.58]. Against simple averages it was 0.15 points [-0.27, 0.56]. Training helped. The specific value of the field remains uncertain.",
    )
    b.stop(y)
    b.foot(
        "OUTSIDE.md   /   outside_scores.csv   /   outside_effects.csv   /   20,000 paired article resamples."
    )


def cuts(b):
    y = b.section(
        "crop_ceiling",
        CROP + "02",
        "An answer that cannot be chosen",
        "With four 48-token reads, even a selector that knew every correct answer could only reach 83.38 F1. The minimum target was 83.94. We have to change what the reader sees.",
        2,
    )
    y = b.heading(y, "Would a wider cut provide a good enough reply?")
    x = L + 98
    width = U - 142

    def pos(f):
        return x + width * (f - 75) / 13

    for v in (75, 78, 81, 84, 87):
        b.label(pos(v), y + 3, str(v), 8.7, MONO, MID, "center")
        b.line(pos(v), y + 9, pos(v), y + 141, LINE, 0.7)
    b.line(pos(83.944), y + 9, pos(83.944), y + 141, RUST, 1.3)
    for i, w in enumerate((32, 48, 64, 96)):
        d = row(
            "outside_scores",
            panel="check",
            kind="decay",
            width=w,
            depth=12,
            rule="adjusted",
            count=4,
        )
        lo = 100 * float(d["f1"])
        hi = 100 * float(d["paid_best"])
        yy = y + 28 + i * 32
        b.label(L, yy + 3, f"{w} tokens", 10, BOLD if w == 48 else SANS, INK)
        b.line(pos(lo), yy, pos(hi), yy, TEAL, 2)
        b.box(pos(lo) - 4, yy - 4, 8, 8, TEAL)
        b.box(pos(hi) - 4, yy - 4, 8, 8, SKY)
        b.label(pos(lo) - 10, yy + 3, f"{lo:.2f}", 8.9, MONO, TEAL, "right")
        b.label(pos(hi) + 10, yy + 3, f"{hi:.2f}", 8.9, MONO, SKY)
    for a, title, color in [
        (0, "Actual F1", TEAL),
        (109, "Best with the answer key", SKY),
        (320, "One-point floor", RUST),
    ]:
        b.box(L + a, y + 161, 7, 7, color)
        b.label(L + a + 13, y + 168, title, 9.2, SANS, color)
    y = b.note(
        y + 193,
        "The line joins the selected answer to the best possible choice among the same four extracts. The floor is one point below the original eight complete reads. These limits apply only to the observed replies.",
    )
    y = b.heading(y + 15, "Which words are missing?")
    y = b.two(
        y,
        (
            "Inside the annotated source",
            "Of 2,978 retrieved sources, 215 hid at least one endpoint at width 48. Widening to 96 cut that number to 83.",
        ),
        (
            "The wrong location",
            "A predictor for missing endpoints called for a return to the left or right. In only 3.75% of these cases was an endpoint actually outside in that source.",
        ),
    )
    y = b.callout(
        y + 10,
        "The average can hide what matters",
        "Recalibrating eight complete reads raised F1 from 84.94 to 85.61. On 60 questions with a poorly ranked source, F1 fell from 62.65 to 56.02. The 48-token reader with all eight short reads got 34.31.",
        warm=True,
    )
    y = b.note(
        y + 16,
        "The hard group contains questions whose annotated source ranks fourth through eighth after applying a cheap locator. The group is small and individual answers can have substantial influence.",
    )
    b.stop(y)
    b.foot(
        "OUTSIDE-PRICE.md   /   outside_grades.csv   /   outside_signals.csv   /   Width excludes the question."
    )


def recheck(b):
    y = b.section(
        "who_to_recheck",
        CROP + "03",
        "Should the first read come last?",
        "After a brief look at the leading passage, we can buy a full read of a rival. Seeing what it says might tell us whether we should pay to return to the opening passage.",
        2,
    )
    y = b.heading(y, "What did it help to know before spending more?")
    items = [["Order and information available", "128 units", "256 units"]]
    for key, label in (
        ("need_paired", "Always include the opener when buying"),
        ("need_free", "Buy any set in a single round"),
        ("need_score", "Same purchases, compare raw scores"),
        ("need_last", "Inspect rivals first, opener last"),
        ("blind_last", "Last, hide the opener when buying"),
        ("path_last", "Last, vary the locator weight"),
    ):
        values = []
        for cap in (128, 256):
            share = 65 if key.endswith("last") else 100
            d = row("recheck_scores", name=f"decay_48_12_{key}_{cap}_3_{share}")
            values.append(pct(d["f1"]))
        items.append([label, *values])
    y = b.table(y, [U - 170, 85, 85], items, emph=(4,), height=25, pt=9.6)
    y = b.note(
        y + 14,
        "Mean answer F1 on 3,072 questions. The first read shows 48 source tokens. A unit is one input position through twelve layers. Caps apply on average per block. The eight-read reference used 1,434 units.",
    )
    y = b.heading(y + 17, "The evidence in a short answer is worth using")
    y = b.par(
        y,
        "At 256 units, showing the opening answer and diagnostics to the purchase model improved F1 by 1.06 points [0.21, 2.04]. The extra decision after seeing a rival made little difference against buying any set together. The change was -0.10 points [-0.57, 0.37].",
    )
    y = b.heading(y + 17, "Where the 156 disagreements arose")
    bar = U * 152 / 156
    b.box(L, y, bar, 13, RUST)
    b.box(L + bar, y, U - bar, 13, TEAL)
    y = b.two(
        y + 35,
        (
            "152 missing replies",
            "The exact answer and location chosen by eight full reads never appeared among the replies we bought.",
        ),
        (
            "4 errors in selection",
            "The original answer was available here. Even perfect final selection could only repair this small part of the gap.",
        ),
    )
    y = b.note(
        y + 13,
        "At 256 the rule checking the opener last paid for 3,746 complete reads. These counts compare addresses and quotations with a model. Human correctness is a different test. Intervals adjust for ten contrasts.",
    )
    b.stop(y)
    b.foot(
        "RECHECK.md   /   recheck_scores.csv   /   recheck_effects.csv   /   Article resampling, decisions held fixed."
    )


def mixture(b):
    y = b.section(
        "rule_mixture",
        CROP + "04",
        "Can we mix our way to the target?",
        "None of 2,556 tested rules kept all four scores within a point of the reference. Even the best random mixture had to give up 1.71 points on at least one measure.",
        2,
    )
    y = b.heading(y, "Strongest observed protection at each allowance")
    items = [["Allowance", "F1", "Correct source", "Late F1", "Hard F1"]]
    for cap in (128, 160, 192, 256, 320):
        d = row("recheck_selection", group="cap", choice=cap)
        items.append([str(cap)] + [pct(d[k]) for k in ("f1", "hit", "late", "hard")])
    d = row("recheck_baseline", n=3072)
    items.append(["Required"] + [pct(float(d[k]) - 0.01) for k in ("f1", "hit", "late", "hard")])
    y = b.table(y, [109, 78, 115, 91, U - 393], items, emph=(6,), height=24, pt=9.4)
    y = b.note(
        y + 14,
        "Each row minimizes the largest excess loss at that cap. At 320 the actual F1 loss is 1.007 points. Late and hard have 131 and 60 cases. Each requires finding a source ranked fourth through eighth before or after a cheap locator.",
    )
    y = b.heading(y + 16, "A short proof with all 2,556 alternatives")
    y = b.par(
        y,
        "Give overall F1 loss a weight of 61.06% and hard F1 loss the rest. The weighted average cannot exceed the worse loss. Every observed rule has a weighted loss of at least 1.7074 points using the exact weights. Any fixed lottery over these rules must obey the same lower bound.",
    )
    y = b.par(
        y + 10,
        "A 79.82% share for a seven-layer reader at 320 and the rest for an averaging reader at 256 ties the two losses. Both other losses are smaller. That establishes the optimum for this menu.",
    )
    y = b.callout(
        y + 8,
        "What if we allow the expensive reference too?",
        "The cheapest qualifying combination needs the reference 41.43% of the time and costs 774.10 units per request. A second weighted inequality certifies this price.",
    )
    y = b.note(
        y + 17,
        "This additional calculation uses the exact stored decimals. It assumes common probabilities across blocks. A gate trained to vary those probabilities or the earlier competitive service falls outside the proof.",
    )
    b.stop(y)
    b.foot(
        "THEORY.md §568   /   recheck_bound.csv   /   Recompute with python -S -m experiments.recheck_bound"
    )
