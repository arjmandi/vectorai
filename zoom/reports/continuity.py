"""What can be preserved when a word, question, layer or calculation is omitted?"""

from .layout import BOLD, INK, LINE, MID, MONO, PALE, PAPER, RUST, SLATE, TEAL, L, R, U

TOPIC = "AJ   /   Preserving evidence      "


def shared(b):
    y = b.section(
        "retain_shared",
        TOPIC + "01",
        "Count a repeated name only once",
        "An answer might appear near both ends of a paragraph. Adding the probabilities of its two mentions can count the same name twice. We want its probability of appearing at least once, with a precise link to the source.",
    )
    y = b.heading(y, "Share the calculation between the two occurrences")
    for row, name in enumerate(("Elena", "Jon")):
        b.label(L, y + row * 24 + 9, name, 9.5, BOLD, INK)
        for i, word in enumerate(
            ("Elena", "met", "Jon", "outside", "the", "hall.", "Jon", "thanked", "Elena.")
        ):
            x = L + 56 + i * 48.5
            marked = name == word.strip(".")
            b.box(x, y + row * 24 - 4, 46, 19, TEAL if marked else PALE, r=1.5)
            b.label(
                x + 23,
                y + row * 24 + 9,
                word,
                8.7,
                BOLD if marked else MONO,
                PAPER if marked else SLATE,
                "center",
            )
    y = b.note(
        y + 63,
        "Illustration. In each row, the first successful mention receives credit. Once the name has been found, a second match cannot add new credit. The summary of each intervening stretch can serve many names.",
    )
    y = b.par(
        y + 10,
        "For a fixed set of count categories, we can index the effect of reading a stretch of text and then jump between mentions. Calculating probabilities for all distinct strings takes quadratic work in the expanded input length, even when many names recur.",
    )
    y = b.table(
        y + 9,
        [80, 117, 99, 94, U - 390],
        [
            ["Words", "Names", "Old, sec", "New, sec", "Output, MB"],
            ["128", "6,176", "0.070", "0.017", "0.25"],
            ["256", "24,640", "0.532", "0.071", "0.99"],
            ["512", "98,432", "4.102", "0.285", "3.94"],
            ["1,024", "393,472", "Unmeasured", "1.058", "15.74"],
            ["2,048", "1,573,376", "Unmeasured", "3.936", "62.94"],
        ],
        height=23,
        emph=(3,),
    )
    y = b.note(
        y + 15,
        "One list of unique words repeated in order. Medians of three trials on one thread. Working memory is extra. Up to 512 words all addresses matched, with probability differences below 0.000000000000001.",
    )
    y = b.callout(
        y + 10,
        "When is the larger table unnecessary?",
        "For just three displays with the answer weights already known, a bound removed most candidates. Across 1,959 questions the large reader's decision time fell from 7.84 to 0.50 seconds. The extra range index then made little difference.",
    )
    b.stop(y)
    b.foot("RELAY.md   /   relay_dense.csv   /   relay_select.csv   /   THEORY sections 584 to 587")


def price(b):
    y = b.section(
        "retain_price",
        TOPIC + "02",
        "Who benefits from a faster decision?",
        "We gave the faster calculation to every reader that could use it. It saved the most time for the full model. The speed advantage of the signed rule over its nearest qualifying competitor fell from 1.23 to 1.18 times.",
    )
    y = b.table(
        y,
        [U - 257, 75, 91, 91],
        [
            ["Three views per question", "F1", "Old, sec", "New, sec"],
            ["Small model", "67.36", "12.03", "12.05"],
            ["Protected small model", "67.22", "20.35", "12.47"],
            ["Discounted gain, 50%", "70.15", "20.46", "20.33"],
            ["Signed gain, 50%", "70.45", "20.50", "20.45"],
            ["Discounted gain, 62.5%", "71.38", "25.20", "24.09"],
            ["Discounted gain, 75%", "71.69", "29.27", "27.82"],
            ["Full model", "71.45", "36.23", "28.69"],
            ["Both on every request", "72.56", "51.73", "45.36"],
        ],
        height=22.4,
        emph=(4, 7),
    )
    y = b.note(
        y + 14,
        "MultiSpanQA validation. Medians of three separate runs over 1,959 questions per policy, including model loading. Comparisons use the same timing panel. All 317,358 displays kept the original answer sets, decisions and locations.",
    )
    y = b.heading(y + 16, "What would it take to halve the bill?")
    for i, (label, v, col) in enumerate(
        [
            ("First pass and priority", 12.445, RUST),
            ("Signed, entire service", 20.45, TEAL),
            ("Next qualifying reader", 24.09, MID),
        ]
    ):
        h = y + 27 * i
        b.label(L, h + 10, label, 9.5, BOLD, INK)
        b.box(L + 150, h, 11.86 * v, 12, col, r=1)
        b.label(L + 158 + 11.86 * v, h + 10, f"{v:.2f} s", 8.8, MONO, col)
    x = L + 150 + 11.86 * 12.047
    b.line(x, y - 6, x, y + 72, RUST, 1.3)
    b.label(x, y + 86, "Target 12.05 s", 8.9, BOLD, RUST, "center")
    y = b.note(
        y + 105,
        "Even the fastest observed first pass with priority cost 12.39 seconds. The chart uses the median first-pass cost. Faster final decisions alone cannot close this gap.",
    )
    y = b.callout(
        y + 9,
        "Quality is the second hurdle",
        "The signed rule lost 0.999 F1 points. Its adjusted interval ran from a loss of 2.843 to a gain of 0.755. Only buying both models every time excluded a loss greater than one point among the alternatives.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "RELAY-SERVICE.md   /   relay_live_summary.csv   /   relay_live_effects.csv   /   relay_live_changes.csv"
    )


def schedule(b):
    y = b.section(
        "retain_schedule",
        TOPIC + "03",
        "Where should a reusable block end?",
        "Suppose three eight-word prompts have their first seven words in common. A full block can hold eight. We can choose a shorter first block so that every subsequent request can reuse the same computation.",
    )
    y = b.heading(y, "One shared block, three endings")
    for row in range(3):
        h = y + row * 24
        b.label(L, h + 12, "View " + str(row + 1), 9.2, BOLD, INK)
        for i in range(8):
            x = L + 62 + i * 43
            fill = RUST if i == 7 else (TEAL if row == 0 else PALE)
            b.box(x, h, 40, 17, fill, r=1)
            word = str(i + 1) if i < 7 else "ABC"[row]
            b.label(x + 20, h + 12, word, 8.6, MONO, SLATE if fill == PALE else PAPER, "center")
        b.label(R, h + 12, ["8 paid", "1 paid", "1 paid"][row], 8.9, MONO, MID, "right")
    y = b.note(
        y + 85,
        "At a fee of two word positions per call, three independent calls cost 30. The shared block and three final words cost 18 in four calls. Real prompts use tokens, and each cut can also affect the numerical calculation.",
    )
    y = b.par(
        y + 11,
        "We chose common boundaries for 684 sessions of four views on 19 books. The main plan can split at multiples of sixteen, with at most 512 tokens per block. We charged 64 positions per call, even when a shorter cut enabled more sharing.",
    )
    y = b.table(
        y + 9,
        [U - 278, 109, 66, 103],
        [
            ["Across all sessions", "Tokens", "Calls", "Total cost"],
            ["Uniform width of 512", "2,313,373", "5,624", "2,673,309"],
            ["Best grid per session", "1,891,485", "8,687", "2,447,453"],
            ["Common cuts, aligned", "1,612,637", "6,156", "2,006,621"],
            ["Relaxed lower bound", "1,597,400", "4,150", "1,863,000"],
        ],
        height=23,
        emph=(3,),
    )
    y = b.note(
        y + 14,
        "The grid control chose among six widths for each session. The aligned plan cost less on all 684. These are replayed costs for a fixed set of prompts. The fee is illustrative.",
    )
    y = b.callout(
        y + 10,
        "Which conclusions require a live model?",
        "The aligned plan came within 0.95% of the fewest possible prompt tokens, with 48.34% more block calls than the relaxed lower bound. We still have to time generation and check which words actually change.",
    )
    b.stop(y)
    b.foot(
        "STABLE.md   /   stable_costs.csv   /   stable_uniform.csv   /   THEORY sections 618 to 621"
    )


def order(b):
    y = b.section(
        "retain_order",
        TOPIC + "04",
        "Does padding change an answer?",
        "The first full story test stopped when a score moved by 2.25, above the 0.5 investigation threshold. We had merely regrouped the same stored words. Every key, value and weight compared equal.",
    )
    y = b.heading(y, "Keep the question in the same physical positions")
    for i, (tag, seq) in enumerate(
        (
            ("Story first, short", "SSSSQQQ"),
            ("Story first, padded", "SSSS...QQQ"),
            ("Question first, short", "QQQSSSS"),
            ("Question first, padded", "QQQSSSS..."),
        )
    ):
        h = y + i * 21 + 6 * (i // 2)
        b.label(L, h + 10, tag, 9.3, BOLD, INK)
        for j, t in enumerate(seq):
            x = L + 153 + 34 * j
            col = {"Q": RUST, "S": TEAL, ".": PALE}[t]
            b.box(x, h - 2, 31, 16, col, r=1)
            if t != ".":
                b.label(x + 15.5, h + 9, t, 8.3, MONO, PAPER, "center")
    y = b.note(
        y + 103,
        "Schematic. Story positions are green. Question positions are red. Ignored padding is gray. The original positional encoding stays the same and a question token can still see only its own past and the story.",
    )
    y = b.table(
        y + 7,
        [U - 331, 94, 83, 86, 68],
        [
            ["Original grouping vs", "Precision", "Moved", "Max drift", "Letters"],
            ["No padding", "Native", "17 / 18", "2.25", "0"],
            ["Layer maximum", "Native", "18 / 18", "1.50", "1"],
            ["No padding", "Float32", "18 / 18", "0.75", "0"],
            ["Layer maximum", "Float32", "18 / 18", "2.00", "0"],
            ["Question first, both", "Both", "0 / 18", "0.00", "0"],
        ],
        height=23,
        emph=(5,),
    )
    y = b.note(
        y + 15,
        "Moved counts questions with any changed score. Letters counts changed decisions. Each of four grouping and precision checks in the last row gave the same result. All use one training story.",
    )
    y = b.par(
        y + 11,
        "In the largest discrepancy case we fixed each layer's input. Removing padding changed 23 of 16,367,616 attention coordinates. Padding the layer to its maximum changed 176. With the question first, both counts were zero.",
    )
    y = b.callout(
        y + 8,
        "An engineering check has a limited scope",
        "Changing the order itself moved the scores on all 18 questions but left the 18 default letters unchanged. Numerical agreement within a layout cannot establish which one answers more questions correctly.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "MATCH-DRIFT.md   /   folio_drift_orders.csv   /   folio_drift_layers.csv   /   THEORY section 615"
    )


def moment(b):
    y = b.section(
        "retain_moment",
        TOPIC + "05",
        "What should a retained word carry?",
        "One fitted value reached 76,288 in a head whose original maximum magnitude was 24.25. We asked what a smaller memory could represent if every coordinate had to stay inside the range of the original story.",
    )
    y = b.heading(y, "Two quantities have to survive")
    y = b.two(
        y,
        ("Mass", "How strongly do the words in the story compete with new words in the question?"),
        (
            "Weighted content",
            "What message do those words contribute before the attention weights are normalized?",
        ),
    )
    y = b.par(
        y + 11,
        "Measure both quantities at example queries made by the model while it reads the story a second time. Start each retained entry with its original value and one unit of mass. Share the omitted contribution among the entries that the example still attends to.",
    )
    y = b.heading(y + 17, "A two-word example")
    for i, (word, left, right, col) in enumerate(
        [("Kept", 0.2, 1.0, TEAL), ("Omitted", 0.8, -1.0, RUST)]
    ):
        h = y + 27 * i
        b.label(L, h + 10, word, 9.7, BOLD, INK)
        b.box(L + 85, h, 220, 12, PALE, r=1)
        b.box(L + 85, h, 220 * left, 12, col, r=1)
        b.label(L + 317, h + 10, f"{left:.0%}", 9.3, MONO, col)
        b.label(R, h + 10, f"Value {right:+.0f}", 9.2, MONO, MID, "right")
    y = b.par(
        y + 68,
        "After redistribution the kept word carries five units of mass. It receives four copies of the other word's message. Its new value is (1 - 4) / 5, or -0.6. For this question it has exactly the right total mass and exactly the right answer.",
    )
    y = b.par(
        y + 9,
        "With more than one example, the first update conserves the sum of both quantities under a specified weighting. Each new value is an average of source values. This calculation is also a single forward step of a gradient equation.",
    )
    y = b.callout(
        y + 11,
        "Now change the question",
        "If the kept word gets 95% of the attention and the omitted word gets 5%, the true answer becomes +0.9. The original one-word memory said +1. The fitted one says -0.6. Perfect calibration on the first question reversed a correct sign on the second.",
        warm=True,
    )
    b.stop(y)
    b.foot("BARY.md   /   bary_law.py   /   THEORY sections 622 to 625")


def resolution(b):
    y = b.section(
        "retain_resolution",
        TOPIC + "06",
        "Can a finer solve lose information?",
        "For one statistic, yes. Keep the same equation, examples, saved words and end time. Take smaller steps. We move closer to the continuous solution while losing the exact conservation of the first step.",
    )
    y = b.heading(y, "Two errors at the same end time")
    x0 = L + 40
    gap = (U - 58) / 7
    baseline = y + 156
    for v in (0, 20, 40, 60):
        h = baseline - v * 2.35
        b.line(x0, h, R - 13, h, LINE, 0.65)
        b.label(x0 - 8, h + 3, f"{v}%", 8.5, MONO, MID, "right")
    for i, label in enumerate(("1", "2", "4", "8", "16", "32", "64", "Exact")):
        b.label(x0 + i * gap, baseline + 18, label, 8.5, MONO, MID, "center")
    curves = (
        (
            "Distance to continuous solution",
            TEAL,
            [54.302, 17.662, 7.740, 3.655, 1.779, 0.878, 0.436, 0.0],
        ),
        (
            "Mismatch in saved totals",
            RUST,
            [0, 25.0, 31.641, 34.361, 35.607, 36.206, 36.499, 36.788],
        ),
    )
    for k, (label, col, values) in enumerate(curves):
        for i, v in enumerate(values):
            x = x0 + i * gap
            h = baseline - v * 2.35
            if i:
                b.line(x - gap, baseline - values[i - 1] * 2.35, x, h, col, 1.9)
            b.dot(x, h, 3.2, col)
        b.dot(L + 7 + 258 * k, baseline + 45, 3.2, col)
        b.label(L + 17 + 258 * k, baseline + 48, label, 9.3, BOLD, col)
    y = b.note(
        baseline + 70,
        "Horizontal axis gives the number of steps to time one. Each error starts at 100% before any step. Means over 576 combinations of synthetic heads and weights. The exact column uses an independent continuous solution.",
    )
    y = b.heading(y + 15, "Why do the curves cross?")
    y = b.par(
        y,
        "Suppose the total error shrinks at a rate equal to its current size. One straight step of length one removes it all. Two half steps leave one quarter. At time one, the continuous solution still has 36.79% of its starting error.",
    )
    y = b.par(
        y + 8,
        "A separate comparison of 3,456 constrained fits covered longer runs and derivative measurements. Every value stayed in range. The largest value difference between the single- and double-precision implementations was below 0.000154.",
    )
    y = b.callout(
        y + 9,
        "Three different controls for resolution",
        "Taking more steps to the same time improves numerical fidelity. Running for longer can improve the fit. Saving more evidence can change which answers are possible. Only the language test can show whether the reader benefits.",
    )
    b.stop(y)
    b.foot(
        "BARY-CHECK.md   /   bary_integration.csv   /   bary_precision.csv   /   THEORY sections 623 to 625"
    )


def preserve(b):
    y = b.section(
        "retain_totals",
        TOPIC + "07",
        "Keep the total at every resolution",
        "We can fix the previous example. First assign the missing mass and content directly. Then refine only how they are distributed among the saved words. Every subsequent view should preserve the initial totals.",
    )
    y = b.heading(y, "Two restrictions can coexist")
    y = b.two(
        y,
        (
            "A limit for each word",
            "Choose a floor between the largest added message coordinate in absolute value and the mass added to the word. Keep the mass above that floor and every message coordinate within it.",
        ),
        (
            "One shift for each channel",
            "Add the same amount to that coordinate of every word and respect its limits. If the total becomes too high, reduce the shift. The previous solution proves that the target total is possible.",
        ),
    )
    y = b.par(
        y + 11,
        "With fixed floors, every step is a projection onto the same set. The stored quantities remain valid, the weighted totals stay fixed and the fitting loss cannot increase. Moving the floors also permits these checks, although it changes the set we are optimizing over.",
    )
    y = b.table(
        y + 8,
        [U - 262, 92, 87, 83],
        [
            ["After 16 steps", "Loss left", "Max drift", "New error"],
            ["Initial step only", "100.00%", "0%", "0.412"],
            ["No restrictions", "95.83%", "Under 0.01%", "5.124*"],
            ["Value ranges only", "96.02%", "21.17%", "0.428"],
            ["Freeze mass", "99.66%", "Under 0.01%", "0.440"],
            ["Fixed floors", "96.58%", "Under 0.01%", "0.425"],
            ["Moving floors", "96.21%", "Under 0.01%", "0.431"],
        ],
        height=22.5,
        emph=(1, 5),
    )
    y = b.note(
        y + 14,
        "We tested 192 fresh synthetic heads on 128 fitting queries and 128 independent queries each. Drift measures the change in totals relative to added mass. New error is the pooled root mean squared output error. *The unrestricted fit had 21 invalid masses and excluded 31 queries with nonpositive denominators.",
    )
    y = b.callout(
        y + 9,
        "A better fit still lost on the new questions",
        "Keeping the totals and ranges fixed worked. All four valid refinements did worse than the initial step on new random queries. For a book we need to see whether real questions revisit relationships the authoring step can anticipate.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "BARY-REFINE.md   /   bary_refine.csv   /   bary_refine_cases.csv   /   THEORY sections 626 to 627"
    )


def pilot(b):
    y = b.section(
        "retain_result",
        TOPIC + "08",
        "How much can one reading save?",
        "A single pass through the story can predict where future questions might look. In our second pilot, that saved 30 times the space and 12.51 seconds on 66 ready questions. Preparing this memory cost an extra 16.62 seconds.",
    )
    y = b.table(
        y,
        [U - 282, 64, 70, 75, 73],
        [
            ["What we saved", "MB", "Right", "Agreed", "KL"],
            ["Original story cache", "1,031.2", "44", "66", "0.000"],
            ["Four bits per entry, plus scales", "290.0", "44", "66", "0.040"],
            ["KeyDiff", "31.9", "31", "37", "2.477"],
            ["Highest peaks on a second pass", "31.9", "35", "42", "2.306"],
            ["Public allocation, reference fit", "33.2", "33", "35", "2.389"],
            ["Same keys, relative fit", "33.2", "35", "49", "1.384"],
            ["Same keys, with derivatives", "33.2", "35", "49", "1.360"],
            ["Single pass, adaptive counts", "34.4", "39", "51", "1.402"],
        ],
        height=22.5,
        emph=(1, 8),
    )
    y = b.note(
        y + 14,
        "All four training stories were familiar from the first pilot. Each memory was fixed before opening the questions. MB is the mean reusable tensor size per story. Agreed counts letters matching the full cache. KL compares four-letter distributions with the full cache in natural units.",
    )
    y = b.heading(y + 16, "What did the comparison isolate?")
    y = b.par(
        y,
        "Holding the selected keys and allocation fixed, the relative fit lowered KL on every story versus our local implementation of a fast Attention Matching variant. Adding derivatives then lowered mean KL a little further. Neither the agreement count nor the number correct increased.",
    )
    y = b.par(
        y + 8,
        "The single-pass writer forecast future attention using states from the original reading. It gave more positions to heads with more concentrated evidence for those positions. It repaired four mistakes of the original and introduced nine. We inspected 43 readers on this panel.",
    )
    y = b.callout(
        y + 9,
        "Where is the crossover?",
        "At the observed rates the single-pass memory would catch up on time at about 22 questions per story. We measured 16.5. Even with unlimited reuse its ready advantage would remain about 1.44 times on this workload.",
    )
    b.stop(y)
    b.foot(
        "MATCH-TRIAL.md   /   folio_mixed_summary.csv   /   folio_mixed_frames.csv   /   Four training stories"
    )


def upper(b):
    y = b.section(
        "retain_depth",
        TOPIC + "09",
        "Do all words need all 36 layers?",
        "Even a small story memory leaves a long question to process. We stopped updating most question words in the final layers, while allowing the active word to keep consulting them. Every row below uses the same compact story.",
    )
    y = b.table(
        y,
        [U - 246, 53, 66, 63, 64],
        [
            ["Question calculation", "Right", "Agreed", "Sec", "Speed"],
            ["Full depth, all words", "31", "47", "26.73", "1.52x"],
            ["Decide immediately at layer 24", "21", "29", "17.86", "2.28x"],
            ["Ignore earlier words after layer 24", "13", "21", "18.35", "2.22x"],
            ["Copy their states at layer 24", "34", "43", "18.76", "2.17x"],
            ["Predict from state", "32", "48", "18.81", "2.17x"],
            ["Predict from state and change", "32", "48", "18.83", "2.16x"],
            ["Keep four active words", "32", "48", "19.61", "2.08x"],
            ["Predict from layer 20", "30", "30", "16.19", "2.52x"],
            ["Predict from layer 16", "17", "14", "13.58", "3.00x"],
        ],
        height=22,
        emph=(4, 6),
    )
    y = b.note(
        y + 14,
        "The shared 32.10 MB story uses uniform counts and an angular fit. The speed denominator is the ready full reader with the uncompressed story. It took 40.75 seconds, with 44 correct out of 66. The compact memory in this comparison differs from the one with adaptive counts.",
    )
    y = b.heading(y + 15, "Does predicting the next state help?")
    y = b.par(
        y,
        "Prediction using state and change cut relative state error from 65.76% for copying to 50.32%. Predicting from the current state alone gave 50.35%. The more elaborate method matched five more original letters than copying but answered two fewer questions correctly.",
    )
    y = b.par(
        y + 8,
        "Including setup, the state-and-change method took 158.05 seconds versus 159.59 for the full cache. A factor of 2.16 on a ready memory became 1.01 overall.",
    )
    y = b.callout(
        y + 9,
        "A useful comparison has a prepared baseline",
        "Fresh prompts took 120.69 seconds for the first question of each story. The same four questions took 2.38 seconds with an ordinary ready cache. Claiming that difference as the gain from the new representation would be misleading.",
        warm=True,
    )
    b.stop(y)
    b.foot("SPINE.md   /   folio_mixed_summary.csv   /   folio_mixed_heads.csv   /   Qwen3 4B")


def single(b):
    y = b.section(
        "retain_case",
        TOPIC + "10",
        "Why did the eighth choice change?",
        "One of 304 cached replies still differed from its fresh counterpart after we corrected the attention mask. The 1,542 input tokens were identical. The model chose the same first seven tokens, then generated two different replies.",
    )
    y = b.heading(y, "Repeat the cuts with an empty cache")
    x = L + 120
    width = U - 132
    for i, (tag, values, keep) in enumerate(
        (
            ("Fresh", (512, 1024, 1536, 1542), 0),
            ("Reuse", (428, 780, 1292, 1542), 780),
            ("Fresh, same cuts", (428, 780, 1292, 1542), 0),
        )
    ):
        h = y + 42 * i
        b.label(L, h + 10, tag, 9.3, BOLD, INK)
        prev = 0
        for v in values:
            a = x + width * prev / 1542
            sz = width * (v - prev) / 1542
            b.box(a, h, max(0.7, sz - 1.6), 13, PALE if v <= keep else RUST if i == 0 else TEAL)
            if sz > 12:
                b.label(a + sz / 2, h + 26, f"{v - prev}", 8.2, MONO, SLATE, "center")
            else:
                b.label(a + sz / 2, h + 26, f"{v - prev}", 8.2, MONO, RUST, "center")
            prev = v
    y = b.note(
        y + 131,
        "Labels count input tokens in each block. Gray marks earlier work. The original fresh run ended with a block of only six tokens. Repeating the cuts of the second run, from scratch, produced all 56 of its choices.",
    )
    y = b.table(
        y + 8,
        [U - 260, 87, 85, 88],
        [
            ["Compared with its fresh run", "Reused", "Generated", "Different"],
            ["Original reuse", "780", "56", "Yes"],
            ["Uniform blocks", "512", "42", "No"],
            ["Aligned plan", "768", "56", "No"],
            ["Flexible plan", "780", "56", "No"],
        ],
        height=23,
        emph=(3,),
    )
    y = b.note(
        y + 14,
        "We compared every prompt key and value, scores at the end of the prompt, generated token IDs and text. No future position was visible in 22 separate shape checks.",
    )
    y = b.par(
        y + 10,
        "For the original two paths, 4,160 key and 5,149 value coordinates already differed at the first layer. On choice eight each path preferred a different token by a gap of 0.5 in log probability.",
    )
    y = b.callout(
        y + 9,
        "What this explains",
        "Changing only where the input was split was sufficient to reproduce the discrepancy. Matching a fixed schedule recovered its own fresh result. A comparison between schedules can still give different words.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "STABLE-LIVE.md   /   stable_case.csv   /   stable_case_shapes.csv   /   stable_case_layers.csv"
    )
