"""Two controls for spatial resolution, numerical error and exact implementation."""

from .layout import BOLD, GRAY, INK, MID, RUST, TEAL, L, R, U, row

TOPIC = "AZ   /   Finding a detail     "


def precision(b):
    y = b.section(
        "detail_read",
        TOPIC + "01",
        "What is a finer field?",
        "Imagine looking for a single mark in a passage. Splitting the passage into more parts can locate it more precisely. Measuring the direction of each part more accurately is a different change.",
        0,
    )
    y = b.heading(y, "One five-word region at three resolutions")
    step = U / 5
    for i, word in enumerate(("Only", "the", "east", "gate", "opened")):
        b.label(L + (i + 0.5) * step, y + 8, word, 10.4, BOLD, INK, "center")
    for j in range(6):
        b.line(L + j * step, y + 17, L + j * step, y + 117, MID, 0.6, [2, 2])
    for j, n in enumerate((1, 2, 4)):
        h = y + 25 + j * 31
        for i in range(n):
            x = L + i * U / n
            accent = i == n // 2
            b.box(x + 1, h, U / n - 2, 23, TEAL if accent else GRAY)
            b.label(
                x + 0.5 * U / n,
                h + 15,
                ("5 words", "2½ words", "1¼ words")[j],
                9.2,
                BOLD,
                "#FFFFFF" if accent else MID,
                "center",
            )
    y = b.note(
        y + 135,
        "In the lower two rows the green cell starts halfway through “east”. Each side gets half of that word’s contribution. The author’s spelling and the word itself stay intact.",
    )
    y = b.heading(y + 16, "What the experiment adds to the book")
    y = b.par(
        y,
        "An encoder assigns 384 numbers to each text piece. Add these slopes across a cell, then normalize the result. For a new question, a dot product ranks the eight cells. We asked how cheaply we could recover the first choice made with all 384 half-precision numbers.",
    )
    y = b.two(
        y + 16,
        (
            "Smaller parts",
            "The same original token states give us one, two, four or eight directions per region. We can freeze the decoder and replace only the local signal.",
        ),
        (
            "More precise numbers",
            "Start at the surrounding direction. In each step store a sign per coordinate and one common step size. The best common step for squared error is the mean absolute error.",
        ),
    )
    y = b.callout(
        y + 12,
        "What the answer means",
        "A cell wins when its direction best matches the question. Only a separate comparison against the marked words can say if this helped recover a quotation.",
    )
    b.stop(y)
    b.foot(
        "Illustrative five-word geometry   /   grove.py   /   grove_profile.py   /   Theory 829 to 833"
    )


def layers(b):
    y = b.section(
        "detail_bits",
        TOPIC + "02",
        "Precision is cheaper than proof",
        "Eight cells compete in each of 57,600 regions. With four corrections to the region direction, the winning cell agrees with a full-vector comparison 96.01% of the time.",
    )
    y = b.heading(y, "What is gained by adding the next correction?")
    table = [["Corrections", "Extra storage", "Vector error", "Score error", "Same winner"]]
    for i in range(5):
        d = row("grove_precision", group="test", kind="relative", plane=i)
        table.append(
            [
                str(i),
                f"{754328 * 50 * i / 1e6:.2f} MB",
                f"{float(d['vector']):.3f}",
                f"{float(d['scalar']):.4f}",
                f"{float(d['agreement']) * 100:.2f}%",
            ]
        )
    table.append(["Full vectors", "579.32 MB", "0", "0", "100.00%"])
    y = b.table(y, [U - 374, 94, 93, 91, 96], table, height=23, emph=(2, 5))
    y = b.note(
        y + 14,
        "Root mean square errors. Storage is additional to the 91.15 MB of existing vectors for these 60 books. Starting the first layer from zero instead achieved 84.99% agreement, 0.57 points more.",
    )
    y = b.heading(y + 16, "What if the winner must be exact?")
    a = L + 85
    width = U - 176
    for j, (tag, p, q) in enumerate((("Direct", 0, 353.8944), ("Four layers", 95.95, 289.84))):
        h = y + 6 + 32 * j
        b.label(L, h + 12, tag, 9.3, BOLD, INK)
        b.box(a, h, width * p / 390, 17, RUST)
        b.box(a + width * p / 390, h, width * q / 390, 17, TEAL)
        b.label(R, h + 12, f"{p + q:.2f} MB", 9.5, BOLD, INK, "right")
    y = b.note(
        y + 76,
        "Rust counts the signs, scales and error bounds inspected. Green counts full directions. Each interval must exclude all possible rivals before we can stop asking for the next correction.",
    )
    y = b.callout(
        y + 12,
        "Where the extra cost came from",
        "Only 1,657 choices were settled before the fallback. The remaining comparisons required 377,394 full vectors in addition to the earlier estimates. The proof matched every winner but cost 9% extra in simulated reads.",
        warm=True,
    )
    b.stop(y)
    b.foot("grove_precision.csv   /   grove_accuracy.csv   /   460,800 scored cells on 60 books")


def text_gain(b):
    y = b.section(
        "detail_words",
        TOPIC + "03",
        "Did the reader find more evidence?",
        "Keep the same decoder, source and questions. Change only the number of cells into which the encoder’s output is divided. Count complete quotations in 5,400 excerpts.",
    )
    y = b.heading(y, "The same decoder at four spatial resolutions")
    table = [["Cells", "No reads", "Adaptive", "Joint tokens", "All 32 reads"]]
    for j, key in ((1, "level1"), (2, "level2"), (4, "level4"), (8, "eight")):
        a, c, d = [
            row("grove_summary", mode=key, method=p) for p in ("fixed0", "next_1_8_6", "fixed32")
        ]
        table.append(
            [str(j), *[f"{int(n):,}" for n in (a["hits"], c["hits"], c["tokens"], d["hits"])]]
        )
    y = b.table(y, [U - 400, 94, 97, 103, 106], table, height=25, emph=(1, 4))
    y = b.note(
        y + 14,
        "The same adaptive rule can change how much the reader buys, shown in joint tokens. The outer two hit columns keep all observations fixed.",
    )
    y = b.heading(y + 19, "What changed between one and eight cells?")
    table = [["Paid observations", "Corrected", "Spoiled", "Net", "95% range, points"]]
    for label, rule in (("None", "fixed0"), ("Adaptive", "next_1_8_6"), ("All 32", "fixed32")):
        x = row("grove_resolution", method="eight." + rule, control="level1." + rule, width="all")
        table.append(
            [
                label,
                x["gained"],
                x["lost"],
                f"{int(x['gained']) - int(x['lost']):+d}",
                f"{float(x['low']):+.2f} to {float(x['high']):+.2f}",
            ]
        )
    y = b.table(y, [U - 327, 77, 68, 55, 127], table, emph=(3,))
    y = b.callout(
        y + 15,
        "The same decoder at two numerical precisions",
        "At eight cells, using the full vector in place of a single correction gave 3, 4 and 4 more successes in the three settings. With all observations this meant 42 gains and 38 losses. The paired interval still includes zero.",
    )
    y = b.par(
        y + 16,
        "A further control shuffled the eight positions and let the decoder learn again. Keeping the positions in order helped by 10 when no reads were allowed and hurt by 12 with all reads. Neither change was conclusive.",
    )
    b.stop(y)
    b.foot(
        "grove_resolution.csv   /   10,000 paired book resamples   /   Intervals are exploratory"
    )


def prices(b):
    y = b.section(
        "detail_price",
        TOPIC + "04",
        "What would the same quality cost?",
        "The validation winner with one correction bought only 440,193 joint tokens for all 1,800 evaluation questions. It still had to find at least 2,682 complete quotations in the resulting 5,400 views.",
    )
    y = b.heading(y, "How much evidence did the chosen rule retain?")
    table = [["View", "Complete", "Reference", "Gained", "Lost", "Net"]]
    for n in (48, 112, 224, "all"):
        d = row("grove_changes", width=n, control="dense.prior32")
        table.append(
            [
                f"{n} words" if n != "all" else "All views",
                d["hits"],
                d["other"],
                d["gained"],
                d["lost"],
                str(int(d["gained"]) - int(d["lost"])),
            ]
        )
    y = b.table(y, [U - 377, 89, 85, 72, 65, 66], table, emph=(4,))
    y = b.note(
        y + 13,
        "The primary rule finished 48 below the target, with an estimated change of -1.89 percentage points [-3.30, -0.54] relative to the reference. The other validation winner using a single layer from zero missed by 22.",
    )
    y = b.heading(y + 18, "Give the competitors all 989 fixed plans")
    y = b.par(
        y,
        "At 440,193 tokens, the best fixed mixture found 2,633.9 matches in expectation. It used the two-correction reader with one or two observations. Assigning the second read at random on 58.3% of requests essentially tied our adaptive choice.",
    )
    y = b.two(
        y + 13,
        (
            "Original target",
            "At 2,682 matches the fixed mixture needed 672,577 tokens. The new reader cleared this target in 1,090 of 10,000 book resamples.",
        ),
        (
            "Stronger target",
            "At most one point behind the best fixed score requires 2,699 successes. That cost the mixture 852,321 tokens. Our reader cleared this bar in four resamples.",
        ),
    )
    y = b.callout(
        y + 12,
        "No saving can be claimed for missing the quality target",
        "With all 32 observations, two corrections gave 2,750 hits. The older memory with no added cells had 2,749. One method fixed 50 mistakes by the other and introduced 49.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "grove_changes.csv   /   grove_prices.csv   /   grove_mixtures.csv   /   Replayed inputs"
    )


def speed(b):
    y = b.section(
        "detail_host",
        TOPIC + "05",
        "How fast is the rest of the reader?",
        "Run the same two-round book reader twice. Supply identical saved model replies to both implementations. Can we remove most of the remaining cost while producing exactly the same output?",
    )
    y = b.heading(y, "Compute the same 5,400 excerpts")
    table = [["Operation", "Original", "Optimized", "Speed", "95% range"]]
    for label, key in (
        ("Search and ranking", "search"),
        ("Score regions", "rank"),
        ("Choose reads", "decide"),
        ("Resolve phrases", "resolve"),
        ("Format text", "format"),
        ("Total with loading", "seconds"),
    ):
        d = row("spruce_host_comparison", statistic="median", part=key)
        table.append(
            [
                label,
                *[f"{float(d[k]):.3f} s" for k in ("original", "compiled")],
                f"{float(d['ratio']):.2f}×",
                f"{float(d['ratio_low']):.2f} to {float(d['ratio_high']):.2f}",
            ]
        )
    y = b.table(y, [U - 324, 80, 85, 65, 94], table, height=23, emph=(1, 4, 6))
    y = b.note(
        y + 14,
        "Sum the median of three runs within each book and implementation. Alternate their order. The total also includes fetching saved network outputs. All 60 books were faster.",
    )
    y = b.two(
        y + 18,
        (
            "Share repeated comparisons",
            "Process 64 rows together. Keep the chosen leaf at every tree node in one byte. Sum the original leaf scores in order. Across 2,388,696 raw predictions we found no remaining difference.",
        ),
        (
            "Count a phrase by subtraction",
            "For each search term, count the matches up to each word boundary. Subtract the counts at the two ends of a phrase. Reuse these exact numbers for all candidate phrases.",
        ),
    )
    y = b.callout(
        y + 12,
        "A tiny difference that could have changed the answer",
        "Four synthetic probes exposed a mismatch. The reference library treats very small inputs as zero. We incorporated this into the thresholds and checked all 6,459 probes. Rounding a tied rank too early also changed the search.",
    )
    y = b.par(
        y + 16,
        "The neural encoders still need to run on a new question. A fixed reader gets the same optimizations. Only timing both readers from the question to the excerpt will reveal the value of the adaptive policy.",
    )
    b.stop(y)
    b.foot(
        "spruce_host_comparison.csv   /   spruce_host_audit.csv   /   10,000 paired book resamples"
    )
