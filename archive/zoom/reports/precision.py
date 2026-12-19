"""What a cached token can see, which answers changed and what a compact story costs."""

from .layout import BOLD, INK, LINE, MID, MONO, PALE, PAPER, RUST, SLATE, TEAL, L, U

TOPIC = "AI   /   Numerical checks      "


def mask(b):
    y = b.section(
        "attention_mask",
        TOPIC + "01",
        "Which words can a token see?",
        "While reading a supplied question, the first word may look back at the story and at itself. On our GPU we found a cache calculation in which it could also look ahead. Two readers agreed because both used the same shortcut.",
    )
    y = b.heading(y, "Give each new word its own coordinate")
    for branch in range(2):
        x = L + branch * 262
        b.label(x, y + 3, ["Intended access", "A faulty block"][branch], 9.5, BOLD, INK)
        for i in range(6):
            b.label(x + 10, y + 23 + 14 * i, str(i + 1), 8.2, MONO, SLATE, "right")
            for j in range(6):
                fill = TEAL if j <= i else RUST if branch and j < 4 else PALE
                b.box(x + 19 + 35 * j, y + 14 + 14 * i, 32, 12, fill, r=1.5)
    y = b.note(
        y + 114,
        "Schematic for six incoming words. Rows are queries, columns are keys. Green cells are allowed. The extra red cells would let a later word influence an earlier one. The complete story to the left is omitted.",
    )
    y = b.par(
        y + 11,
        "With all scores equal and all stored values zero, the output coordinate for a future word must vanish. With 97 cached positions, 63 new words and width 128, the first new position put one eighth of its attention on future words.",
    )
    y = b.table(
        y + 6,
        [U - 292, 91, 97, 104],
        [
            ["Test", "Shapes", "Faults", "After repair"],
            ["CPU", "3,870", "0", "0"],
            ["GPU", "3,870", "405", "0"],
            ["GPU, request shapes", "34", "10", "0"],
        ],
        height=23,
        emph=(2,),
    )
    y = b.note(
        y + 14,
        "MLX 0.27.1. A fault means a nonzero contribution from a future word. We chose the first grid to exercise block boundaries. Its frequency is specific to these shapes.",
    )
    y = b.callout(
        y + 8,
        "What fixed it?",
        "We supplied the allowed positions explicitly. This removed the measured fault before the first full story test. We then checked the prompt histories of the earlier experiments and repeated the affected requests.",
    )
    b.stop(y)
    b.foot(
        "TRIANGLE.md   /   triangle_grid_gpu.csv   /   triangle_grid_cpu.csv   /   THEORY sections 594 to 595"
    )


def replay(b):
    y = b.section(
        "attention_replay",
        TOPIC + "02",
        "Which results had to change?",
        "We checked 23,691 earlier generation calls. A request can inherit a faulty calculation even if its own new positions are safe. We found 253 calls with a possible exposure and repeated their complete histories.",
    )
    y = b.table(
        y,
        [U - 270, 89, 85, 96],
        [
            ["Requests", "Replayed", "At risk", "Changed"],
            ["Progressive reading", "200", "97", "48"],
            ["Concise replies and controls", "256", "123", "52"],
            ["Scientific papers", "126", "24", "20"],
            ["Legal accounts", "18", "9", "9"],
            ["All calls in 151 histories", "600", "253", "129"],
        ],
        height=23,
        emph=(5,),
    )
    y = b.note(
        y + 15,
        "The old calculation reproduced every archived reply. The corrected one changed the text of 129 replies and the length of 95. All 347 comparison replies outside the risk group stayed identical.",
    )
    y = b.heading(y + 17, "What changed after the correction?")
    for label, s in [
        (
            "Fiction",
            "A longer view gained 3.52 word-F1 points for a concise answer. The earlier estimate was 3.19. One of three adjusted intervals moved just above zero. The first panel remained inconclusive.",
        ),
        (
            "Papers",
            "Across 96 papers, the length-directed generator rose from 25.56 to 25.60 mean ROUGE-L. Nested quotations retained a 7.08-point lead [5.07, 9.10]. The quotation method never used this calculation.",
        ),
        (
            "Accounts",
            "On 96 cases the short reply fell from 25.46 to 25.34 unstemmed ROUGE-L. Matches to the 476 reference numbers rose from 232 to 241. This count cannot tell whether a number described the right event.",
        ),
    ]:
        b.label(L, y, label, 9.5, BOLD, TEAL)
        y = b.par(y, s, x=L + 82, width=U - 82, pt=9.95, leading=14.75) + 10
    y = b.callout(
        y,
        "One discrepancy remained",
        "In the first wave, cached and fresh prompts produced different answers in 17 of 304 comparisons. Correcting the visibility of future words removed 16. The other difference occurred in an unflagged request.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "triangle_replay_all.csv   /   triangle_effects.csv   /   triangle_papers.csv   /   triangle_cache.csv"
    )


def interval(b):
    y = b.section(
        "attention_interval",
        TOPIC + "03",
        "How close was the result?",
        "Did the concise answer improve from 256 to 1,536 words? The same three comparisons were planned before the original run. We kept the 19 titles together for resampling, with twelve questions per title.",
        0,
    )
    y = b.heading(y, "Gain in word F1 and adjusted interval")

    def pos(t):
        return L + 116 + (U - 126) * (t + 0.6) / 8.1

    for t in (0, 2, 4, 6):
        x = pos(t)
        b.line(x, y + 5, x, y + 77, MID if not t else LINE, 0.8)
        b.label(x, y + 91, str(t), 8.4, MONO, MID, "center")
    for i, (tag, mid, lo, hi, col) in enumerate(
        [("Original", 3.189, -0.272, 6.867, RUST), ("Corrected", 3.518, 0.029, 7.145, TEAL)]
    ):
        h = y + 27 + i * 34
        b.label(L, h + 3, tag, 9.5, BOLD, col)
        b.line(pos(lo), h, pos(hi), h, col, 2.1)
        for x in (pos(lo), pos(hi)):
            b.line(x, h - 5, x, h + 5, col, 1.3)
        b.dot(pos(mid), h, 4.7, col)
        b.box(pos(mid) - 24, h - 18, 48, 11, PAPER)
        b.label(pos(mid), h - 10, f"+{mid:.3f}", 8.65, MONO, col, "center")
    y = b.note(
        y + 113,
        "The corrected lower endpoint was +0.029 in the original 10,000 resamples. Changing any one simulation seed can matter this close to zero.",
    )
    y = b.heading(y + 17, "Count every possible title resample")
    y = b.par(
        y,
        "There are 19 choices for each of 19 draws. Instead of listing every outcome, count how many ways each total can occur. Round title effects down and up to bound the answer. The exact lower endpoint lies inside the resulting bracket.",
    )
    y = b.table(
        y + 5,
        [U - 315, 91, 116, 108],
        [
            ["Lower endpoint", "Simulation", "At least", "At most"],
            ["Original", "-0.2717", "-0.2403", "-0.2392"],
            ["Corrected", "+0.0286", "+0.0745", "+0.0756"],
        ],
        height=23,
        emph=(2,),
    )
    y = b.note(
        y + 14,
        "For this fixed panel, an independent simulation of the same size has a 91.58% to 93.42% chance of a positive corrected lower endpoint. This is a calculation about simulation error.",
    )
    y = b.callout(
        y + 9,
        "What remains uncertain?",
        "Thirteen titles gained and six lost. The longer view hurt 59 answers. A similarity model favored the change, while the interval for agreement in both directions still included zero. A wider view can also make an answer less precise.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "TURN-REVISED.md   /   triangle_contrasts.csv   /   percentile_checks.csv   /   THEORY sections 613 to 614"
    )


def stories(b):
    y = b.section(
        "attention_pilot",
        TOPIC + "04",
        "Can we keep less of the story?",
        "A model reread each story once to supply examples of future attention queries. We fitted one field per head before looking at any question. We then asked 66 questions on four training stories using the same model and four possible answers.",
    )
    y = b.heading(y, "How much memory did each reader need?")
    y = b.table(
        y,
        [U - 265, 77, 65, 57, 66],
        [
            ["Memory per story", "MB", "Right", "Hard", "Same"],
            ["Original cache", "1,031.23", "44", "20", "66"],
            ["Four-bit storage", "290.03", "44", "20", "66"],
            ["No story", "1.18", "32", "14", "37"],
            ["Attention peaks, 192", "31.85", "34", "16", "42"],
            ["Fit changes, 192", "32.10", "29", "13", "44"],
            ["Fit changes, 384", "60.63", "36", "16", "48"],
            ["Attention peaks, 384", "60.16", "37", "18", "51"],
        ],
        height=22,
        emph=(2,),
    )
    y = b.note(
        y + 15,
        "Right counts correct choices. Of 66 questions, 31 were hard. Same counts agreement with the original reader. Beyond the listed interior positions we always kept 16 at the start and eight at the end.",
    )
    y = b.heading(y + 17, "Why faster reads did not repay the write")
    y = b.table(
        y,
        [U - 265, 88, 87, 90],
        [
            ["Seconds for all four stories", "Write", "Read", "Total"],
            ["Original cache", "118.96", "40.67", "159.63"],
            ["Four-bit storage", "119.17", "41.92", "161.09"],
            ["Fit changes, 192", "314.95", "27.01", "341.96"],
        ],
        height=22,
        emph=(3,),
    )
    y = b.par(
        y + 22,
        "Fitting the response and its derivative saved 0.207 seconds per question once ready. Paying back the extra write would take about 237 questions per story at these rates. We saw 16.5. Even then the reader lost 15 correct answers across this panel.",
    )
    y = b.note(
        y + 4,
        "Local pilot with 27,974 story tokens, one GPU and pretokenized questions. Timings include each writer’s dependencies. No claim about new stories follows from these four training cases.",
    )
    b.stop(y)
    b.foot(
        "FOLIO.md   /   folio_pilot_frames.csv   /   folio_pilot_summary.csv   /   folio_pilot_heads.csv"
    )
