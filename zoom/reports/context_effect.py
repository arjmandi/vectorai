"""Reproducing the teacher and choosing how much to spend at each position."""

from .layout import BOLD, GRAY, INK, MID, RUST, SANS, TEAL, L, U, row

TOPIC = "BG   /   Reading the right words     "


def context(b):
    y = b.section(
        "passage_terms",
        TOPIC + "01",
        "What else does the answer depend on?",
        "There are two reasons a shorter passage can change an answer. One of the words at its boundaries may be missing. Or the model may read the same words differently because some context has gone.",
    )
    y = b.heading(y, "Consider a reader searching for the date of adoption")
    x = L
    for j, (s, c) in enumerate(
        (
            ("The draft appeared in", MID),
            ("May.", RUST),
            ("The board", MID),
            ("adopted it", TEAL),
            ("in", MID),
            ("June.", INK),
        )
    ):
        x += b.label(x, y + 12, s, 11.3, BOLD if j in (1, 3, 5) else SANS, c) + 4.2
    y = b.note(
        y + 37,
        "Illustrative example. Keeping both months leaves both answers available. The verb tells us which date the question is asking for.",
    )
    y = b.two(
        y + 16,
        (
            "Which words receive attention?",
            "Count the attention assigned to each passage word over all the contributing queries, heads and layers. A word can receive a lot of attention while changing little about the final answer.",
        ),
        (
            "Which words change the answer?",
            "Nudge the log weight of a word in each layer. Work backwards from a smooth score for an answer to compute its derivative for every word, including its effect through later layers.",
        ),
    )
    y = b.heading(y + 16, "What we tested")
    y = b.par(
        y,
        "First run the full reader on 1,024 development questions from 48 articles. Pair each with the annotated passage and a highly ranked rival. Choose how much original context to keep using scores from that full run. Then run the same reader on the retained words with their original positions.",
    )
    y = b.par(
        y + 5,
        "Require both endpoints of the answer to match the first choice exactly. The question and special symbols always stay. The 30-position length limit uses original coordinates. An answer can have missing words between its endpoints.",
    )
    y = b.callout(
        y + 9,
        "A test of information, with no speed claim",
        "Even perfect reproduction of the larger model can preserve its errors. To save time, another model must decide which words to keep before paying for the large reader.",
    )
    b.stop(y)
    b.foot("ROWAN.md   /   THEORY §§863 to 865   /   A controlled test using a twelve-layer reader")


def retain(b):
    y = b.section(
        "passage_agree",
        TOPIC + "02",
        "The same answer with half the passage",
        "A mixture of endpoint probabilities and influence through the whole model improved on the same mixture with attention. A simple window around the already known answer did even better.",
    )
    y = b.heading(y, "How often did both endpoints stay the same?")
    table = [["Selection signal", "25%", "50%", "75%", "Lost at 50%", "Changed at 50%"]]
    for label, key in (
        ("Random", "random"),
        ("Answer window", "window"),
        ("Endpoints", "answer"),
        ("Attention", "attention"),
        ("Influence", "effect"),
        ("With attention", "plus_attention"),
        ("With influence", "plus_effect"),
    ):
        vals = [
            row("rowan_agreement", role="both", method=key, resolution=k)
            for k in ("0.25", "0.5", "0.75")
        ]
        table.append(
            [
                label,
                *[f"{int(a['same']):,}" for a in vals],
                f"{int(vals[1]['lost']):,}",
                f"{int(vals[1]['context']):,}",
            ]
        )
    y = b.table(y, [U - 353, 54, 54, 54, 85, 106], table, height=23, emph=(2, 7))
    y = b.note(
        y + 13,
        "Each column has 2,048 pairs. Lost means at least one endpoint was unavailable. Changed means the model saw both endpoints but chose a different answer. The last two rules assign 55% of weight to endpoint probabilities.",
    )
    y = b.heading(y + 13, "The selected words explain the entire difference")
    y = b.par(
        y,
        "Both combined rules retained the winning endpoints in every passage. The difference was 134 fewer changes of mind, a gain of 6.54 points [4.47, 8.76]. The gain was 5.76 points on annotated passages and 7.32 points on rivals. All intervals use 10,000 paired article resamples.",
    )
    y = b.two(
        y + 8,
        (
            "Window versus derivative",
            "Influence with endpoints trailed the window by 3.42 points. Its small gain on the annotated passages could not cover its 8.11-point loss on rival passages.",
        ),
        (
            "Shortening versus masking",
            "Silencing a word as a source of context should have the same effect as dropping its row. In single precision one decision differed in 43,008 comparisons.",
        ),
    )
    b.stop(y)
    b.foot(
        "rowan_agreement.csv   /   rowan_differences.csv   /   The half-length mixture comparison was primary"
    )


def distance(b):
    y = b.section(
        "passage_change",
        TOPIC + "03",
        "How far ahead can a derivative see?",
        "At half length we gradually reduce the importance of the words marked for removal. We leave all output positions available. The model’s answer score changes. Can the first derivative predict how much?",
    )
    y = b.heading(y, "Root mean square error in the smooth answer score")
    start = L + 107
    width = U - 159
    for i, level in enumerate(("0.02", "0.5", "8.0")):
        r = row("rowan_calibration", role="both", method="plus_effect", resolution=level)
        a, c = [float(r[k]) for k in ("rmse", "rms_zero")]
        h = y + 27 + i * 49
        b.label(L, h + 3, f"{level} log units", 9.6, BOLD, INK)
        b.line(start, h - 13, start, h + 13, GRAY, 0.9)
        for k, v in enumerate((a, c)):
            w = width * v / max(a, c)
            b.box(start, h - 11 + 13 * k, max(0.65, w), 9, TEAL if not k else MID)
            b.label(
                start + w + 5,
                h - 3 + 13 * k,
                f"{v:.5f}" if v < 0.01 else f"{v:.3f}",
                8.6,
                color=INK,
                limit=46,
            )
    b.box(L, y + 158, 12, 8, TEAL)
    b.label(L + 18, y + 165, "Derivative", 9.4, BOLD, TEAL)
    b.box(L + 103, y + 158, 12, 8, MID)
    b.label(L + 121, y + 165, "Assume no change", 9.4, BOLD, MID)
    y = b.note(
        y + 187,
        "Each pair has its own scale. Shorter is better. The rows use the same positions picked with influence and endpoint probabilities. A log weight reduction of 8 leaves about one part in three thousand before normalization.",
    )
    y = b.heading(y + 14, "Accurate locally, misleading at large changes")
    y = b.par(
        y,
        "At 0.02 log units the correlation of the prediction with the observed change was 0.99993. At 0.5 it was 0.96139. At 8 it fell to 0.40007. For a reduction that large, simply predicting that the score will stay the same gave less than half the root mean square error.",
    )
    y = b.callout(
        y + 12,
        "What this permits us to claim",
        "The derivative carries useful information about nearby changes. It can help rank which words to protect. Predicting a large deletion by multiplying the initial slope by the size of that deletion can be worse than ignoring the slope.",
        warm=True,
    )
    b.stop(y)
    b.foot("rowan_calibration.csv   /   Selection fixed at half of each passage")


def prices(b):
    y = b.section(
        "passage_cost",
        TOPIC + "04",
        "How much work should each word get?",
        "Suppose a word can be dropped, processed for six layers to inform its neighbors, or taken all the way to twelve so it can also start or end the answer. Count each group of six layers as one unit.",
        2,
    )
    y = b.heading(y, "The best use of one unit can disappear at two")
    table = [
        ["Position", "First six", "Next six", "Both groups"],
        ["Word A", "3", "0", "3"],
        ["Word B", "1", "6", "7"],
    ]
    y = b.table(y, [U - 282, 88, 88, 106], table, height=23, emph=(2,))
    y = b.note(
        y + 14,
        "Illustrative gains. With one unit, choose A for a value of three. With two, choose B twice for seven. Buying one group at each word would give just four.",
    )
    y = b.heading(y + 16, "A price reveals most of the best choices")
    y = b.par(
        y,
        "Give each word the depth with the highest predicted gain after subtracting the price of its work. Lower that price. At some thresholds a word wants two extra groups at once. Skipping an integer budget leaves a small repair to do.",
    )
    y = b.par(
        y + 5,
        "In this example B moves straight from zero groups to two when the price drops below 3.5. Word A only joins below three. At the skipped budget we can change one of the decisions. For more levels the proof bounds the size of the necessary repair in terms of the number of groups alone.",
    )
    y = b.callout(
        y + 10,
        "Two kinds of nesting",
        "The user can keep an earlier quotation visible at every zoom level. The computation that selects it need not grow by adding a few more operations to the last run. One fixed ordering can miss the best use of the next unit.",
    )
    b.stop(y)
    b.foot(
        "OAK.md   /   THEORY §§866 to 870   /   A finite allocation problem with additive scores"
    )


def limits(b):
    y = b.section(
        "passage_scale",
        TOPIC + "05",
        "All budgets in one calculation",
        "An ordinary dynamic program updates a table over every possible total cost after each word. With a fixed number of layer groups, sorting changes of price and repairing the missed budgets can be much faster.",
        2,
    )
    y = b.heading(y, "Time in milliseconds for the whole curve")
    table = [["Positions", "Groups", "Runs", "Two groups", "General", "Ordinary"]]
    for n, g in (
        (128, 2),
        (1024, 2),
        (4096, 2),
        (4096, 3),
        (4096, 4),
        (65536, 2),
        (65536, 4),
        (1048576, 2),
        (8388608, 2),
    ):
        v = []
        for mode in ("two", "general", "direct"):
            if (
                (mode == "two" and g != 2)
                or (mode == "direct" and n > 4096)
                or (mode == "general" and n > 65536)
            ):
                v.append("-")
                continue
            t = row("oak_time", n=str(n), b=str(g), method=mode)
            runs = t["runs"]
            ms = float(t["median_ms"])
            v.append(f"{ms:,.4f}" if ms < 1 else f"{ms:,.2f}")
        table.append([f"{n:,}", str(g), runs, *v])
    y = b.table(y, [U - 382, 70, 53, 95, 82, 82], table, height=21, emph=(3, 9))
    y = b.note(
        y + 13,
        "Median elapsed times for simulated integer scores on one CPU thread. Dashes mark omitted calculations. The two largest sizes had no independent dynamic program. The numbers include sorting and constructing the output.",
    )
    y = b.heading(y + 13, "What was checked independently?")
    y = b.par(
        y,
        "Every optimum agreed across 148,230 budgets in 8,645 test cases, including ties, negative gains and up to sixteen groups. The specialist also passed 19,440 checks of the individual schedules. At 4,096 positions with two groups the specialist was 172 times as fast as the ordinary calculation.",
    )
    y = b.callout(
        y + 10,
        "Where the time still goes",
        "At the largest size the specialist computed 16,777,217 optimum values in 1.10 seconds. It had all the scores in advance. Predicting their values and executing a schedule are separate costs, and word interactions can violate additivity.",
    )
    b.stop(y)
    b.foot("oak_agreement.csv   /   oak_time.csv   /   Repeated fingerprints checked on every size")
