"""What an online guarantee costs when the last answer can change the decision."""

from .layout import BOLD, INK, LINE, MID, MONO, PAPER, RUST, SKY, TEAL, L, R, U, rows

TOPIC = "AH   /   Checking early answers      "


def arrival(b):
    y = b.section(
        "arrival_rule",
        TOPIC + "01",
        "What is a verification worth?",
        "A reader can stop after any of eight inspections. It must reply before the next question. A private random check can catch an error now, but catching one can also make later answers more expensive.",
        2,
    )
    y = b.heading(y, "A promise that survives a change of topic")
    y = b.par(
        y,
        "An early answer names the most promising passage read so far. We want no more than one in a hundred delivered addresses to differ from exhaustive reading, with at least 95% confidence per stream. Even the next question may depend on past results. The latest full and proposed answers must be fixed before drawing the check.",
    )
    y = b.callout(
        y + 4,
        "An example with 1,552 questions",
        "Check each offer with probability 17.08%, using complete answers for everyone after the first discovery. A breach requires sixteen successive mistaken offers to escape. The chance of that is below 5%. Our general rule permits several discoveries and verifies the rates with integers.",
    )
    y = b.heading(y + 27, "How much could we save on the remaining questions?")
    y = b.par(
        y,
        "The value equation estimates how much an earlier shutdown would cost. It compares today’s expected saving against the chance of a discovery times its future cost. From 68,997 training thresholds we needed just 58 to describe the best tradeoffs.",
    )
    y = b.table(
        y + 3,
        [U - 292, 91, 92, 109],
        [
            ["Expected reads", "First four", "All six", "Needs a survey"],
            ["Exhaustive", "8.00", "8.00", "No"],
            ["Fixed threshold", "4.86", "5.66", "No"],
            ["Value equation", "4.72", "5.10", "No"],
            ["Check a sample first", "4.25", "5.13", "Yes"],
        ],
        emph=(3,),
        height=23,
    )
    y = b.note(
        y + 14,
        "The same 5,527 and 30,291 requests from four and six collections respectively. Expected costs use the saved passage replies. The full model supplies the comparison answer. Timings for new decisions are excluded.",
    )
    y = b.two(
        y + 15,
        (
            "What resolution changed",
            "Eight numerical steps per arrival changed 21 potential exit depths across eight streams. It barely changed the total work.",
        ),
        (
            "What resolution missed",
            "On the six sets, disagreements averaged 0.47%. Among the 1,576 questions with a late winner they reached 5.85%.",
        ),
    )
    b.stop(y)
    b.foot("SENTRY.md   /   sentry_stream.csv   /   THEORY.md §§596 to 602   /   Costs in replay")


def hidden(b):
    y = b.section(
        "hidden_group",
        TOPIC + "02",
        "A limit for a group we cannot see",
        "Stopping after four inspections can hide the fact that the eventual winner comes later. Can we protect everyone in this group, including those we never identify?",
        2,
    )
    y = b.heading(y, "Require both promises on a stream with 95% confidence")
    y = b.par(
        y,
        "Keep the one percent overall limit at the end. At every earlier point and at the end, require that no more than five percent of late cases so far have received a different address. One coin can pay for both checks. Use the higher probability and record which rules asked for the check.",
    )
    y = b.heading(y + 11, "What did protecting late cases cost?")
    y = b.table(
        y,
        [U - 247, 75, 79, 93],
        [
            ["Rule on all six sets", "Reads", "All errors", "Late errors"],
            ["Overall limit only", "5.099", "0.468%", "5.850%"],
            ["Also protect late, stop after two", "7.841", "0.016%", "0.230%"],
            ["Resume after further checks", "7.523", "0.086%", "1.024%"],
            ["Also restrict risky offers", "7.340", "0.063%", "0.896%"],
            ["Read everything", "8.000", "0%", "0%"],
        ],
        height=23,
        emph=(2, 4),
        pt=9.35,
    )
    y = b.note(
        y + 14,
        "Expected differences from the full reader over 30,291 requests and the 1,576 late winners. The extra restriction allowed at most 5% wrong offers among 795 late training questions. Results on familiar transfer sets.",
    )
    y = b.heading(y + 15, "Why a reader might resume")
    y = b.par(
        y,
        "After checking 19 late cases, one more late question answered incorrectly would put us at one in twenty. Every 19 additional verified cases allow for one more possible miss. A proof using a product of gains and losses controls errors the reader cannot see. The service only has to count the completed late cases and the detected mistakes.",
    )
    y = b.callout(
        y + 8,
        "Bigger queues gave us more chances",
        "On SearchQA the reader could resume about twelve times on average. On the first four collections together it could resume only once. There the restart rule increased work from 7.525 to 7.702 reads. Agreement with the full reader was easier to improve than answer quality.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "SHIELD.md   /   RESUME.md   /   shield_stream.csv   /   resume_stream.csv   /   THEORY.md §§603 to 609"
    )


def unknown(b):
    y = b.section(
        "last_unseen",
        TOPIC + "03",
        "The cost of an unseen last passage",
        "Suppose the last passage could win without changing a single thing the reader saw earlier. Under both promises, the first four collections require nearly six inspections even with free choice of when to stop.",
        2,
    )
    y = b.heading(y, "A change the reader could never detect")
    y = b.par(
        y,
        "Imagine a queue whose winners are all first. Change just one last score to make it win. Anyone skipping that check would miss the only late case. To keep the promise on every possible queue, the reader must buy the last score at least 95% of the time on each original request. Even if it buys only one check otherwise, the average is at least 7.65.",
    )
    y = b.heading(y + 11, "How much work is unavoidable on the actual queues?")
    v = [x for x in rows("curtain_stream") if x["percent"] == "5"]
    x0 = L + 178
    x1 = R - 6
    top = y + 32
    for j in (0, 2, 4, 6, 8):
        x = x0 + (x1 - x0) * j / 8
        b.line(x, top - 5, x, top + 140, RUST if j == 4 else LINE, 0.7)
        b.label(
            x,
            top - 12,
            "4 target" if j == 4 else str(j),
            8.65,
            MONO,
            RUST if j == 4 else MID,
            "center",
        )
    for j, (tag, rule, contract) in enumerate(
        (
            ("Overall limit only", "free", "overall"),
            ("Both limits at the end", "free", "final"),
            ("Late at every prefix", "free", "prefix"),
            ("Also keep earliest offers", "menu", "prefix"),
        )
    ):
        data = [x for x in v if x["rule"] == rule and x["contract"] == contract]
        yy = top + j * 36 + 11
        b.label(L, yy + 3, tag, 9.3, BOLD if j == 2 else MONO, INK, limit=174)
        for i, k in enumerate((4, 6)):
            z = sum(float(x["total"]) for x in data[:k]) / sum(int(x["n"]) for x in data[:k])
            xx = x0 + (x1 - x0) * z / 8
            col = (TEAL, SKY)[i]
            cy = yy - 7 + i * 14
            b.line(x0, cy, xx, cy, col, 4.2)
            b.box(xx + 3, cy - 5, 24, 10, PAPER)
            b.label(xx + 5, cy + 3, f"{z:.2f}", 8.35, MONO, col)
    for j, (t, c) in enumerate((("First four collections", TEAL), ("All six collections", SKY))):
        x = L + 90 + j * 184
        b.line(x, top + 157, x + 18, top + 157, c, 4)
        b.label(x + 26, top + 160, t, 9.2, BOLD, c)
    y = b.note(
        top + 184,
        "Lower bounds on mean reads, using the same purchase order and the actual late counts in each stream. A bound below four leaves the twofold goal open. It does not show that the goal is attainable.",
    )
    y = b.callout(
        y + 9,
        "Where the design can still change",
        "Count every subset whose simultaneous early exits could hide enough errors to break the promise. This limits how many readings we can skip. A source index that rules out a hidden winner, a different purchase order or a different service promise would change the argument.",
    )
    b.stop(y)
    b.foot("CURTAIN.md   /   curtain_stream.csv   /   216 comparisons   /   THEORY.md §§610 to 612")
