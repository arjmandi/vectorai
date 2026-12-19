"""The response gradient, its observable information and a precision certificate."""

from .layout import (
    BOLD,
    INK,
    LINE,
    MIST,
    MONO,
    PALE,
    SANS,
    SKY,
    SLATE,
    TEAL,
    WHITE,
    L,
    R,
    U,
    row,
)

TOPIC = "W   /   Four sources      "


def surface(b):
    y = b.section(
        "surface",
        TOPIC + "01",
        "What does this field describe?",
        "Four known paragraphs give sixteen ways to ask the same question. A, B, C and D are in book order. Each cell below is the measured answer quality when we include the paragraphs indicated by its row and column.",
        0,
    )
    y = b.heading(y, "One real question, sixteen independent calls")
    x = L + 46
    order = (0, 1, 3, 2)
    for j, k in enumerate(("None", "C", "CD", "D")):
        b.label(x + j * 51 + 25, y + 3, k, 9.3, BOLD, INK, "center")
    for i, k in enumerate(("None", "A", "AB", "B")):
        b.label(x - 9, y + 33 + i * 39, k, 9.3, BOLD, INK, "right")
        for j, w in enumerate(order):
            s = order[i] + 4 * w
            r = row("cube_pilot_responses", item=1600003, mask=s)
            f = 100 * float(r["f1"])
            left, top = x + j * 51, y + 12 + i * 39
            color = TEAL if s == 6 else SKY if s == 15 else MIST if f > 35 else PALE
            b.box(left, top, 49, 37, color)
            b.label(
                left + 24.5,
                top + 22,
                f"{f:.1f}",
                10.6,
                MONO,
                WHITE if s in (6, 15) else INK,
                "center",
            )
    start = x + 224
    b.label(start, y + 15, "Does D help both answers?", 10.7, BOLD, INK)
    b.par(
        y + 37,
        "With B and C the reader scored 51.9. Adding D lowered the score to 38.1. With A and C the same addition helped, raising 44.4 to 47.6.",
        start,
        R - start,
        10.05,
        14.4,
    )
    b.par(
        y + 126,
        "The effect of a passage depends on what is already visible.",
        start,
        R - start,
        10.05,
        14.4,
        color=TEAL,
        font=BOLD,
    )
    y = b.note(
        y + 185,
        "One of two development questions. The score is word overlap F1 on a 0 to 100 scale. The best observed pair used 671 input tokens. The full answer, in blue, used 1,412. This example illustrates a mechanism. It cannot measure average savings.",
    )
    y = b.heading(y + 12, "How do the sixteen values give a differential equation?")
    y = b.par(
        y,
        "Imagine four controls. Each says how often its passage should appear, independently of the others. The expected quality is a polynomial in these probabilities. The derivative for B averages the change from adding B to every possible background of A, C and D.",
    )
    y = b.par(
        y + 6,
        "On a path through these controls, multiply each derivative by the speed of its control and add the four terms. This is the rate of change of quality. Integrate from the empty prompt, whose score here is 10.0. Exact gradients recover the score on every screen.",
    )
    y = b.callout(
        y + 6,
        "Where a second model enters",
        "At a new question, a learned reader predicts changes before seeing the corresponding answers. Projecting 32 changes onto a consistent gradient settles disagreements between paths. It cannot tell us whether the changes were accurately predicted.",
    )
    b.stop(y)
    b.foot(
        "evidence/CUBE-PILOT.md   /   cube_pilot_responses.csv   /   Item 1600003   /   THEORY.md §§471 to 474"
    )


def hidden(b):
    y = b.section(
        "blind_direction",
        TOPIC + "02",
        "Which detail stays hidden forever?",
        "Move all four controls by the same amount. Even a perfect gradient at every depth misses two kinds of interaction. Move just one measurement away from that line and four gradient observations can recover the entire table.",
        0,
    )
    y = b.heading(y, "An exact example of an invisible change")
    y = b.par(
        y,
        "Add a small multiple of (A - B)(C - D) to the expected quality. When A, B, C and D are equal the extra value vanishes, and so do all four derivatives. But a screen showing A and C receives a different score. The empty screen is unchanged.",
    )
    y = b.heading(y + 15, "A four-stop path that never reduces visibility")
    xx = [L + 172 + i * 80 for i in range(4)]
    for i, caption in enumerate(("A", "B", "C", "D")):
        b.label(xx[i], y, caption, 9.2, BOLD, INK, "center")
    for k, (label, pt) in enumerate(
        (
            ("1    All off", (0, 0, 0, 0)),
            ("2    Raise three", (0, 0.5, 0.5, 0.5)),
            ("3    Bring A to one", (1, 0.5, 0.5, 0.5)),
            ("4    All on", (1, 1, 1, 1)),
        )
    ):
        sy = y + 23 + k * 24
        b.label(L, sy, label, 9.6, SANS, INK)
        for x, t in zip(xx, pt, strict=True):
            b.line(x - 25, sy - 3, x + 25, sy - 3, LINE, 2.4)
            b.dot(x - 25 + 50 * t, sy - 3, 4.35, TEAL if t else SLATE)
    y = b.note(
        y + 119,
        "Each dot sets a passage's inclusion probability to zero, one half or one. At each stop we obtain four exact partial derivatives. We also need the quality score of the empty prompt.",
    )
    y = b.heading(y + 12, "What if the reported gradients contain small errors?")
    table = [["Measurement design", "Sites", "Components", "Rank", "Multiplier"]]
    for key, label in (
        ("d4", "All four move together"),
        ("ordered", "Path shown above"),
        ("grid", "Four free grid sites"),
        ("corners", "Five on or off settings"),
    ):
        r = row("probes_designs", design=key)
        table.append(
            [label, r["sites"], r["components"], r["rank"], r["radius_exact"] or "Unbounded"]
        )
    y = b.table(y, [U - 289, 52, 101, 47, 89], table, height=22, emph=(2, 4), pt=9.0)
    y = b.note(
        y + 14,
        "The multiplier gives the smallest worst-case amplification of a bounded component error, assuming an exact empty score. Four gradients already supply 16 numbers. Measuring them cheaply is a separate problem.",
    )
    b.stop(y)
    b.foot("evidence/PROBES.md   /   probes_designs.csv   /   THEORY.md §§485 to 488")


def certificate(b):
    y = b.section(
        "bit_guard",
        TOPIC + "03",
        "Which hidden bits matter to a choice?",
        "A model predicts 32 changes, one for adding each of four passages to each possible background. Suppose the last few bits are still hidden. We can test whether any completion of those bits could change the best purchase.",
        2,
    )
    y = b.heading(y, "A change in a single score can move many comparisons")
    y = b.par(
        y,
        "Fit the closest consistent gradient in squared error and solve for the screen values. For errors of at most 0.01 in each predicted change, the following limits are sharp. Scores use the 0 to 1 scale here.",
    )
    y = b.table(
        y + 5,
        [U - 262, 92, 77, 93],
        [
            ["Two screens", "Bit flips", "Factor", "Worst shift"],
            ["A and AB", "1", "2.5", "0.025"],
            ["A and B", "2", "3", "0.030"],
            ["A and BC", "3", "3.625", "0.03625"],
            ["A and BCD", "4", "4", "0.040"],
        ],
        height=24,
        emph=(1, 4),
    )
    y = b.note(
        y + 15,
        "Bit flips here count changes in which passages are shown. A factor of 2.5 means that solving for the nearest consistent scores can amplify component error even in a comparison of neighboring screens.",
    )
    y = b.heading(y + 13, "An exact check for a whole batch of questions")
    y = b.par(
        y,
        "First choose one screen per question to maximize total predicted quality within a token allowance. For every other screen, compute the largest improvement it could have over the selected screen given the missing bits. One shared gradient enters both scores, so some uncertainty cancels.",
    )
    y = b.par(
        y + 6,
        "Run the same optimizer once more, using these possible improvements. If the choice stays the same, even on ties, no completion can change it. If a competitor wins, the corresponding endpoint values exhibit a conflict. Refine the disputed questions and test again.",
    )
    y = b.callout(
        y + 8,
        "What the guarantee covers",
        "It protects a decision under the learned forecast and the current allowance. It gives no protection against a wrong forecast. If only one decision is needed, a sender with all the bits and the same prices can instead transmit four bits per question.",
    )
    b.label(
        L,
        y + 22,
        "Related cube projection result     >",
        9.05,
        BOLD,
        TEAL,
        link="https://arxiv.org/pdf/2305.12582#page=23",
    )
    b.label(
        R,
        y + 22,
        "Interval optimality     >",
        9.05,
        BOLD,
        TEAL,
        "right",
        link="https://ki.pwr.edu.pl/zielinski/publications/papers/ejor5.pdf",
    )
    b.stop(y + 25)
    b.foot("CUBE-PRECISION.md   /   src/cube_precision.py   /   THEORY.md §§493 and 494")
