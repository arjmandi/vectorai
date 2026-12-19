"""Follow the query from a raw string to a collection of purchased replies."""

from .layout import BOLD, INK, MID, RUST, SANS, TEAL, L, U, row

TOPIC = "BI   /   Finding and reading a passage     "


def prepare(b):
    y = b.section(
        "input_order",
        TOPIC + "01",
        "Faster search with the same scores",
        "Preparing 2,048 questions fell from 3.19 seconds to 1.89. The faster schedule changed 1,365 of the 24,766 word scores. Preserving the original projection batches let us keep both speed and exact scores.",
    )
    y = b.heading(y, "One sequence, two ways to divide it")
    for j, (label, sizes, color) in enumerate(
        (
            ("Question groups", (119, 58, 98, 52, 59), RUST),
            ("Projection groups", (156, 156, 74), TEAL),
        )
    ):
        y0 = y + 13 + j * 35
        b.label(L, y0, label, 9.45, BOLD, INK)
        x = L + 115
        for n in sizes:
            b.box(x, y0 - 13, n - 3, 20, color, r=2)
            x += n
    y = b.note(
        y + 77,
        "Schematic. The encoder takes 128 requests at a time. A queue collects word states for projection in groups of 4,096 rows, even when a group ends inside one question.",
    )
    y = b.heading(y + 12, "Preparation from question strings with the index ready")
    data = [["Schedule", "2,048 questions", "2,053 other questions", "Second range"]]
    for k, label in (
        ("serial", "Serial"),
        ("parallel", "Four workers"),
        ("stream5", "Overlap, five workers"),
    ):
        a = row("cypress_choice", method=k)
        q = row("cypress_transfer", method=k)
        data.append(
            [
                label,
                f"{float(a['seconds']):.3f}",
                f"{float(q['seconds']):.3f}",
                f"{float(q['min']):.3f} to {float(q['max']):.3f}",
            ]
        )
    y = b.table(y, [U - 337, 99, 131, 107], data, height=25, emph=(3,))
    y = b.note(
        y + 13,
        "Median elapsed seconds from three warm runs. The first collection selected the schedule. On the second all 14,215,658 values matched the serial calculation in every run.",
    )
    y = b.par(
        y + 10,
        "The original mathematical product was unchanged by batching. Switching matrix shapes could still change the order of finite-precision arithmetic. A later threshold can turn a small change into a new purchase.",
    )
    y = b.callout(
        y + 10,
        "Which part of the task got faster?",
        "Finding candidates and scoring their neighborhoods is faster. We must still decide which words to retain, pay for the joint reads and deliver the answers. Every policy can share the faster code.",
    )
    b.stop(y)
    b.foot("FIR.md   /   CYPRESS.md   /   cypress_choice.csv   /   cypress_transfer.csv")


def charges(b):
    y = b.section(
        "input_costs",
        TOPIC + "02",
        "The work left inside eight candidates",
        "Let the search engine choose the eight candidates for each of 2,048 questions. To study the effect of replacing a reader, pay for all 16,384 pairs with each of eleven settings.",
    )
    y = b.heading(y, "What changes when only the passage gets shorter?")
    data = [["Reader", "Updates", "Padded", "Seconds", "Agree"]]
    labels = (
        "Original full",
        "Adapted full",
        "Influence, 1/8",
        "Influence, 1/4",
        "Influence, 1/2",
        "Attention, 1/4",
        "Attention, 1/2",
        "Window, 1/4",
        "Window, 1/2",
        "Equal depth, 1/4",
        "Equal depth, 1/2",
    )
    for j, name in enumerate(labels):
        r = row("yew_check_readers", index=j)
        data.append(
            [
                name,
                *[f"{float(r[k]) / 1e6:.2f}" for k in ("token_layers", "padded_layers")],
                f"{float(r['elapsed']):.2f}",
                f"{int(r['same']):,}",
            ]
        )
    y = b.table(y, [U - 325, 80, 74, 87, 84], data, height=21, emph=(1, 4, 8))
    y = b.note(
        y + 13,
        "Updates count millions of positions across layers, including questions and special symbols. Agree counts the same endpoints as the original reader on each pair, including irrelevant passages.",
    )
    y = b.heading(y + 13, "What the seconds measure")
    y = b.par(
        y,
        "Each recorded pass includes planning, the joint model and collecting its outputs. Producing the input field on all eight candidates needed another 2.33 seconds. This single execution writes diagnostic data and does not serve the final quotations.",
    )
    y = b.callout(
        y + 10,
        "The decision that follows",
        "At equal unpadded update counts a single window was cheaper to batch. Predicted influence agreed more often with the original reader. Either can change the next purchase in a selective queue.",
    )
    b.stop(y)
    b.foot("YEW.md   /   yew_check_readers.csv   /   Measured with a fixed set of eight addresses")


def complete(b):
    y = b.section(
        "input_holes",
        TOPIC + "03",
        "Can the field fill in the missing scores?",
        "A small forecast supplies a score at every position. The shortened reader corrects it at the words that stay. A heat equation can extend the observed corrections through the missing words.",
    )
    y = b.heading(y, "What differed on the 16,384 passage reads?")
    data = (
        ("Same endpoints", 8523, TEAL),
        ("Missing endpoint", 1542, RUST),
        ("Changed with both available", 6319, MID),
    )
    x = L
    for _label, k, c in data:
        w = U * k / 16384
        b.box(x, y, w - 1, 24, c)
        x += w
    for j, (label, k, c) in enumerate(data):
        b.dot(L + 5, y + 46 + 19 * j, 3, c)
        b.label(L + 17, y + 49 + 19 * j, label, 9.8, SANS, INK)
        b.label(
            L + U - 6,
            y + 49 + 19 * j,
            f"{k:,}    /    {100 * k / 16384:.1f}%",
            9.7,
            BOLD,
            c,
            "right",
        )
    y = b.par(
        y + 112,
        "Both endpoints were still available in 80.4% of disagreements. Recovering a missing score alone leaves most of the changed context untouched.",
    )
    y = b.heading(y + 9, "Two different ways to measure the reconstruction")
    rows = [
        ["Quarter reader", "Answer F1", "Probability error", "Agree"],
        ["Retained scores", "82.995", "0.37870", "8,523"],
        ["Mean correction", "82.995", "0.36039", "8,522"],
        ["Nearest retained word", "82.829", "0.38621", "8,319"],
        ["Selected heat equation", "83.006", "0.36914", "8,513"],
        ["Original full input", "86.146", "0", "16,384"],
    ]
    y = b.table(y, [U - 291, 86, 125, 80], rows, emph=(4,), height=23)
    y = b.note(
        y + 13,
        "Probability error is mean total variation from the full model's start and end distributions. Lower is better. Answer F1 compares one chosen answer per question against the human references.",
    )
    y = b.callout(
        y + 12,
        "The numerical improvement barely reached the answer",
        "The heat equation gained 0.011 points of F1, with a paired interval of -0.081 to +0.098. It restored two missing spans and lost twelve that previously agreed with the original reader.",
        warm=True,
    )
    b.stop(y)
    b.foot("ASH.md   /   THEORY §§874 to 876   /   ash_summary.csv   /   ash_differences.csv")


def choice(b):
    y = b.section(
        "input_select",
        TOPIC + "04",
        "How much can we spend on each read?",
        "Keep the earlier queue's rule for buying passages. Before each purchase decide how many positions need updates. The new policy estimates whether a legal answer and enough context will survive.",
    )
    y = b.heading(y, "The four quality tests on the second queue")
    data = [["Reader", "Cost", "F1", "Source", "Low R", "Low L"]]
    for label, k in (
        ("Eight original", "eight"),
        ("One fixed", "one"),
        ("Selective", "selective"),
        ("Original queue", "fixed0"),
        ("Adapted full", "fixed1"),
        ("Fixed half", "fixed4"),
        ("Legal pair + influence", "legal_all_0.5_0.3"),
        ("Attention", "attention_heat_0_0.01"),
        ("Separate endpoints", "separate_all_2_1"),
    ):
        r = row("pear_summary", stage="check", policy=k)
        data.append(
            [
                label,
                f"{float(r['fraction']):.3f}",
                *[f"{100 * float(r[z]):.2f}" for z in ("f1", "source", "late", "hard")],
            ]
        )
    y = b.table(y, [U - 321, 63, 61, 73, 62, 62], data, height=22, emph=(4, 7))
    y = b.note(
        y + 13,
        "Cost is the ratio of position updates to the original queue, excluding padding. Low R and Low L give answer F1 where the right source ranked fourth or worse by retrieval or the locator. The test allows a one-point loss in each column relative to eight original reads.",
    )
    y = b.heading(y + 14, "The same spending did not buy the same quality")
    y = b.par(
        y,
        "Of 795 options evaluated on the earlier queue, we selected one rule from each family. The legal pair with influence passed there at 65.42% of the original work. It spent 65.37% here but missed the overall answer target of 85.15. Its other three scores passed.",
    )
    y = b.callout(
        y + 10,
        "Why the comparison is fragile",
        "Only 27 questions fell into the low locator group. One answer can move its average by more than three points. A larger panel is needed before recommending a service on these results.",
        warm=True,
    )
    b.stop(y)
    b.foot("PEAR.md   /   pear_choice.csv   /   pear_summary.csv   /   2,048 development questions")
