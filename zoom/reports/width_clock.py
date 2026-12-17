"""Elapsed time with fresh selection, arithmetic, movement and actual output decisions."""

from .layout import BOLD, MID, MONO, RUST, TEAL, L, R, U, row

TOPIC = "BO   /   Time the selected reader     "
ORDERS = (
    ("Full original", "original"),
    ("Full adapted", "adapted"),
    ("Full compact", "original_flat"),
    ("Same order", "same"),
    ("Same, compact", "same_flat"),
    ("Sort twice", "sort"),
    ("Sort twice, compact", "sort_flat"),
)


def result(name, stage="check"):
    return row("hemlock_summary", mode=name, stage=stage)


def trial(b):
    y = b.section(
        "paid_trial",
        TOPIC + "01",
        "Less arithmetic did not win the race",
        "Of the four schedules the one with the fewest operations took 4.22 seconds. The version chosen on the first development group used slightly more operations and finished in 4.16 seconds.",
    )
    y = b.heading(y, "Seven readers, each timed four times")
    data = [["Schedule", "Trillion", "First, s", "Second, s", "F1", "Source"]]
    for label, mode in ORDERS:
        r = result(mode)
        q = result(mode, "tune")
        data.append(
            [
                label,
                f"{float(r['mac']) / 1e12:.3f}",
                f"{float(q['seconds']):.3f}",
                f"{float(r['seconds']):.3f}",
                f"{100 * float(r['f1']):.2f}",
                f"{100 * float(r['source']):.2f}%",
            ]
        )
    y = b.table(y, [U - 356, 65, 66, 79, 64, 82], data, height=25, emph=(1, 6))
    y = b.note(
        y + 13,
        "Median elapsed times for 1,024 questions with two supplied passages on each group. The count in trillions of multiply-adds, F1 and correct source percentage refer to the second group. Widths are rounded to eight.",
    )
    y = b.heading(y + 12, "What had to be done again?")
    y = b.par(
        y,
        "Each filtered pass recomputed the forecast, diffused it, selected words, moved rows and decided both the paragraph and the interval to return. The full readers used the token IDs. Filtered readers also received existing question and passage codes.",
    )
    y = b.par(
        y + 10,
        "The original full model was fastest among the full readers in both groups. The selected schedule achieved 1.63× and 1.67× against it. Its times on the second group ranged from 4.10 to 4.20 seconds. The ranges of the three fastest schedules overlap.",
    )
    y = b.callout(
        y + 11,
        "What this measures",
        "This isolates the reader. A complete test would also have to find the passages, encode the original inputs and return the actual text for a new question.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "hemlock_summary.csv   /   hemlock_choice.csv   /   Medians after a warm-up on each method"
    )


def budget(b):
    y = b.section(
        "paid_timed",
        TOPIC + "02",
        "The reader alone exceeds the target",
        "Halving the fastest full time would allow 3.47 seconds for the entire computation. Just running the selected neural reader and moving its intermediate states took 3.76.",
    )
    y = b.heading(y, "Median times on the second development group")
    x = L + 123
    w = (U - 182) / 7.2
    for j, (label, s, color) in enumerate(
        (
            ("Full model", 6.94978, TEAL),
            ("Selected", 4.16162, TEAL),
            ("Reader alone", 3.76128, RUST),
            ("Half target", 3.47489, MID),
        )
    ):
        yy = y + j * 32 + 11
        b.label(L, yy + 4, label, 10.2, BOLD, color)
        b.line(x, yy, x + s * w, yy, color, 10)
        b.label(R, yy + 4, f"{s:.3f} s", 10, MONO, color, "right")
    y = b.note(
        y + 132,
        "The gap from reader alone to target is 0.286 seconds. With the rest of the system unchanged, the reader has to save about 0.687 seconds, or 18.3% of its measured time.",
    )
    y = b.heading(y + 11, "Costs of the selected schedule")
    r = result("sort")
    data = [["Operation", "Median time"]]
    for label, k in (
        ("Get the influence forecast", "field"),
        ("Select positions and order both halves", "plan"),
        ("First six layers, including input gathering", "head"),
        ("Join the batches at the cut", "join"),
        ("Final six layers, including state gathering", "tail"),
        ("Decode and choose a source", "finish"),
    ):
        data.append([label, f"{float(r[k]):.4f} s"])
    y = b.table(y, [U - 115, 115], data, height=21, emph=(3, 5))
    y = b.callout(
        y + 14,
        "Initial preparation still matters",
        "Loading the selector and preparing its inputs from existing features took 1.59 seconds. Charging this once to the measured batch would reduce the ratio to about 1.21×.",
    )
    b.stop(y)
    b.foot("hemlock_check_runs.csv   /   Separate medians need not sum to the median total")


def changed(b):
    y = b.section(
        "paid_replies",
        TOPIC + "03",
        "One returned answer changed",
        "The earlier field and the positions it selected were reproduced exactly on every pass. After reordering, many scores changed slightly, six pairs chose a different interval and one answer changed.",
    )
    y = b.heading(y, "Compared with each method's original predictions")
    data = [["Schedule", "All identical", "New span", "New source", "New reply"]]
    for label, name in ORDERS[2:]:
        r = result(name)
        data.append([label, *[f"{int(r[k]):,}" for k in ("exact", "span", "swapped", "reply")]])
    y = b.table(y, [U - 333, 90, 77, 88, 78], data, height=26, emph=(4,))
    y = b.note(
        y + 12,
        "The first two counts are over 2,048 passage pairs. The last two are over 1,024 questions. The reference for the filtered reader already uses the same positions and messages. Half precision can change scores as a batch changes shape.",
    )
    y = b.heading(y + 12, "How to judge a loss of less than one point")
    y = b.par(
        y,
        "Against the original full reader, answer F1 declined by 0.77 points and source selection improved by 0.39. Both observations are inside the agreed tolerance. Resampling the 48 articles gave an F1 interval from -2.04 to +0.68. A loss larger than one point remains plausible.",
    )
    y = b.par(
        y + 10,
        "The adapted full reader gives a stronger quality comparison. At practically the same full time it scored 89.85. The loss of 1.42 points against that model had a paired interval of -2.21 to -0.64.",
    )
    y = b.callout(
        y + 13,
        "Which change would settle the next question?",
        "Reduce the number of neural updates enough to save the remaining time. Hold the full adapted reader in the comparison and measure both source decisions and the words people receive.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "hemlock_paired.csv   /   hemlock_articles.csv   /   10,000 resamples of the same development articles"
    )
