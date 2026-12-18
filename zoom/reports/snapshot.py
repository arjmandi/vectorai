"""A short, standalone status report. Run from zoom with python -m reports.snapshot."""

from .layout import (
    BOLD,
    DARK,
    INK,
    MID,
    MONO,
    OUT,
    SANS,
    SER,
    SLATE,
    TEAL,
    Book,
    L,
    R,
    U,
    row,
)

TARGET = OUT.with_name("Vectorai-Checkpoint.pdf")


def start(b, key, title, lead):
    b.new(key, title, cover=True)
    b.label(L, 36, "VECTORAI", 10.1, BOLD, DARK, link="progress")
    b.label(L + 73, 36, "RESEARCH CHECKPOINT", 9.0, MONO, SLATE)
    b.label(R, 36, "18 DEC 2026", 9.0, MONO, TEAL, "right")
    b.line(L, 48, R, 48)
    b.label(L, 91, title, 26.0, SER, INK, limit=U)
    y = b.par(118, lead, pt=11.4, leading=16.7, color=MID)
    b.line(L, y + 3, R, y + 3)
    return y + 28


def end(b, sources, caption, dest):
    b.line(L, 778, R, 778)
    b.label(L, 794, sources, 8.15, SANS, SLATE, limit=U)
    b.label(L, 815, caption, 8.45, BOLD, TEAL, link=dest)
    b.label(R, 815, f"{b.p} / 2", 9.35, MONO, MID, "right")


def group(b, y, number, title, caption):
    b.label(L, y, number, 11.4, MONO, TEAL)
    b.label(L + 24, y, title, 13.3, BOLD, INK)
    b.label(R, y, caption, 8.45, MONO, SLATE, "right")
    return y + 23


def progress(b):
    y = start(
        b,
        "progress",
        "What changed in the latest tests?",
        "Longer excerpts include more of the right words. Does the answer improve too? We tested a small reader at three lengths on the same questions. All three goals remain open.",
    )
    y = group(b, y, "01", "Semantic zoom", "60 BOOKS   /   1,800 QUESTIONS")
    y = b.par(
        y, "Each view keeps every earlier word. Answer F1 measures word overlap with a reference."
    )
    data = [["Word limit", "Full phrases", "Answer F1", "Best rival F1", "Exact answers"]]
    chosen = "magnolia.integral_exact_100_0__coupled"
    for width in (48, 112, 224):
        r = row("freesia_summary", method=chosen, width=width)
        t = row("freesia_paired", subject=chosen, metric="f1", against="endpoints", level=width)
        data.append(
            [
                str(width),
                f"{int(r['support']):,}",
                f"{float(r['f1_pct']):.2f}",
                f"{float(t['rival']):.2f}",
                r["em"],
            ]
        )
    y = b.table(y - 5, [U - 405, 102, 91, 100, 112], data, height=21)
    y = b.par(
        y + 18,
        "F1 fell at least once on 625 questions. The mean was 15.09, trailing the best of 181 alternatives by 0.34 points [0.24, 0.70]. Using the answer key to choose among 1,761,705 nested paths would give 23.47. Allowing earlier words to disappear would give 24.37. Both are ceilings for these replies.",
        pt=10.05,
        leading=14.85,
    )
    y = group(b, y + 13, "02", "Cost of repeated inference", "3 COLLECTIONS   /   30,000 QUESTIONS")
    items = [["Reader", "Full reads each", "Total time", "Answer F1"]]
    for name, method in [
        ("All eight candidates", "eight"),
        ("Selective competitor", "selective"),
        ("Shared reading budget", "queue"),
    ]:
        d = row("queue_timed_summary", panel="pooled", method=method)
        items.append(
            [
                name,
                f"{float(d['reads']):.3f}",
                f"{float(d['total']):.2f} s",
                f"{100 * float(d['f1']):.2f}",
            ]
        )
    y = b.table(y - 6, [U - 285, 111, 88, 86], items, emph=(3,), height=21)
    y = b.par(
        y + 18,
        "The shared budget met all four one-point quality limits. To halve the fastest rival’s time, we have 83.40 seconds. After other work, 7.43 seconds buys 2,450 reads at the measured average price. Even perfect corrections need 4,558. We need better first answers or lower costs.",
        pt=10.05,
        leading=14.85,
    )
    y = group(b, y + 13, "03", "Adaptive computation", "PREPARED BOOKS")
    y = b.par(
        y,
        "On the same 60 books the planner found 2,701 complete quotations in 16.54 seconds. Three fixed reads gave 2,684 in 20.29 seconds. This is a 1.23× speedup with the index already available.",
        pt=10.05,
        leading=14.85,
    )
    y = b.callout(
        y + 6,
        "Why a later 1.67× result answers a different question",
        "That trial supplied two passages, including the correct one. The clock covered deciding which words to read and choosing the answer. Finding the passages and preparing their codes would add time.",
    )
    b.stop(y)
    end(
        b,
        "Exploratory   /   FREESIA, PEONY, QUEUE, RUE and CEDAR     ·     95% limits from 10,000 book resamples",
        "Next page    /    The equation and the faster reader",
        "design",
    )


def design(b):
    y = start(
        b,
        "design",
        "What does the equation add?",
        "One field describes how a particular question reads a book. Another describes how information moves when we change the visibility of words. Exact quotations still require the source text and its addresses.",
    )
    y = group(b, y, "01", "From the book to a field", "REPRESENTATION")
    y = b.par(
        y,
        "A question gives a direction for reading the stored keys. Attention weights describe which words receive emphasis. Their values carry the content. Two passages can have identical weights and different values, so the weights alone cannot recover the words.",
    )
    y = b.par(
        y + 4,
        "On two novels, we compressed one simulated global layer of keys and values by 34.8× and 46.7×. The learned field had 2.89% and 2.38% relative response error. Both storage ratios exclude the text and the rest of the model.",
    )
    y = group(b, y + 10, "02", "What can finer resolution recover?", "GUARANTEE")
    y = b.par(
        y,
        "Fix the selected passage and the derivatives of a particular attention response. Suppose each head keeps at least 0.01% of its attention outside the passage. Then 17 well-placed samples suffice to estimate the response at every later visibility within one millionth of its allowed scale. Sixteen cannot guarantee this accuracy.",
    )
    y = b.par(
        y + 4,
        "That guarantee covers the stated response. Predicting an answer also requires selecting the right evidence. On the 60 books, 376 of the 485 affordable short misses showed none of the required words at an eligible location.",
    )
    y = group(b, y + 11, "03", "Can the reader spend less?", "1,024 SUPPLIED PAIRS")
    y = b.par(
        y,
        "At a quarter of passage work, forecasting word influence raised F1 from 81.82 to 85.52, a gain of 3.70 points [2.44, 5.09]. Letting each departing word send its current key and value once lifted F1 to 86.91, up 1.39 [0.51, 2.32]. Both intervals use paired article resampling. The timed trial below allowed more words.",
    )
    data = [["Timed implementation", "Time", "Answer F1", "Right passage"]]
    for name, k in (
        ("Original, full", "original"),
        ("Adapted, full", "adapted"),
        ("Filter and regroup twice", "sort"),
    ):
        v = row("hemlock_summary", mode=k, stage="check")
        data.append(
            [
                name,
                f"{float(v['seconds']):.2f} s",
                f"{100 * float(v['f1']):.2f}",
                f"{float(v['source']):.2%}",
            ]
        )
    y = b.table(y + 1, [U - 267, 77, 85, 105], data, emph=(3,), height=21)
    y = b.callout(
        y + 13,
        "Why the measured speedup stopped at 1.67×",
        "Reading alone took 3.76 seconds. The target for the entire step was 3.47. Regrouping changed one delivered answer. F1 was 0.77 points below the original and 1.42 below the adapted full reader using unrounded scores.",
        warm=True,
    )
    b.stop(y)
    end(
        b,
        "Field resolution   /   JASMINE     ·     Word selection and timing   /   PINE, POPLAR and HEMLOCK",
        "Previous page    /    The three goals",
        "progress",
    )


def main():
    b = Book(TARGET)
    b.c.setTitle("Vectorai | What changed in the latest tests?")
    progress(b)
    design(b)
    b.finish()


if __name__ == "__main__":
    main()
