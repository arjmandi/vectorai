"""A short, standalone status report. Run from zoom with python -m reports.snapshot."""

from .layout import (
    BOLD,
    DARK,
    GRAY,
    INK,
    MID,
    MONO,
    OUT,
    RUST,
    SANS,
    SER,
    SKY,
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
    b.label(R, 36, "17 DEC 2026", 9.0, MONO, TEAL, "right")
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
        "What can the reader do today?",
        "We can turn a book into a searchable record, open several relevant passages together "
        "and expand them without losing the first quotation. The hardest part is finding the "
        "last piece of evidence that could change the answer.",
    )
    y = group(b, y, "01", "Semantic zoom", "60 BOOKS   /   1,800 QUESTIONS")
    y = b.par(y, "How often was the complete supporting phrase visible as the reader zoomed in?")
    evidence = row("guten_test_outcomes", method="plan_mix_wide")
    for title, key, color in [
        ("48 words", "short", SLATE),
        ("112 words", "mid", SKY),
        ("224 words", "long", TEAL),
    ]:
        n = int(evidence[key])
        v = n / 1800
        x = L + 92
        w = U - 218
        b.label(L, y + 6, title, 9.65, BOLD if color == TEAL else SANS, color)
        b.box(x, y - 3, w, 10.3, GRAY)
        b.box(x, y - 3, v * w, 10.3, color)
        b.label(R, y + 6, f"{n:,}    /    {v:.2%}", 10.05, BOLD, color, "right")
        y += 21
    y = b.par(
        y + 5,
        "Every earlier word remained visible. Planning all sizes together beat the selected fixed focus by 1.35 percentage points on average, with a 95% interval of +0.57 to +2.15. The target phrase was absent from the source on 299 requests. This test measures evidence recovery.",
        pt=10.05,
        leading=14.85,
    )
    y = group(b, y + 14, "02", "Cost of repeated inference", "3 COLLECTIONS   /   30,000 QUESTIONS")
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
    y = b.table(y - 6, [U - 285, 111, 88, 86], items, emph=(3,), height=22.5)
    y = b.par(
        y + 19,
        "The shared budget passed four quality checks and ran 4.61× as fast as checking eight passages. It tied the fastest qualifying competitor. Reaching the 2× goal requires 83.40 seconds including indexing. F1 measures answer word overlap.",
        pt=10.05,
        leading=14.85,
    )
    y = group(b, y + 15, "03", "Adaptive computation", "THE SAME 60 BOOKS")
    y = b.par(
        y,
        "A two-round reader used the first model response to decide which passages to read next. It found 2,725 complete phrases across 5,400 views in 27.82 seconds. The fastest qualifying fixed reader found 2,684 in 35.15 seconds. The exhaustive model took 221.43. The 1.26× lead over the fixed method fell to 1.002× after including book preparation.",
        pt=10.05,
        leading=14.85,
    )
    y = b.callout(
        y + 8,
        "An earlier vote improved accuracy on 29 new articles",
        "A vote at layer 28 answered 446 of 534 questions correctly, versus 431 for the full 36 layers. The gain was 2.81 points [0.56, 5.09]. Preparing and reading the articles took 459 seconds versus 592. A raw forecast at layer 28 took 458 seconds and got 431 right.",
    )
    b.stop(y)
    end(
        b,
        "Study 03   /   GutenQA   ·   Queue timing   ·   Adaptive inspection   ·   Article transfer",
        "Next page    /    The equation, the AI model and the remaining work",
        "design",
    )


def design(b):
    y = start(
        b,
        "design",
        "What does the equation add?",
        "The field can approximate how a model combines information or help decide what "
        "to read next. No one system has met all three goals. The strongest direct methods "
        "often match the result with less work.",
    )
    y = group(b, y, "01", "From a book to an equation", "REPRESENTATION")
    y = b.par(
        y,
        "The writer keeps words and their positions separately. An attention head assigns a "
        "weight to each word using the match between a question and a key. The weighted "
        "average of the values is a gradient of a scalar function with an extra input. "
        "The error was below 2.2 × 10⁻¹⁵.",
    )
    y = b.par(
        y + 5,
        "On two novels, we compressed one simulated global layer of keys and values by "
        "34.8× and 46.7×. The learned field had 2.89% and 2.38% relative response error. "
        "Those ratios exclude the text and the rest of the model. Reconstructing words "
        "exactly still required a reversible record.",
    )
    y = group(b, y + 13, "02", "Can AI draw the field?", "APPROXIMATION")
    y = b.par(
        y,
        "A diffusion model learned numerical arrows at requested locations. On 24 cases, "
        "its mean root error was 0.000422, versus 0.000470 for direct regression. Sampling "
        "2.51 billion velocities per method on the book task still left the nonlinear reader "
        "at 33 successful searches out of 72. A direct score found 43.",
    )
    y = b.par(
        y + 5,
        "On 86 complete stories, increasing the number of stored keys eightfold raised accuracy from 52.06% to 60.95%. The full model scored 68.43%. An adaptive reader preserved 1,547 of 1,552 full-model choices, saving just 2.64% of total time.",
    )
    y = b.callout(
        y + 6,
        "How much can a finer field tell us?",
        "On the 60 books, allowing starts at every word instead of every sixteenth recovered 146 phrases but lost 43. The predicted score could only improve. The truth can lie elsewhere. Checking just the change points gave the exact numerical result 40.85× faster than scanning.",
    )
    y = group(b, y + 25, "03", "What still blocks the three goals?", "RESEARCH PRIORITIES")
    for title, text in [
        (
            "Science",
            "Find the missing source. In a 1,366-question book trial, F1 rose "
            "5.73 points when expansion recovered the final missing paragraph.",
        ),
        (
            "Architecture",
            "Keep source positions and links. When all the evidence was already "
            "visible, F1 fell 3.60 points with extra text. These are averages.",
        ),
        (
            "Engineering",
            "Pay for writing, ranking, checking and generating each answer. "
            "Benchmark new questions separately from revisiting a saved view.",
        ),
    ]:
        b.label(L, y, title, 10.0, BOLD, RUST)
        y = b.par(y, text, L + 95, U - 95, 10.15, 14.6) + 6
    b.stop(y)
    end(
        b,
        "Study 02   /   Attention and scale   ·   Study 03   /   QuALITY, GutenQA and answer expansion",
        "Previous page    /    The three goals",
        "progress",
    )


def main():
    b = Book(TARGET)
    b.c.setTitle("Vectorai | What can the reader do today?")
    progress(b)
    design(b)
    b.finish()


if __name__ == "__main__":
    main()
