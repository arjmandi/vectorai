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
    b.label(R, 36, "16 DEC 2026", 9.0, MONO, TEAL, "right")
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
    y = group(b, y, "01", "Semantic zoom", "19 NOVELS   /   1,861 QUESTIONS")
    y = b.par(y, "How often did the reader show every required paragraph within 4,096 words?")
    for name, method, color in [
        ("One learned window", "share_nested", SLATE),
        ("Best window given the key", "ceiling_all", SKY),
        ("Linked excerpts", "separate", TEAL),
    ]:
        d = row("window_evidence", group="primary", limit=4096, method=method)
        v = float(d["complete"])
        x = L + 166
        w = U - 232
        b.label(L, y + 6, name, 9.65, BOLD if color == TEAL else SANS, color, limit=161)
        b.box(x, y - 3, w, 10.3, GRAY)
        b.box(x, y - 3, v * w, 10.3, color)
        b.label(R, y + 6, f"{v:.2%}", 10.35, BOLD, color, "right")
        y += 21
    y = b.par(
        y + 5,
        "Linked excerpts beat the best possible single window in all 19 books. The gain averaged "
        "21.02 points, with a 95% interval of 18.09 to 24.07. On questions requiring four sources, "
        "only 12.06% were complete. This measures evidence coverage. An answer can still be wrong.",
        pt=10.05,
        leading=14.85,
    )
    y = group(b, y + 14, "02", "Cost of repeated inference", "10,000 DISTINCT QUESTIONS")
    items = [["SQuAD collection search", "Passages read", "Total time", "Answer F1"]]
    for name, method in [
        ("Eight checks each", "full"),
        ("Two rounds with an audit", "once"),
        ("Neural priority with an audit", "network"),
    ]:
        d = row("survey_live_test", method=method)
        items.append(
            [
                name,
                f"{int(d['visits']):,}",
                f"{float(d['total']):.2f} s",
                f"{100 * float(d['f1']):.2f}",
            ]
        )
    y = b.table(y - 6, [U - 285, 111, 88, 86], items, emph=(3,), height=22.5)
    y = b.par(
        y + 19,
        "Including the index, retrieval and answering, the fastest run was 3.04× as fast as "
        "checking eight passages. Against a two-round alternative it saved 1.30 seconds, far "
        "short of 2×. These are batch times on one Apple device. F1 measures answer word overlap.",
        pt=10.05,
        leading=14.85,
    )
    y = group(b, y + 15, "03", "Adaptive computation", "12,576 MULTI-ARTICLE QUESTIONS")
    diff = row(
        "twowiki_apr_effects", group="component", method="joint", control="fixed", metric="em"
    )
    simple = row("twowiki_apr_score", method="risk")
    y = b.par(
        y,
        "A specialist checked 23,770 of 152,883 sentences. It returned the exact evidence "
        f"set on {float(diff['result']):.2%} of questions, versus {float(diff['base']):.2%} for "
        "the best mix of fixed plans with equal review volume. A simpler estimate of error "
        f"reached {float(simple['em']):.2%}. This test gave every reader ten candidate articles.",
        pt=10.05,
        leading=14.85,
    )
    y = b.callout(
        y + 8,
        "Where reuse paid off",
        "With 25 known question types, compact answers were 2.67× as fast as recomputation "
        "at three distinct questions per source. Across all 245,300 calls, they took 1.95 seconds "
        "versus 34.28 to recompute and 1.70 for a simple answer cache. Only 10,000 had labels.",
    )
    b.stop(y)
    end(
        b,
        "Study 03   /   NovelHopQA windows   ·   SQuAD survey   ·   2WikiMultihopQA April development   ·   Density test",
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
        "In a different test, the slope was the expected value of checking one more post. "
        "We integrated it to decide which posts justified the reading cost. On 10,901 forum "
        "queries, sampling the equation at just two points beat the trained approximation "
        "on time (0.151 vs 0.213 seconds) and mean absolute error (about 31× smaller).",
    )
    y = b.callout(
        y + 6,
        "A result we can prove",
        "An adaptive calculation chose the same 116,673 reviews in 0.337 seconds as an "
        "exact one in 0.784 seconds. A separate integer check verified all 223 batches. "
        "The proof covers which reviews the rule buys. A cheaper rule matched retrieval quality.",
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
        "Study 02   /   Attention and scale   ·   Study 03   /   Field prices, harmonic integration and answer expansion",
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
