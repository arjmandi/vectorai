"""The original question, an example and the limits of the field model."""

from .charts import direction, field_errors, quote
from .layout import (
    BOLD,
    DARK,
    INK,
    LINE,
    MID,
    MIST,
    MONO,
    RUST,
    SANS,
    SER,
    SLATE,
    TEAL,
    L,
    R,
    U,
    row,
)


def cover(b):
    b.new("cover", "How much of a book does an answer need?", cover=True)
    b.label(L, 49, "VECTORAI", 12, BOLD, TEAL)
    b.label(R, 49, "RESEARCH STUDY   /   03", 9.6, MONO, MID, "right")
    b.line(L, 64, R, 64)
    b.label(L, 130, "How much of a book", 41, SER, INK, limit=U)
    b.label(L, 181, "does an answer need?", 41, SER, INK, limit=U)
    b.par(
        224,
        "A test of semantic zoom, the cost of repeated inference, and how a reader can decide when to look again.",
        pt=13.1,
        leading=19.5,
        color=MID,
        width=U - 18,
    )
    direction(b, 286)
    b.note(
        571,
        "The highlighted solution starts at zero and crosses half height at t = log 2. "
        "Other curves start at different heights in the same field. A writer must first decide what this coordinate represents.",
    )
    b.label(L, 640, "Research finding", 10, BOLD, TEAL)
    b.par(
        671,
        "The clearest benefit is a reusable path from a short answer to its sources. Faster inference depends on what the strongest alternative already knows.",
        pt=16.1,
        leading=22.3,
        font=SER,
        color=INK,
    )
    b.line(L, 778, R, 778)
    b.label(L, 801, "December 2026", 9.8, SANS, SLATE)
    b.label(R, 801, "Open the findings  /  02", 10, BOLD, TEAL, "right", link="index")


def index(b):
    y = b.section(
        "index",
        "Decision brief",
        "What the tests support",
        "Keep the source recoverable. Learn where to look. Use an equation when it gives a useful guarantee or reduces real work. The three goals have different answers.",
        3,
    )
    for num, name, verdict, explanation, link in [
        (
            "01",
            "Semantic zoom",
            "Working source expansion",
            "On 60 books, expanding the view from 48 to 224 words raised complete evidence recovery from 37.50% to 62.56%. Every earlier word stayed visible. Showing several excerpts helped when the reader could pay for each jump.",
            "seek_outcome",
        ),
        (
            "02",
            "Drastically cheaper repeated inference",
            "Twofold target still open",
            "Answering 30,000 questions including setup took 166.98 seconds, versus 769.87 for eight checks each. The fastest qualifying competitor took 166.80 seconds. These readers are effectively tied.",
            "service_clock",
        ),
        (
            "03",
            "Adaptive computation",
            "A measured gain with limits",
            "Preparing a book and answering 30 questions took a quarter of the time with one-pass encoding compared with our earlier two-round service. On prepared books we found 33 more quotations than three fixed reads and saved only 0.60 seconds across 1,800 requests.",
            "once_live",
        ),
    ]:
        b.label(L, y + 3, num, 14, MONO, TEAL)
        b.label(L + 38, y + 3, name, 12.5, BOLD, INK, limit=U - 42, link=link)
        b.label(L + 38, y + 22, verdict, 10.45, BOLD, RUST if num == "02" else TEAL)
        y = b.par(y + 42, explanation, L + 38, U - 38, 10.05, 14.4) + 7
        b.line(L + 38, y, R, y)
        y += 25
    b.label(L, y, "Reading guide", 12.5, BOLD, INK)
    y += 18
    lines = [
        ("03", "A reader, a writer and a field", "opening"),
        ("07", "Summaries and source recovery", "summaries"),
        ("11", "Repeated inference and its cost", "service"),
        ("13", "Allocating a fixed budget", "allowance"),
        ("16", "The value of a reread", "belief"),
        ("19", "What to build first", "actions"),
        ("20", "Competing systems", "comparison"),
        ("22", "Guide to the experiments", "guide"),
    ]
    for i, (page, name, dest) in enumerate(lines):
        x = L + 260 * (i // 4)
        yy = y + (i % 4) * 22
        b.label(x, yy, page, 9, MONO, TEAL)
        b.label(x + 23, yy, name, 9.3, SANS, MID, limit=219, link=dest)
    b.label(
        L,
        y + 96,
        "Whole-story test     /     86 stories, 1,552 questions and all three goals    >",
        9.8,
        BOLD,
        TEAL,
        link="novel_question",
    )
    y = b.note(
        y + 115,
        "Passage search, answer extraction and summary generation have different costs and quality measures. Compare like outputs within the same run.",
    )
    b.stop(y)
    b.foot(
        "The decision criteria were written before the first scores. Later refinements are exploratory."
    )


def example(b):
    y = b.section(
        "opening",
        "01   /   Semantic zoom",
        "What happened to the wine?",
        "Alice cannot see any wine. Did she overlook a bottle? A reader should be able to open the exchange around that observation and keep the original words.",
        0,
    )
    y = quote(b, y)
    y = b.note(
        y + 4,
        "Lewis Carroll, Alice’s Adventures in Wonderland, chapter 7. Positions are sentence addresses in the normalized edition. These are source words, including dialogue punctuation.",
    )
    y = b.heading(
        y + 20,
        "What the reader did",
        "A search first locates the exchange. The writer attaches a release value to each sentence. The first two sentences in the ranking occupy positions 627 and 628. They cost 21 words in total.",
    )
    y = b.par(
        y + 3,
        "At 39 words the surrounding offer and reply fit as well. The same addresses remain highlighted. New text may come before or after them in source order. The reply resolves the ambiguity. The March Hare offered something he knew was absent.",
    )
    y = b.two(
        y + 21,
        (
            "Already paid for",
            "Reopening this fixed search needs only the stored record. The example contains 136 addresses and takes 7,704 bytes, including text and metadata.",
        ),
        (
            "A different question",
            "A request about the Hatter’s watch needs another search. The complete book and a reusable index make that possible. A single saved answer cannot.",
        ),
    )
    y = b.callout(
        y + 8,
        "What this demonstrates",
        "A reader can move from an observation to its surrounding evidence without a second model pass. Whether the first observation represents the story well is a separate test.",
    )
    b.stop(y)
    b.foot("Worked example  /  output/tea.vzf, output/tea.json and the four-book offline reader.")


def mapping(b):
    y = b.section(
        "mapping",
        "01   /   Information and equations",
        "What does the equation store?",
        "A book can be valuable for its exact wording, the relationships among events, or the answers it supports. The design has to say which of these must survive compression.",
        0,
    )
    entries = [
        (
            "1",
            "Source",
            "Store normalized text, the edition identity and exact word or sentence positions. A quotation can be retrieved even if a learned prediction is wrong.",
        ),
        (
            "2",
            "Relations",
            "Encode lexical matches, contextual vectors and the links among candidate passages. Train the writer to value complete evidence and retained qualifications.",
        ),
        (
            "3",
            "Equation",
            "For a particular question, turn those estimates into a reward function. Its equilibrium can give one release value per address. The order can then be stored.",
        ),
        (
            "4",
            "Reader",
            "Choose a detail level, recover the original words and show them in reading order. If a new query might change the ranking, examine more passages before answering.",
        ),
    ]
    for n, title, text in entries:
        b.dot(L + 11, y - 3, 10, DARK)
        b.label(L + 11, y, n, 9.1, MONO, "#FFFFFF", "center")
        b.label(L + 32, y, title, 11.1, BOLD, INK)
        y1 = b.par(y, text, L + 135, U - 135, 10.15, 14.5)
        if n != "4":
            b.line(L + 11, y + 7, L + 11, y1 + 4, LINE, 1.3)
        y = y1 + 15
    y = b.heading(y + 6, "Can one attention matrix do all four jobs?")
    b.box(L, y - 13, U, 44, MIST)
    b.label(
        L + 14, y + 13, "A = softmax(QKᵀ / √d)       response = AV", 13.0, MONO, DARK, limit=U - 25
    )
    y = b.par(
        y + 52,
        "Queries and keys determine where to look. Values carry the response. Holding Q and K fixed while changing V leaves A unchanged. Even a perfectly restored response may not identify the original words. In the native-head probe the inverse decoder restored 652 of 4,096 positions from the field, versus 656 directly from AV.",
    )
    y = b.callout(
        y + 8,
        "The information limit",
        "If two possible books have the same stored record, a decoder given just that record and the same question cannot know which book it came from. A finer grid cannot undo that collision. A model can add an inference, which should be identified as such.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "Book-field study  /  THEORY.md, results/native.csv and results/inversion.csv. New design in zoom/THEORY.md."
    )


def law(b):
    y = b.section(
        "law",
        "01   /   A mathematical guarantee",
        "One order for many prices",
        "An event and its exception can be worth much more together than separately. A reward with that structure admits a single, reusable order of disclosure.",
        0,
    )
    y = b.heading(
        y,
        "Reward complete evidence",
        "Let A contain the source addresses shown. Each item i costs cᵢ words and earns a signed score bᵢ. A group H earns an extra reward w only when all of H is present. Group rewards must be nonnegative.",
    )
    b.box(L, y + 1, U, 71, MIST)
    b.label(
        L + 15,
        y + 25,
        "F(A)  =  sum of item scores + completed group rewards",
        10.35,
        MONO,
        DARK,
        limit=U - 30,
    )
    b.label(
        L + 15,
        y + 51,
        "At price p, choose A to maximize  F(A) - p × words(A).",
        10.35,
        MONO,
        DARK,
        limit=U - 30,
    )
    y = b.heading(
        y + 101,
        "Turn the reward into a gradient field",
        "Give each address a continuous coordinate z. Replace each group indicator by the smallest coordinate in its group. Call the resulting concave function Φ. Let D be the diagonal matrix of word costs.",
    )
    b.label(L + 3, y + 14, "E(z) = ½ zᵀDz - Φ(z)", 14.8, SER, TEAL)
    b.label(L + 244, y + 14, "D dz/dt ∈ -∂E(z)", 14.8, SER, TEAL)
    y = b.par(
        y + 43,
        "Positive costs make the energy strictly convex. It has a unique minimizer u. Starting at zero, z(t) = (1 - exp(-t))u solves the flow. Retaining addresses whose u exceeds p maximizes the priced reward for every p, with a consistent rule for ties.",
    )
    y = b.heading(
        y + 21,
        "Why thresholding works",
        "At equilibrium the group rewards can be assigned to their lowest coordinates. The resulting item credits equal cost times u. They upper-bound the reward of any set. A threshold set captures every credited group that contributes to it, attaining the bound.",
    )
    y = b.callout(
        y + 9,
        "Where the guarantee ends",
        "A strict word cap can split a group. Imagine one indivisible 10-word quote worth 12, and two six-word quotes worth 7 each. With 12 words available the two smaller quotes win. The price order puts the large one first. No price reveals just the two small ones.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "Proof and implementation  /  THEORY.md §§38-41 and 53-60. Group rewards use a supergradient at ties."
    )


def resolution(b):
    y = b.section(
        "resolution",
        "01   /   The role of AI",
        "What a finer field can fix",
        "A second model can generate numerical velocities. A solver can turn those velocities into crossing times. It cannot determine which facts deserved to cross first.",
        0,
    )
    y = field_errors(b, y)
    y = b.note(
        y + 4,
        "Logarithmic error-count axis. These probes are deliberately close to a time threshold. The horizontal positions mark the tested grid sizes. Each series has 58,895 decisions per grid.",
    )
    a = row("field_resolution", field="learned", nodes=129)
    assert int(a["close_errors"]) == 640 and int(a["ordinary_errors"]) == 3
    y = b.par(
        y + 10,
        "The new generator has 413 learned parameters and trains on synthetic equations. Its sentence clock uses a release tier and sentence length. At 129 nodes it made 640 errors on the close probes and three on ordinary probes. The formula made four and zero. Shuffling the inputs still gave 28,606 close errors.",
    )
    y = b.two(
        y + 21,
        (
            "What the earlier AI test found",
            "On 24 small equations with 17 nodes, mean root error was 0.000422 for diffusion and 0.000470 for direct regression. One quantized language-model prompt yielded 0.720. This was a numerical field task.",
        ),
        (
            "What happened at scale",
            "The earlier stress test sampled 38,268 trajectories at 65,537 nodes each. Even with 2.51 billion sampled velocities per method the nonlinear reader still located evidence in 33 of 72 cases.",
        ),
    )
    y = b.callout(
        y + 8,
        "Which control should the reader turn?",
        "Change the evidence budget to show more of the source. Change the computation budget to check uncertainty. Increase solver precision only when an unresolved numerical decision can affect the view.",
    )
    b.stop(y)
    b.foot(
        "Numerical sources  /  results/field_resolution.csv and bookfield/results/field_comparison.csv, stress.csv."
    )
