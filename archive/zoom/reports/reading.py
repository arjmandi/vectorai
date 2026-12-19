"""What makes a useful display of evidence across a complete book?"""

from .charts import track
from .layout import (
    BOLD,
    INK,
    LINE,
    MID,
    MONO,
    PALE,
    RUST,
    SANS,
    SKY,
    SLATE,
    TEAL,
    L,
    R,
    U,
    row,
)


def guide(b):
    y = b.section(
        "guide",
        "Study 03   /   Evidence guide",
        "A guide to the experiments",
        "Open a topic below. The footer on each experiment page returns here. Results refer to the specific benchmark, model and measurement rules on that page.",
        3,
    )
    for k, (title, items) in enumerate(
        [
            (
                "Reading a book",
                [
                    ("How can one question point to several sources?", "Ordered paths", "paths"),
                    (
                        "What prevents a whole answer from fitting on a screen?",
                        "Window limits",
                        "space",
                    ),
                    ("How fast can the same reader change the view?", "Compiled views", "gallery"),
                    ("Does a longer view improve the answer?", "Novel reader", "turn"),
                ],
            ),
            (
                "Summaries and evidence",
                [
                    (
                        "Can we choose three summaries that expand together?",
                        "Scientific papers",
                        "ladder",
                    ),
                    ("Can a short excerpt preserve an exception?", "Quotations", "quotes"),
                    ("Which claims belong together in one view?", "Shared evidence", "shared"),
                    ("What happens at a million positions?", "Resolution", "million"),
                ],
            ),
            (
                "The price of another read",
                [
                    ("Which passage should the model reconsider?", "Second chances", "reopen"),
                    ("Can a reader switch to a new topic safely?", "Auditing", "witness"),
                    ("Can many statements share the same reading?", "Specialists", "clauses"),
                    ("What does a larger retrieval benchmark change?", "Retrieval", "survey"),
                    ("When can a learned field replace integration?", "Neural fields", "brush"),
                    ("Where does higher precision pay off?", "Selective refinement", "precision"),
                ],
            ),
        ]
    ):
        b.label(L, y, f"0{k + 1}", 10, MONO, TEAL)
        b.label(L + 29, y, title, 12.6, BOLD, INK)
        y += 24
        for label, name, key in items:
            b.label(L + 29, y, label, 9.8, SANS, MID, limit=318)
            b.label(R, y, name + "  >", 9.35, BOLD, TEAL, "right", limit=148)
            b.link(L + 25, y - 13, U - 24, 21, key)
            b.line(L + 29, y + 7, R, y + 7)
            y += 26
        y += 13
    y = b.note(
        y - 5,
        "Start with the three decisions on page 19 for the short version. Follow the links below for attention, citations, changing a question and the latest comparisons.",
    )
    b.label(
        L, y + 6, "More experiments     /     Topic index     >", 9.7, BOLD, TEAL, link="topics"
    )
    b.stop(y + 8)
    b.foot("Study guide   /   STATUS.md   /   REPRODUCE.md   /   Each table names a local source.")


def paths(b):
    y = b.section(
        "paths",
        "A   /   Full books      01",
        "One question can have many parts",
        "A question about Mrs. Bennet can ask how she reacted to the news and what changed in two relationships. A paragraph explaining just one part may be a weak match for the whole.",
        0,
    )
    y = b.heading(y, "Let each part point to its own passage")
    y = b.par(
        y,
        "A search proposes 512 passages. For each one, the model scores 32 positions in the encoded question against the best matching source words. Every division of those positions into one to four segments is a possible reading. Each segment picks a passage. The reader learns the probabilities of these explanations from sets of marked sources.",
    )
    y = b.par(
        y + 3,
        "For each passage, a triangular table stores the weights of all possible segments, indexed by start and end. Adding tables sums over passages. Multiplying them sums over boundaries. Four multiplications or fewer cover trillions of explanations. The expected share of segments assigned to a passage gives its initial priority.",
    )
    y = b.heading(y + 16, "Which part of that structure helps?")
    items = [["Reader", "Mean share", "All at 8", "All at 32", "Four at 32"]]
    for key, name in [
        ("mixed", "First search"),
        ("direct_8", "Single neural score"),
        ("disorder_28", "Positions shuffled"),
        ("tree_direct_75", "Selected direct mixture"),
        ("path_16", "Ordered segments"),
        ("adaptive_100", "After credit adjustment"),
    ]:
        r = row("path_test", method=key, subset="primary")
        h = row("path_test", method=key, subset="hop4")
        items.append(
            [name]
            + [f"{float(t) * 100:.2f}%" for t in (r["fraction"], r["p8"], r["p32"], h["p32"])]
        )
    y = b.table(y - 1, [U - 308, 82, 72, 72, 82], items, emph=(5,), height=24, pt=9.4)
    y = b.note(
        y + 14,
        "Mean share is the fraction of marked sources shown, averaged at 1, 3, 5 and 8 passages. All requires the whole set. Four restricts to 480 questions needing four. Each novel has equal weight.",
    )
    y = b.callout(
        y + 8,
        "Adjacency helps early in the reading",
        "Against shuffling the positions before training, ordering gained 0.99 share points [0.67, 1.30]. Against the selected mixture the gain was 0.63 [0.20, 1.02]. The model gives identical results if the entire sequence is reversed. It cannot tell which event came first.",
    )
    b.stop(y)
    b.foot(
        "NovelHopQA   /   path_test.csv   /   path_test_diff.csv   /   PATHS.md   /   Theory 94-96"
    )


def cert(b):
    y = b.section(
        "certificate",
        "A   /   Full books      02",
        "When can the planner stop?",
        "Give each explanation one unit of credit weighted by its probability. Divide its credit among the passages it needs. This produces a bound even when the division is imperfect.",
        2,
    )
    y = b.two(
        y,
        (
            "What no plan can exceed",
            "For every complete explanation, the passages shown collect all its credit. An unfinished one may collect some. At any price per passage, keep all positive net credits to bound the best possible result.",
        ),
        (
            "What this reader can deliver",
            "Take the actual probability of covering every source in an explanation, less the price of reading. Compute that value for each prefix of the proposed order. At each price, use the best available prefix.",
        ),
    )
    y = b.heading(y + 12, "Test the gap for every price")
    y = b.par(
        y,
        "We shift credit to balance predicted demand, then compare the curves of the two bounds. Only the corners can give the maximum gap. Stop when the gap is at most 0.005. Some prices add several passages together. Insisting on a small gap for every prefix, including prefixes that no reader would choose, left 569 requests unresolved after 24 updates.",
    )
    y = b.heading(y + 14, "Planning seconds for 1,953 requests at a passage price")
    items = [
        (label, float(row("path_clock_test", unit="count", method=key)["seconds"]), color)
        for label, key, color in [
            ("Fixed, check at the end", "fixed", SLATE),
            ("Fixed, keep earlier checks", "best_seen", SLATE),
            ("Check once, then finish", "one_then_fixed", SLATE),
            ("Double the interval", "doubling", SKY),
            ("Check after each update", "adaptive", TEAL),
        ]
    ]
    y = track(b, y + 4, items, 14, wide=174)
    y = b.note(
        y - 1,
        "All five methods certified every request. Checking each update was 4.01x faster than keeping earlier checks at a fixed depth, but just 1.07x [1.05, 1.08] faster than doubling the interval.",
    )
    y = b.callout(
        y + 7,
        "What is inside the guarantee",
        "The bound concerns the model’s own probability law and 512 proposed passages. It says nothing about hidden sources. Preparing the features already took 17.66 seconds after search. The 4.01x result applies to planning alone.",
        warm=True,
    )
    b.stop(y)
    b.foot("path_clock_test.csv   /   envelope_test_24.csv   /   PATHS.md   /   Theory 96")


def widths(b):
    y = b.section(
        "widths",
        "A   /   Full books      03",
        "A view for every possible width",
        "For a fixed question, count the most words a passage can match in order. Increase the width one word at a time. Can a single expanding view always contain the most matches?",
        0,
    )
    b.stat(L, y + 13, "1,953", "full-book requests", 125)
    b.stat(L + 158, y + 13, "29", "optimal at every width", 139, RUST)
    b.stat(L + 327, y + 13, "36,148", "stored changes in the paths", 174)
    y = b.heading(y + 82, "What the planner can guarantee")
    y = b.par(
        y,
        "Find the smallest loss that covers every width. Only the widths at which a new best match appears need to constrain the slider. Track which starting positions remain possible. At each step, allow the interval to grow on either side, then remove positions that miss too many words. Trace a surviving path backward and fill the intermediate steps.",
    )
    y = b.par(
        y + 4,
        "This covered 451,660,639 width requests, including zero, in 29.39 seconds. The average worst loss was 2.09 terms versus 6.24 when centering on one best match. The changes occupied 289,184 bytes. They recover positions. The words of the book still require storage.",
    )
    y = b.heading(y + 14, "When is an index worth building?")
    y = b.table(
        y - 2,
        [U - 300, 150, 150],
        [
            ["Ranges per question", "512 to 8,192 words", "32 to 512 words"],
            ["1", "0.028x", "0.027x"],
            ["100", "0.191x", "0.042x"],
            ["1,000", "0.768x", "0.139x"],
            ["10,000", "2.303x", "0.677x"],
            ["16,384", "3.062x", "0.890x"],
        ],
        height=23,
        emph=(5,),
    )
    y = b.note(
        y + 14,
        "Time for the best direct method per question divided by time for checkpoints every 16 active words. Includes setup and searches on 152 fixed questions. Values above one favor indexing.",
    )
    y = b.callout(
        y + 6,
        "The wrong thing to optimize",
        "On 19 novels, even a 4,096-word view chosen by the minimum-loss rule showed all marked sources just 3.90% of the time. Switching to learned passage scores lifted this to 27.83%. There is a second limit even a perfect scoring rule cannot cross.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "WINDOWS.md   /   window_frontier_books.csv   /   window_diff_books.csv   /   Theory 275"
    )


def space(b):
    y = b.section(
        "space",
        "A   /   Full books      04",
        "Two excerpts can save a chapter",
        "A single window must pay for everything between two facts. We can calculate the smallest space any reader would need, even one given every correct source in advance.",
        0,
    )
    a = L + 5
    b.label(a, y + 1, "One continuous view", 10.1, BOLD, INK)
    b.label(R - 5, y + 1, "Three linked views", 10.1, BOLD, INK, "right")
    for j in (0, 1):
        x = L + 5 + 264 * j
        b.box(x, y + 20, 232, 18, PALE)
        if j == 0:
            b.box(x + 13, y + 20, 206, 18, "#F4DCCA")
        for off, length in [(13, 15), (59, 24), (199, 20)]:
            b.box(x + off, y + 20, length, 18, TEAL)
        b.line(x, y + 44, x + 232, y + 44, LINE)
        if j:
            for a1, a2 in ((28, 59), (83, 199)):
                b.line(x + a1, y + 29, x + a2, y + 29, SLATE, 1.1, [2, 3])
    y = b.note(
        y + 61,
        "Schematic source locations in green. Joining the shortest gaps first gives the best use of a limited number of windows for fixed locations. If a passage repeats, we also choose among copies.",
    )
    y = b.heading(y + 15, "The strongest possible display, given the sources")
    data = [["Excerpts", "Median words", "At 512", "At 1,024", "At 4,096"]]
    for r in range(1, 5):
        h = row("gallery_space", group="primary", runs=r, limit=512)
        data.append(
            [str(r), f"{float(h['median_words']):,.0f}"]
            + [
                f"{float(row('gallery_space', group='primary', runs=r, limit=k)['complete']) * 100:.2f}%"
                for k in (512, 1024, 4096)
            ]
        )
    y = b.table(y - 1, [U - 374, 110, 88, 88, 88], data, emph=(2,), height=24)
    y = b.note(
        y + 14,
        "Median cost to show every source across 1,861 questions. The right columns show the share that fits at each word limit, averaging the 19 titles equally.",
    )
    y = b.heading(y + 16, "Can a real reader break the single-window ceiling?")
    y = b.par(
        y,
        "At 4,096 words the ordered reader found all evidence in 27.83% of cases using one expanding window. The same scores with separate paragraphs reached 54.27%. That beats the best possible single window by 21.02 points [18.09, 24.07]. All 19 titles benefited.",
    )
    y = b.callout(
        y + 8,
        "The remaining four-source problem",
        "The median minimum on 480 questions fell from 77,376.5 words in one piece to 491.5 in four. All could fit at 4,096 words. Only 12.06% were actually found. The reader can change where to look, yet still fail to recognize what matters.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "window_evidence.csv   /   window_effect.csv   /   gallery_space.csv   /   Theory 276-277"
    )


def gallery(b):
    y = b.section(
        "gallery",
        "A   /   Full books      05",
        "What should a jump cost?",
        "A list of quotations asks the reader to switch context. We charged each extra excerpt the cost of reading 32 words, then varied that assumption. Real readers may value a jump differently.",
        0,
    )
    y = b.heading(y, "Allow nearby excerpts to merge")
    y = b.par(
        y,
        "Suppose three paragraphs have lengths 5, 1 and 5. Opening a second excerpt costs two words. Showing just the outer paragraphs costs twelve. Showing all three costs eleven. A planner must recognize that adding text can reduce the bill.",
    )
    y = b.par(
        y + 3,
        "At each value of a unit of evidence, maximize its predicted value less the words and openings it costs. Giving more value to evidence can only expand the largest optimal display. We solve a gradient equilibrium along the book using two crossing times per paragraph. Each address enters once. A hard word limit may fall between releases.",
    )
    y = b.heading(y + 15, "Build the solution once or recompute each view?")
    data = [["Prices per question", "Direct", "Compile and show", "Ratio"]]
    for i in [1, 4, 16, 64, 256, 0]:
        t = row("gallery_calls", fee=32, grid=i)
        data.append(
            [
                str(i) if i else "Every release",
                f"{float(t['direct']):.4f} s",
                f"{float(t['total']):.4f} s",
                f"{float(t['speed']):.2f}x",
            ]
        )
    y = b.table(y - 1, [U - 308, 95, 134, 79], data, height=22, emph=(3, 6))
    y = b.note(
        y + 14,
        "Seconds across 1,953 questions for selection from precomputed scores. Ratios above one favor compiling. Exact rational decisions matched the reference across 4,264,727,040 comparisons over five charges. Repeated prices are included. Ordering every release adds a separate sorting cost.",
    )
    y = b.callout(
        y + 6,
        "Better decisions need better evidence estimates",
        "At a 32-word charge, filling affordable gaps achieved 51.10% complete at 4,096 words. Across four limits it gained only 0.04 points over a direct ratio [-0.05, +0.13]. The computational result is stronger. At a million synthetic positions, exact thresholds took 17 to 38 ms.",
    )
    b.stop(y)
    b.foot("GALLERY.md   /   gallery_calls.csv   /   gallery_evidence.csv   /   Theory 277-280")


def turn(b):
    y = b.section(
        "turn",
        "A   /   Full books      06",
        "Does a larger view change an answer?",
        "We asked a Qwen3 4B model the same 228 questions about 19 novels at four depths. Each step appends new evidence to the input. The reader generates a fresh answer every time.",
        0,
    )
    data = [["Word limit", "All sources", "Abstained", "Answer F1", "Exact"]]
    for i, k in enumerate((256, 512, 1024, 1536)):
        t = row("turn_pool3", group="all", method=f"step{k}")

        def revised(metric, level=i):
            return float(
                row("triangle_effects", study="turn", role="progress", level=level, metric=metric)[
                    "revised"
                ]
            )

        data.append(
            [
                f"{k:,}",
                f"{round(228 * float(t['complete']))} / 228",
                str(round(228 * revised("abstain"))),
                f"{100 * revised('f1'):.2f}",
                str(round(228 * revised("em"))),
            ]
        )
    y = b.table(y, [U - 386, 105, 96, 98, 87], data, emph=(4,), height=27)
    y = b.note(
        y + 14,
        "Scores include the cache correction. The first experiment took 13.85 seconds per question through all four levels. The correction reused work, so we retain that historical timing.",
    )
    y = b.heading(y + 16, "What happened on the questions gaining a missing source?")
    for i, (label, n, color) in enumerate(
        [("F1 rose", 13, TEAL), ("Unchanged", 13, SLATE), ("F1 fell", 12, RUST)]
    ):
        x = L + U * i / 3
        b.label(x, y + 5, label, 9.3, BOLD, MID)
        b.label(x + 148, y + 5, str(n), 10, MONO, color, "right")
        for j in range(n):
            b.dot(x + 3.4 + 11.7 * j, y + 22, 3.8, color)
    y = b.par(
        y + 55,
        "Thirty-eight questions gained their last marked source. F1 rose on thirteen and fell on twelve. Across the whole panel, complete evidence improved by 16.67 points [12.72, 20.61]. The change in answer F1 was -0.44 points [-2.63, +1.58].",
    )
    y = b.two(
        y + 16,
        (
            "A change of style",
            "The average final answer had about 39 words. References used about eight. A useful qualification can lower the overlap score. So can an unrelated addition.",
        ),
        (
            "A change of willingness",
            "The reader abstained less. A separate similarity model scored the final answers higher overall but found little change on the 206 answered at both ends.",
        ),
    )
    y = b.callout(
        y + 7,
        "What happened with a more precise instruction?",
        "On another 228 questions, asking for concise answers raised F1 by 9.73 points with the same evidence. Selected additions beat matched replacements by 4.36 points. See the follow-up for the paired comparisons.",
        warm=True,
    )
    b.label(
        L,
        y + 19,
        "Follow-up     /     Shorter answers and matched replacements     >",
        9.1,
        BOLD,
        TEAL,
        link="concise",
    )
    b.stop(y + 20)
    b.foot(
        "turn_pool3.csv   /   triangle_effects.csv   /   triangle_contrasts.csv   /   TURN-REVISED.md"
    )


def motifs(b):
    y = b.section(
        "motifs",
        "A   /   Full books      07",
        "Which clue points to the last source?",
        "Imagine that Tom and a river are both plausible themes. A likely passage mentions a ferry. Which other passages mention the ferry together with Tom, or with the river?",
        0,
    )
    y = b.heading(y, "Use a second word to move between paragraphs")
    y = b.par(
        y,
        "In 389 of 424 four-source training questions all the required passages shared a word outside a stop list. The benchmark was deliberately constructed around recurring words. Given only a new question and its book, we predict which terms might repeat, then let support move from an initial paragraph to another through a second shared word.",
    )
    y = b.par(
        y + 3,
        "The equation x' = (T - I)x describes movement at a rate of one jump per unit time. T chooses a different paragraph with both words. A jump outside the 512 candidates leaves the visible set. On the development books, a single jump worked better than further integration.",
    )
    y = b.heading(y + 14, "All four sources found, out of 480 questions")
    data = [["How the reader follows clues", "32 passages", "4,096 words"]]
    for key, label in [
        ("prior", "Starting search"),
        ("pivot", "Earlier conditional model"),
        ("words_large", "Terms alone"),
        ("selected", "One jump"),
        ("steps_large", "Three fixed steps"),
        ("flow_large", "Continuous time"),
    ]:

        def value(mode, cap, key=key):
            t = row("motif_results_test", mode=mode, cap=cap, subset="hop4", method=key)
            return t["success"]

        data.append(
            [label, value("count", 32), "Not run" if key == "pivot" else value("words", 4096)]
        )
    y = b.table(y - 1, [U - 225, 109, 116], data, emph=(4,), height=23)
    y = b.note(
        y + 14,
        "At 32 passages the primary test failed. Measured as a title average, the selected reader gained 0.55 points over the prior [-1.75, +2.95] and lost 1.39 to the earlier conditional method [-3.64, +0.49].",
    )
    y = b.callout(
        y + 7,
        "The word limit changes the comparison",
        "With room for many short paragraphs, one jump reached 17.09% on four-source questions versus 14.45% for the prior. Across all questions it reached 55.73% versus 54.07%. These are exploratory title averages. The advantage disappeared at the smallest budget.",
    )
    b.stop(y)
    b.foot(
        "MOTIFS.md   /   motif_results_test.csv   /   motif_effect_test.csv   /   Theory 281-283"
    )
