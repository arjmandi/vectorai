"""Separate a position law from the cost of writing and reading its evidence."""

from .layout import BOLD, GRAY, MID, SLATE, TEAL, L, R, U, row

TOPIC = "AW   /   Preparing the book     "


def near_words(b):
    y = b.section(
        "close_together",
        TOPIC + "01",
        "Which words belong together?",
        "A letter, a room and a person might all appear in a passage even if the person never saw the letter. How much does it help to know which words occur near each other?",
        0,
    )
    y = b.two(
        y,
        (
            "A smooth interaction",
            "A query word casts a signal that decreases with distance. At every site, multiply one plus each distinct signal. The product includes every subset of matching terms. Rank it on a log scale.",
        ),
        (
            "A direct control",
            "At each site, count a query word once if it lies within a given distance. Weight rare terms more heavily. Use the same positions and scales of 12, 40 and 120 words for both methods.",
        ),
    )
    y = b.heading(y + 19, "1,800 questions on 60 books")
    table = [["Find the phrase", "At rank 1", "By rank 20", "First source"]]
    for k, label in [
        ("bm25", "BM25 on original passages"),
        ("bag", "BM25 at both scales"),
        ("box", "Add direct coverage"),
        ("product", "Add smooth interactions"),
        ("both", "Add both"),
        ("pair", "Add the earlier pair law"),
        ("fusion", "Pairs plus contextual vectors"),
        ("all", "Add neural reranking"),
    ]:
        d = row("sparse_retrieval", split="test", method=k, k=1)
        w = row("sparse_retrieval", split="test", method=k, k=20)
        table.append([label, *[f"{int(a):,}" for a in (d["hits"], w["hits"], d["source"])]])
    y = b.table(y, [U - 254, 74, 85, 95], table, height=21, emph=(3, 4, 6))
    y = b.note(
        y + 13,
        "An original source can lack the full marked phrase. All 299 questions without a literal match anywhere in the book remain in the denominator. The pair method also changes the scales and the handling of passage boundaries.",
    )
    y = b.callout(
        y + 14,
        "Three fewer hits with the smoother law",
        "The smooth rule gained 34 cases but lost 37 to direct coverage. Its net change of -0.17 percentage points has an interval of -1.11 to +0.83. Knowing which words occur close together helped more consistently than changing the shape of the field.",
        warm=True,
    )
    b.stop(y)
    b.foot("sparse_retrieval.csv   /   sparse_differences.csv   /   10,000 paired book resamples")


def scan(b):
    y = b.section(
        "skip_scan",
        TOPIC + "02",
        "Finding the peak without a grid",
        "A complete picture can be unnecessary. If every curve between adjacent clues is convex, its maximum on that interval is at one of the two ends. A direct window changes only at an entry or exit.",
    )
    y = b.heading(y, "Maximum tests across 100 books and 3,000 questions")
    width = U - 232
    x = L + 120
    for j, (tag, n) in enumerate(
        [
            ("Scan every word", 362493660),
            ("Smooth, all widths", 11034215),
            ("Direct at 12", 8913119),
            ("Direct at 40", 8489673),
            ("Direct at 120", 7346593),
        ]
    ):
        h = y + j * 25
        b.label(L, h + 10, tag, 9.3, BOLD, MID)
        b.box(x, h, width, 12, GRAY)
        b.box(x, h, width * n / 362493660, 12, TEAL if j else SLATE)
        b.label(R, h + 10, f"{n:,}", 10.2, BOLD, TEAL if j else SLATE, "right")
    y = b.note(
        y + 132,
        "The three smooth scales share the same candidate positions. A direct window has a different set of change points at each radius. The control sweeps the words once for all six scales.",
    )
    y = b.callout(
        y + 14,
        "All 25,938,000 scores and locations matched",
        "For these six signals the new solver took 0.988 seconds. The word scan took 11.979. This 12.1× figure excludes tokenization, dictionary construction, passage ranking, neural reading and delivery.",
    )
    y = b.heading(
        y + 25,
        "A second exact reduction for all 33 reading budgets",
        "An excerpt up to 224 words cannot combine arbitrary distant clues. Group candidate phrases that could fit inside the same outer view. A new read changes the solution only for groups containing that location. In other groups the previous solution still holds.",
    )
    y = b.par(
        y + 10,
        "On 60 books, this calculation reproduced all 59,400 choices and scores in 1.88 seconds from earlier observations. It asked for 19,885 distinct forecasts. Storing every distinct forecast from the earlier repeated computation required 17,057, a smaller bill.",
    )
    b.stop(y)
    b.foot(
        "sparse_lists.csv   /   sparse_paths.csv   /   Proofs in the mathematical notes, sections 813 to 818"
    )


def position_only(b):
    y = b.section(
        "position_only",
        TOPIC + "03",
        "Can more reading close the gap?",
        "Removing the contextual book vectors leaves a cheaper search. The reader can still inspect selected regions with a neural model. We gave each ranking six fitted predictors and a chance to buy up to 32 reads.",
    )
    y = b.heading(
        y,
        "The rule chosen on 16 validation books",
        "No setting reached 700 complete matches across 1,440 views. The declared fallback chose a smooth field and one round of reading. It found 675. We fixed the decisions before evaluating the 60 remaining books.",
    )
    y = b.heading(y + 17, "Complete phrases in actual nested views")
    table = [["Reader", "48", "112", "224", "Total", "Joint tokens"]]
    for k, mode, key in [
        ("Selected smooth", "product", "initial_1_8_12"),
        ("Direct, 15 reads", "box", "fixed15"),
        ("Smooth, 18 reads", "product", "fixed18"),
        ("Pair, one round", "pair", "initial_2_16_11"),
        ("Pair, all 32", "pair", "fixed32"),
        ("Context, four reads", "dense", "prior4"),
        ("Context, two rounds", "dense", "second_1_8_5"),
    ]:
        d = row("sparse_summary", mode=mode, method=key)
        table.append([k, *[f"{int(d[u]):,}" for u in ("short", "mid", "long", "hits", "tokens")]])
    y = b.table(y, [U - 321, 53, 53, 57, 62, 96], table, height=22, emph=(1, 5, 7))
    y = b.note(
        y + 13,
        "The two middle counts of 15 and 18 and the strongest pair examples were identified after seeing the results. Input here counts only the question and region tokens sent through the joint reader.",
    )
    y = b.callout(
        y + 12,
        "Even the best result missed by 69 matches",
        "The floor was 2,682. The selected rule missed by 130. Of 195 tested choices without contextual vectors, none reached the floor. All kept the earlier words visible on enlargement.",
        warm=True,
    )
    y = b.par(
        y + 20,
        "We then allowed any random mixture of 230 fixed controls, including these rankings. The cheapest mix passing the floor still used contextual vectors. It chose four reads about 97% of the time and two on the other requests.",
    )
    b.stop(y)
    b.foot(
        "sparse_validation.csv   /   sparse_summary.csv   /   sparse_mixtures.csv   /   Same prior questions"
    )


def writer(b):
    y = b.section(
        "faster_writer",
        TOPIC + "04",
        "How expensive is the first question?",
        "Preparing the earlier contextual index cost over an hour for 60 books. On the same texts, moving that calculation from one CPU thread to the GPU cut it to under eight minutes.",
    )
    y = b.heading(
        y,
        "The same sequences reached both encoders",
        "For 24,396 passages and 94,291 smaller regions, both writers processed the same 23,544,874 unpadded tokens. Both ended with 384 coordinates per region. The previous encoder took 3,720.75 seconds. The accelerated one took 464.24 before layout.",
    )
    y = b.heading(y + 20, "What remains in the index after writing")
    a = L + 124
    w = U - 199
    r = row("sparse_live_components", method="dense.second_1_8_5")
    for j, (k, title) in enumerate(
        [
            ("text", "Original text"),
            ("offsets", "Word positions"),
            ("dictionary", "Lexical index"),
            ("vectors", "Book vectors"),
            ("library", "Phrase geometry"),
        ]
    ):
        x = float(r[k]) / 1e6
        h = y + j * 24
        c = TEAL if j >= 3 else SLATE
        b.label(L, h + 10, title, 9.3, BOLD, MID)
        b.box(a, h, w, 12, GRAY)
        b.box(a, h, w * x / 320, 12, c)
        b.label(R, h + 10, f"{x:.2f} MB", 9.1, BOLD, c, "right")
    y = b.note(
        y + 127,
        "Decimal payload sizes summed over separately served books. Runtime objects, temporary buffers and the shared model weights are extra. The table of possible quotations is the largest part.",
    )
    y = b.callout(
        y + 16,
        "Every stored vector changed",
        "Small arithmetic differences changed the ranks of 1,684 of 57,600 locations. On 91 questions the actual set changed. With two rounds the delivered words moved on four questions, gaining three matches and losing none.",
    )
    y = b.par(
        y + 19,
        "A timing improvement for a new writer does not carry over automatically. We repeated all query computations and graded the actual quotations on the same books before reporting the end-to-end comparison.",
    )
    b.stop(y)
    b.foot(
        "sparse_write.csv   /   sparse_live_origin.csv   /   sparse_live_components.csv   /   One device"
    )


def measured(b):
    y = b.section(
        "fresh_books",
        TOPIC + "05",
        "Two rounds with the faster writer",
        "The two-round reader still delivered the highest speed among those meeting the quality requirement. Accounting for the first 30 questions per book nearly erased the advantage.",
    )
    y = b.heading(y, "1,800 requests, each receiving three quotations")
    table = [["Search and policy", "Hits", "Reads", "Ready, s", "New, s"]]
    for k, title in [
        ("dense.fixed32", "Dense, all 32"),
        ("dense.fixed4", "Dense, four"),
        ("dense.fixed5", "Dense, five"),
        ("dense.next_1_8_6", "Dense, after each"),
        ("dense.second_1_8_5", "Dense, two rounds"),
        ("product.initial_1_8_12", "Product, one round"),
        ("pair.initial_2_16_11", "Pair, one round"),
        ("pair.fixed32", "Pair, all 32"),
    ]:
        d = row("sparse_live_summary", method=k)
        table.append(
            [
                title,
                *[f"{int(d[u]):,}" for u in ("hits", "pairs")],
                *[f"{float(d[u]):.2f}" for u in ("seconds", "new")],
            ]
        )
    y = b.table(y, [U - 298, 66, 74, 79, 79], table, height=21, emph=(2, 5))
    y = b.note(
        y + 13,
        "The two word-based methods avoid the dense writer. Neither reached 2,682 complete matches. Each method repeated all its own question work. Ready means the index was already open.",
    )
    y = b.two(
        y + 16,
        (
            "At equal access to the book",
            "Two rounds gained 88 matches and lost 45 against four reads, a net gain of 0.80 points [+0.20, +1.39]. With preparation included, the speed ratio fell to 1.014×.",
        ),
        (
            "Which rival qualified?",
            "Four reads passed by three hits. Choosing the fastest eligible fixed method again in each resample gave a warm speed ratio of 1.25× [1.06, 1.61].",
        ),
    )
    y = b.callout(
        y + 17,
        "The missing 10.59 seconds",
        "The target on prepared books was 17.49 seconds. The observed cost of all question encoding and search together was only 5.85. Issuing and receiving neural readings cost 15.66, and choosing exact words took another 6.08.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "sparse_live_summary.csv   /   sparse_live_limits.csv   /   10,000 paired book resamples"
    )
