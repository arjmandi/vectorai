"""Whole-book evidence, the geometry of a view, and the cost of choosing where to look."""

from .layout import BOLD, GRAY, MID, MIST, MONO, RUST, SLATE, TEAL, L, R, U, row

TOPIC = "AR   /   Finding a quotation     "


def search_words(b):
    y = b.section(
        "seek_words",
        TOPIC + "01",
        "What is near this word?",
        "Imagine a question about a meeting. Two names appear on hundreds of pages. We need an address where the clues come together. Repeating one name cannot establish that they met.",
        0,
    )
    y = b.heading(
        y,
        "Turn the question into a location field",
        "For each distinct clue, place a source of strength one at every occurrence. Between them, the response fades with distance d. Measure d in words from the nearest occurrence. A scale t controls how far the influence travels.",
    )
    y += 5
    b.box(L, y, U, 42, MIST)
    b.label(
        L + 15, y + 25, "du/dd = -2u/(t+d)       u(0) = 1       u(d) = (t/(t+d))²", 10.9, MONO, TEAL
    )
    y += 68
    y = b.par(
        y,
        "Mix 35% of the response at 18 words with 65% at 72 words. Weight each term by the square root of its rarity. Add the signals and then the products of all distinct pairs. For example, two clues of strength one contribute three. A repeated single clue still contributes only one.",
    )
    y += 12
    first = [L + 75, L + 313]
    for j, (tag, x0, c) in enumerate(
        zip(("First name", "Other name"), first, (TEAL, RUST), strict=True)
    ):
        b.label(L, y + 14 + 64 * j, tag, 9.3, BOLD, c)
        a = L + 104
        b.line(a, y + 44 + j * 64, R, y + 44 + j * 64)
        peak = a + ((x0 - L) / U) * (R - a)
        b.line(peak, y + 5 + j * 64, peak, y + 44 + j * 64, c, 0.55)

        def height(i, relative=peak - a):
            d = abs(i - relative) * 0.5
            return 0.35 * (18 / (18 + d)) ** 2 + 0.65 * (72 / (72 + d)) ** 2

        b.polyline(
            [(a + i, y + 44 + j * 64 - 38 * height(i)) for i in range(int(R - a) + 1)], c, 1.8
        )
        b.dot(peak, y + 6 + j * 64, 2.4, c)
    y = b.note(
        y + 126,
        "Two illustrative sources, about 95 words apart. Each dot supplies one boundary condition. The curves are solutions of the equation above. The real search also accounts for term rarity.",
    )
    y = b.two(
        y + 16,
        (
            "How to find a maximum",
            "Between clue addresses the positive decays are log-convex. Their products are convex there too. A maximum lies at a clue or a boundary, so we can skip the interior.",
        ),
        (
            "How the AI enters",
            "We also rank passages by learned embeddings, rerank likely regions with neural models and propose answer spans. These are separate predictors of what the reader may need.",
        ),
    )
    y = b.par(
        y + 10,
        "The field takes the question and its book as inputs. It does not reconstruct the source words. The reader keeps those words and their positions so that it can return an exact quotation.",
    )
    b.stop(y)
    b.foot(
        "GUTEN-FIELD.md   /   THEORY.md sections 760 to 762   /   Related work on positional language models"
    )


def search_result(b):
    y = b.section(
        "seek_rank",
        TOPIC + "02",
        "Finding the right passage",
        "The first result contained the required phrase on 2,001 of 3,000 questions. Adding the field to four search signals accounted for 100 more hits. Neural reranking added 161.",
        0,
    )
    y = b.heading(y, "All 100 books, no fitting on these questions")
    items = [["Original passages ranked by", "First hits", "At 1", "At 20", "Words at 1"]]
    for k, label in [
        ("bm25", "BM25"),
        ("dense", "BGE embeddings"),
        ("field", "Nearest clues"),
        ("without", "Four initial signals"),
        ("fusion", "Add the field"),
        ("modern", "Ettin on likely regions"),
        ("cheap", "Two neural signals plus search"),
        ("all", "Full combination"),
    ]:
        d = row("guten_retrieval", split="all", method=k, k=1)
        end = row("guten_retrieval", split="all", method=k, k=20)
        items.append(
            [
                label,
                f"{int(d['hits']):,}",
                f"{float(d['recall']):.2%}",
                f"{float(end['recall']):.2%}",
                f"{float(d['words']):.0f}",
            ]
        )
    y = b.table(y, [U - 292, 70, 68, 68, 86], items, emph=(5, 8), height=22.3)
    y = b.note(
        y + 16,
        "The title is known. A hit requires the complete marked phrase inside one passage after lowercasing. The last column is mean passage length in words. The four signals are BM25 and BGE on passages and on shorter regions.",
    )
    y = b.par(
        y + 13,
        "Across 36,917 original passages we found 12,083,122 words. The field’s 3.33 point gain with other signals had a 95% interval of +2.60 to +4.10. On its own it beat BM25 by eight hits. All rankings were fixed before grading. We resampled books in pairs 10,000 times.",
    )
    y = b.two(
        y + 14,
        (
            "Where the target went",
            "526 marked phrases occur nowhere under this rule. That caps hit rate at 82.47%. Of the 2,474 that could be recovered, just 60 remained missing from the first twenty results.",
        ),
        (
            "How much was returned",
            "The first twenty averaged 8,108 words. With so much text, getting into the right part of a book leaves much to read. A narrower view needs both endpoints of a likely quotation.",
        ),
    )
    y = b.callout(
        y + 8,
        "What a published comparison can tell us",
        "The original LumberChunker paper reports 48.28% at one and 77.92% at twenty with a different retriever. We inherit the segmentation. HiChunk uses a token budget and different scoring. This is a local comparison of readers using the same inputs.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "GutenQA   /   guten_retrieval.csv   /   guten_differences.csv   /   GUTEN.md lists both published comparisons"
    )


def credit_plans(b):
    y = b.section(
        "seek_windows",
        TOPIC + "03",
        "Where should a view begin?",
        "A model gives a possible supporting phrase a weight. The display earns that weight only if it includes the whole phrase. As the view slides, two changes tell the entire story.",
        0,
    )
    y = b.heading(
        y,
        "A phrase covering words 70 through 87",
        "A 48-word view starting at 39 ends at 86. It misses one word. Move the start to 40 and the whole phrase fits. Move past 70 and its beginning is lost.",
    )
    y += 5

    def xx(p):
        return L + 107 + (U - 120) * (p - 30) / 92

    b.label(L, y + 11, "Word address", 8.7, BOLD, SLATE)
    for t in (30, 40, 55, 70, 87, 100, 120):
        b.label(xx(t), y + 11, str(t), 8.65, MONO, SLATE, "center")
    for j, (label, start, good) in enumerate(
        [
            ("Start at 39", 39, False),
            ("Start at 40", 40, True),
            ("Start at 70", 70, True),
            ("Start at 71", 71, False),
        ]
    ):
        h = y + 25 + j * 25
        b.label(L, h + 10, label, 9.65, BOLD, TEAL if good else RUST)
        b.box(xx(start), h, xx(start + 48) - xx(start), 12, GRAY)
        b.box(xx(70), h + 2, xx(88) - xx(70), 8, TEAL if good else RUST)
        b.line(xx(start), h - 2, xx(start), h + 14, MID, 0.9)
        b.line(xx(start + 48), h - 2, xx(start + 48), h + 14, MID, 0.9)
    y = b.note(
        y + 138,
        "The gray region is the 48-word window. The marked phrase is green if completely visible. In the first and fourth rows one word extends beyond a boundary.",
    )
    y = b.heading(
        y + 14,
        "From a phrase to a derivative",
        "Write the possible phrase as [a, b), excluding b. For a width w that can contain it, add its weight at start b - w. Subtract it at a + 1. Integrate these signed changes to get credit at every start. Combine the events for every possible phrase.",
    )
    y = b.par(
        y + 9,
        "Suppose another possible phrase spans 143 to 155. A 112-word view can hold both when it starts anywhere from 44 to 70. Choosing the first small window without considering that opportunity can make it impossible to show both.",
    )
    y = b.callout(
        y + 10,
        "The recurrence",
        "At each larger view add its credit to the best score of a smaller view inside it. Work back from the highest final score. The best prior score can change only at the same kinds of entries and exits. Checking these points gives the exact answer.",
    )
    b.stop(y)
    b.foot(
        "GUTEN-WINDOWS.md   /   THEORY.md sections 763 to 766   /   Illustration with two hypothetical phrases"
    )


def book_outcome(b):
    y = b.section(
        "seek_outcome",
        TOPIC + "04",
        "A view that keeps its evidence",
        "At 48 words the reader found the supporting phrase for 675 questions. At 112 words another 282 became visible. At 224 words it gained another 169. No earlier word disappeared.",
        0,
    )
    y = b.heading(y, "1,800 questions on 60 evaluation books")
    data = [["How the three views were chosen", "48", "112", "224", "All hits", "Lost words"]]
    for k, name in [
        ("plan_mix_wide", "Plan all three views"),
        ("common_blend_wide", "Selected fixed focus"),
        ("common_mix_wide", "One focus, same predictions"),
        ("grow_mix_wide", "First choose the shortest"),
        ("shrink_mix_wide", "First choose the longest"),
        ("independent_mix_wide", "Each width on its own"),
        ("plan_rank_clause", "Best plan in hindsight"),
    ]:
        a = row("guten_test_outcomes", method=k)
        data.append(
            [
                name,
                *[f"{int(a[j]):,}" for j in ("short", "mid", "long", "hits")],
                f"{int(a['lost12']) + int(a['lost23']):,}",
            ]
        )
    y = b.table(y, [U - 295, 44, 55, 62, 60, 74], data, emph=(1,), height=23, pt=9.35)
    y = b.note(
        y + 16,
        "Hits count complete phrases, with up to 5,400 across the three widths. We fit models on 24 other books and selected both competing methods on 16. The strongest observed alternative used the ranking forecast alone for location.",
    )
    y = b.heading(
        y + 12,
        "What changed with a moving focus",
        "Against the selected fixed focus, 164 screens gained a complete phrase and 91 lost it. By book, 35 improved and 14 regressed. The mean advantage was 1.35 points [+0.57, +2.15]. It was positive at all three widths and met the primary criteria.",
    )
    y = b.two(
        y + 12,
        (
            "Using the same estimates",
            "With identical predictions, allowing the focus to move gained 1.54 points [0.91, 2.19]. Against choosing the largest view first, the lead shrank to 0.33 [-0.11, 0.80].",
        ),
        (
            "If each view is independent",
            "The predicted objective improved slightly. Actual recovery fell by four hits. On 686 questions, at least one word from an earlier view vanished.",
        ),
    )
    y = b.callout(
        y + 8,
        "What a larger view still misses",
        "299 questions have no matching phrase in the supplied text. On another 375 the phrase fits at 224 words but the reader missed it. Showing more context is useful only when we can find it.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "guten_test_criteria.csv   /   guten_test_outcomes.csv   /   Paired 95% intervals over 10,000 book resamples"
    )


def view_grid(b):
    y = b.section(
        "seek_grid",
        TOPIC + "05",
        "Finer than sixteen words",
        "Keep the amount of visible text fixed. Change how precisely the reader can place it. A better numerical solution can still move a real phrase out of the picture.",
        1,
    )
    y = b.heading(y, "1   /   Change where the view can start")
    grid = [["Legal starts", "At 48", "At 112", "At 224", "Hits", "Seconds"]]
    for k, t, name in [
        ("grid16", "grid16", "Every 16 words"),
        ("grid4", "grid4", "Every 4 words"),
        ("plan_mix_wide", "sparse", "Every word"),
    ]:
        d = row("guten_test_outcomes", method=k)
        grid.append(
            [
                name,
                *[f"{int(d[j]):,}" for j in ("short", "mid", "long", "hits")],
                f"{float(row('guten_timing_summary', mode=t)['seconds']):.4f}",
            ]
        )
    y = b.table(y, [U - 337, 65, 66, 74, 63, 69], grid, emph=(3,), height=24)
    y = b.par(
        y + 21,
        "The finer grid always allowed the previous choice, so the optimized prediction never decreased. Compared with 16-word spacing, the exact solution gained 146 matches and lost 43. The final change from four to one lost three on net at the largest width.",
    )
    y = b.heading(
        y + 14,
        "2   /   Change the precision of the equation",
        "We separately learned how far the start and end of an actual supporting phrase tend to lie from a proposed answer. For these widths, 251 combinations of endpoints exactly preserved the containment scores of 500 combinations. Other widths may require more.",
    )
    y = b.par(
        y + 7,
        "Approximating the distribution with K quantiles limits the absolute error of each predicted score to 1/K for unit mass. We tested the effect on actual phrases.",
    )
    data = [
        ["Quantiles", "4", "16", "64", "256", "Exact"],
        ["Hits out of 5,400", "2,327", "2,523", "2,513", "2,541", "2,540"],
    ]
    y = b.table(y + 2, [U - 331, 70, 62, 69, 67, 63], data)
    y = b.heading(
        y + 27,
        "3   /   Ask a model for different evidence",
        "We kept the original short list and removed the answer location and uncertainty. That cost 122 hits. Removing the field features after search actually gained eight. These changes affect the input, unlike increasing the precision of the solver.",
    )
    y = b.note(
        y + 8,
        "The empirical offset distribution above is a separate control. The selected model estimates punctuation boundaries independently for each request and keeps up to 256 possible phrases. Times cover the numerical choice only.",
    )
    b.stop(y)
    b.foot("guten_test_levels.csv   /   guten_resolution.csv   /   THEORY.md sections 785 to 789")


def book_clock(b):
    y = b.section(
        "seek_clock",
        TOPIC + "06",
        "Which operation got faster?",
        "On 60 books we verified every winning address and integer score by scanning 709,551,270 possible starts. We could reproduce the entire result from just 747,721 change points.",
        2,
    )
    y = b.heading(y, "Two different ways to skip work")
    table = [
        ["Stage", "Dense samples", "Exact sparse", "Dense time", "Sparse time"],
        ["Find likely locations", "362,493,660", "11,034,215", "5.374 s", "0.255 s"],
        ["Plan the displays", "709,551,270", "747,721", "3.573 s", "0.087 s"],
    ]
    y = b.table(y, [U - 343, 102, 92, 76, 73], table, height=28)
    y = b.note(
        y + 15,
        "Locations use 100 books and 3,000 questions. Displays use 60 test books and 1,800 questions. Each pair of times compares like computation on the same inputs. Do not add across rows.",
    )
    y = b.heading(
        y + 14,
        "First find the strongest clues",
        "A sparse exact search gave all 4,323,000 region maxima and their original addresses. Its 21.10× speedup fell to 1.30× after including preparation and the search index. Embeddings and rerankers are separate.",
    )
    y = b.heading(
        y + 12,
        "Then select a small view and two expansions",
        "The model generated 460,075 nonzero hypotheses on 7,891,523 words. Sorting endpoints and following changes took 87.47 ms for the entire test panel. Dense scanning of every start with sliding maxima took 3,573 ms. The speed ratio was 40.85× over six balanced rounds.",
    )
    y = b.two(
        y + 16,
        (
            "What we can store",
            "Three 32-bit start addresses per question need 21,600 bytes. This assumes known book, widths and order. The interval inputs used 7,361,200 bytes in working memory.",
        ),
        (
            "What the reader sees",
            "Extracting 5,400 screens took 18.32 ms for 6,836 segments and 3,913,435 bytes. That measures copying the text in memory. It excludes transport and rendering.",
        ),
    )
    y = b.callout(
        y + 10,
        "Why the speed ratio has a boundary",
        "It is inexpensive to move the window once we know the likely phrases. We still have to pay for preparing the book, interpreting the new question, finding evidence and estimating its extent.",
    )
    b.stop(y)
    b.foot(
        "guten_sampling.csv   /   guten_timing_summary.csv   /   Medians including construction of the event lists"
    )


def possibility(b):
    y = b.section(
        "seek_possible",
        TOPIC + "07",
        "What could be hiding here?",
        "A 96-word region is too large to fit in a 48-word view. A single word inside it could still be the entire reason for opening that view. How do we account for what we have yet to read?",
        0,
    )
    y = b.heading(
        y,
        "Two numbers for each unanswered region",
        "Before each neural read we know where a possible phrase is centered and have a cap on its score. We deliberately restrict the paid model to this cap. The guarantee applies to this bounded model. We test separately what the cap changes.",
    )
    y += 5
    x = L + 129
    w = (U - 144) / 260
    for j, (tag, start, width, fill) in enumerate(
        [
            ("224 words", 10, 224, TEAL),
            ("112 words", 49, 112, TEAL),
            ("48 words", 68, 48, TEAL),
            ("Unread region", 104, 96, RUST),
        ]
    ):
        h = y + j * 26
        b.label(L, h + 11, tag, 9.7, BOLD, fill)
        b.box(x + start * w, h, width * w, 13, fill)
    h = x + 110 * w
    b.line(h, y - 6, h, y + 98, MID, 1.05)
    for i in range(4):
        b.dot(h, y + 6.5 + i * 26, 3.2, "#FFFFFF")
    y = b.note(
        y + 119,
        "A phrase at the marked word fits in all three views. The entire uncertain region need not be visible. The example uses the same widths as the test.",
    )
    y = b.heading(
        y + 13,
        "An exact upper bound for these unknowns",
        "For each possible plan, give an unread region its maximum value in every view it touches. This can actually happen. Put the entire mass on one word where the region meets the narrowest of those views. The wider ones contain it too.",
    )
    y = b.two(
        y + 14,
        (
            "When to stop",
            "Maximize this optimistic value together with known evidence. Use the earliest optimum. If no unpaid region contributes, that plan and its scores are fixed for every allowed completion.",
        ),
        (
            "When to look again",
            "If a positive contribution is still unpaid, the most optimistic response and a zero response disagree on the plan or score. Pay for the largest active contribution. Repeat.",
        ),
    )
    y = b.callout(
        y + 8,
        "What this proof assumes",
        "It requires independent unknown responses with a fixed result for each requested observation. It asks for numerical scores as well as positions. A reader requiring only an acceptable display might stop sooner.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "GUTEN-INSPECTION.md   /   THEORY.md sections 790 to 792   /   The cap was selected on 16 validation books"
    )


def hindsight(b):
    y = b.section(
        "seek_bound",
        TOPIC + "08",
        "How much can foresight save?",
        "Even a reader told the hidden observations in advance would need 17.72% of the neural input to prove the same bounded answer. The adaptive reader used 17.83%.",
        2,
    )
    y = b.heading(y, "Exactly the same 1,800 results with fixed predictions")
    data = [
        ["Reading order", "Regions", "Input positions", "Share"],
        ["All regions", "57,600", "9,029,010", "100%"],
        ["Fixed order, stop at a certificate", "33,975", "5,323,581", "58.96%"],
        ["Choose the next region", "10,312", "1,609,839", "17.83%"],
        ["Best certificate in hindsight", "10,267", "1,599,814", "17.72%"],
    ]
    y = b.table(y, [U - 247, 74, 105, 68], data, height=25, emph=(3,))
    y = b.note(
        y + 15,
        "The fixed order can check after 1, 2, 4, 8, 16 or 32 regions. Input counts each passage and repeated question. They exclude padding, setup and selection. The last row is a bound unavailable to a working reader.",
    )
    y = b.heading(
        y + 12,
        "What makes an inspection compulsory?",
        "An unread region can affect the final score if it overlaps the largest winning view. It can also threaten that winner if its cap is high enough. Those tests alone force 1,330,109 positions. But two smaller possible claims could win together.",
    )
    y = b.par(
        y + 7,
        "For every proposed purchase, solve the optimistic problem again. If a rival can still win, the reader must pay for at least one of the regions that would reduce that rival’s claim. Branch on those regions and discard choices already costing more than a known solution.",
    )
    y = b.two(
        y + 15,
        (
            "Second calculation",
            "A separate search kept only local overlap patterns. It visited 80,628 states in all, at most 150 per request. It confirmed the minimum and verified all 3,600 recorded paths.",
        ),
        (
            "How close we came",
            "The adaptive order already attained minimum cost on 1,597 questions. It overspent by only 10,025 positions in total, or 0.63% of the minimum.",
        ),
    )
    y = b.callout(
        y + 6,
        "The conclusion depends on the promise",
        "Under this particular proof obligation, changing the order alone has little room left. An alternative can change the model, obtain better bounds, or answer without reproducing every numerical score.",
    )
    b.stop(y)
    b.foot(
        "guten_test_ins_bound.csv   /   guten_certificates.csv   /   THEORY.md sections 793 to 795"
    )


def matched_work(b):
    y = b.section(
        "seek_budget",
        TOPIC + "09",
        "Does choosing each read help?",
        "The adaptive reader scored 50.67% on complete evidence. Given the same mean input, the best mixture of fixed reading rules reached 50.19%. A real gain, but a small one.",
        2,
    )
    y = b.heading(
        y,
        "Allow more surprise after a neural observation",
        "Convert a cheap location score s to a cap by adding a fixed allowance, then applying a positive increasing transformation with saturation. A larger allowance lets an unexpected observation become more important. It makes the proof more expensive.",
    )
    cells = [["Allowance", "Reads", "Per request", "Share of input", "Complete hits"]]
    for k in ("0", "1", "2", "3", "4", "6", "none"):
        m = "choose_cap" + k if k != "none" else "choose_unbounded"
        d = row("guten_test_inspection", method=m)
        cells.append(
            [
                k,
                f"{int(d['reads']):,}",
                f"{float(d['mean']):.2f}",
                f"{float(d['fraction']):.2%}",
                f"{int(d['hits']):,}",
            ]
        )
    y = b.table(y + 2, [U - 395, 80, 96, 109, 110], cells, height=21.5, emph=(3,))
    y = b.note(
        y + 15,
        "The validation rule selected allowance two. It changed 20 questions from the uncapped version, gaining ten matches and losing six. A gain of 0.074 points had a 95% interval of -0.111 to +0.259.",
    )
    y = b.heading(
        y + 11,
        "Give fixed policies the same mean number of tokens",
        "Let a rival choose any mixture of 72 fixed rules. Its choice may use a random draw but cannot depend on the question. A probability sum and one expected cost constraint allow an optimum using at most two rules. Rechoose the best pair on every sample of books.",
    )
    y = b.par(
        y + 6,
        "The best mix read five or seven regions by initial relevance, then filled the others from punctuation and location estimates. Adaptive decisions gained 0.479 percentage points [+0.048, +0.828]. We resampled the 60 books 10,000 times in pairs.",
    )
    y = b.callout(
        y + 8,
        "What this comparison leaves out",
        "Buying one region at a time can require many small batches. Filling every other region with cheap language features takes time too. Only an actual service comparison measures the effects together.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "guten_test_ins_limits.csv   /   guten_test_ins_mix.csv   /   The original full-information plan found 22 more hits"
    )


def waiting(b):
    y = b.section(
        "seek_live",
        TOPIC + "10",
        "The cost of a new question",
        "We ran ten readers on every test book. Each saw the same 30 questions and paid for fresh embeddings, search, predictions, selection and actual text delivery. No question results were shared.",
        2,
    )
    y = b.heading(y, "All sixty books, one balanced timing per reader and book")
    items = [["Reader", "Reads", "Hits", "Seconds", "Within 1 pt"]]
    for m, label in [
        ("choose", "Choose one at a time"),
        ("parallel", "All active regions"),
        ("bounded", "Full bounded model"),
        ("read32", "Original 32"),
        ("read8", "Original 8"),
        ("read4", "Original 4"),
        ("read2", "Original 2"),
        ("initial", "Punctuation only"),
        ("prior6", "Six, fill the rest"),
        ("prior3", "Three, fill the rest"),
    ]:
        d = row("guten_live_summary", method=m)
        items.append(
            [
                label,
                f"{int(d['pairs']):,}",
                f"{int(d['hits']):,}",
                f"{float(d['seconds']):.2f}",
                "Yes" if int(d["qualifies"]) else "No",
            ]
        )
    y = b.table(y, [U - 309, 76, 68, 80, 85], items, emph=(1, 5), height=20.7)
    y = b.note(
        y + 16,
        "The eligibility floor is one point below full bounded recovery. Eight fixed reads cleared it by just one hit. Figures measure throughput on already open books. A complete answer here means displaying evidence.",
    )
    y = b.two(
        y + 15,
        (
            "Against all 32",
            "Time improved 3.72× [3.61, 3.83]. Changing batch shapes moved ten starts on eight questions. All the marks stayed the same. Exactness assumes identical model observations.",
        ),
        (
            "Against the fastest eligible",
            "The advantage was 1.08× [1.05, 1.44] after reselecting the control in every paired sample. The 2× challenge failed. The adaptive model call alone took 34.87 seconds.",
        ),
    )
    y = b.par(
        y + 8,
        "With 13.08 seconds for opening indexes, the ratio against eight fell to 1.066×. With another 3,720.75 seconds to embed the books it became 1.0013×. Original segmentation and model training are separate.",
    )
    y = b.callout(
        y + 4,
        "Where to look next",
        "Three neural predictions cost less than eight. Filling the rest with inexpensive predictions used 41.36 seconds of host work. Delay that work too, and give the same option to the fixed readers.",
    )
    b.stop(y)
    b.foot(
        "guten_live_summary.csv   /   guten_live_limits.csv   /   guten_live_origin.csv   /   GUTEN-TIMING.md"
    )
