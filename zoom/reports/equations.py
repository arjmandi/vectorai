"""What the coefficients contain, how to read them and when more precision helps."""

import math

from .layout import BOLD, DARK, LINE, MID, MONO, RUST, TEAL, L, R, U, row


def portable(b):
    y = b.section(
        "portable",
        "P   /   A book without the original network      01",
        "Can I start with my own book?",
        "Give the writer an edition and its chapter boundaries. It can build an offline record with no trained weights. On 17 books it stored 1,757,945 words with source positions and plans for how to expand each view.",
        0,
    )
    y = b.heading(y, "A choice between two writers")
    y = b.table(
        y,
        [U - 218, 65, 84, 69],
        [
            ["Test", "Source", "No diffusion", "Learned"],
            ["Find a chapter by its synopsis", "90.54%", "90.54%", "91.97%"],
            ["Only its first 24 words", "54.02%", "54.02%", "51.68%"],
            ["Book overview, ROUGE-L", "12.14", "12.08", "14.32"],
            ["Chapter overview, ROUGE-L", "12.08", "12.06", "13.93"],
        ],
        height=25,
        emph=(2,),
    )
    y = b.note(
        y + 15,
        "Equal title weights. We had 949 synopsis queries from 467 aligned chapters in 15 titles. With full descriptions, the source index found 822 and the trained index 830. The search uses separate word scores.",
    )
    y = b.heading(y + 19, "How much space does a reading plan need?")
    for name, value, color in [
        ("Raw source", 9906641, DARK),
        ("Compressed text", 3780155, MID),
        ("Source and plans", 4999432, TEAL),
        ("Trained alternative", 5212363, RUST),
    ]:
        b.label(L, y + 12, name, 9.25, limit=115)
        b.box(L + 122, y + 2, 286, 13, LINE)
        b.box(L + 122, y + 2, 286 * value / 9906641, 13, color)
        b.label(R, y + 12, f"{value:,}", 9.35, MONO, DARK, "right")
        y += 23
    y = b.note(
        y + 9,
        "Bytes across all 17 volumes. Chapter search adds 21,367 bytes for either method. The trained alternative has another 1,519,733 bytes of shared predictors. The source index rebuilds its dictionary when it opens.",
    )
    y = b.callout(
        y + 14,
        "An error in the first containment check",
        "I initially opened the protected order without applying its chapter limit. One book showed 617 words when four chapters could hold only 576. With the limit supplied, the reader withheld 41 words. All 1,401 chapter views per writer retained the relevant parent sentences and fit.",
        warm=True,
    )
    b.label(
        L,
        y + 22,
        "Start with a manuscript     /     CATALOG.md and REPRODUCE.md, section DB",
        9.25,
        BOLD,
        TEAL,
    )
    b.stop(y + 23)
    b.foot("evidence/PORTABLE.md   /   portable_test_score.csv   /   portable_test_storage.csv")


def response(b):
    y = b.section(
        "response",
        "P   /   A book without the original network      02",
        "Can a field tell two books apart?",
        "Give the same question to two books. A memory that returns a typical response could seem accurate while missing the difference between the stories. We measured how well a compact equation preserves that difference.",
        1,
    )
    y = b.heading(y, "The question supplies a direction")
    y = b.par(
        y,
        "For each query vector, score a key by its dot product with the query divided by the square root of the head width. Start each key with a positive weight. As the query grows stronger, each weight grows at a rate proportional to its advantage over the current mean score.",
    )
    y = b.par(
        y + 3,
        "The answer is an average of the values under these changing weights. Its rate of change is a covariance. We trained the keys and weights with and without examples of this derivative. Both versions have the same direct calculation at read time.",
    )
    y = b.heading(y + 13, "Relative error on the responses of Alice and Oz")
    y = b.table(
        y,
        [U - 254, 65, 59, 130],
        [
            ["Measurement", "Direct", "Field", "Reduction, points"],
            ["Ordinary, response", "7.30%", "6.64%", "0.66 [0.59, 0.74]"],
            ["Ordinary, difference", "11.82%", "10.94%", "0.88 [0.75, 1.03]"],
            ["Doubled, response", "18.83%", "17.00%", "1.84 [1.68, 1.99]"],
            ["Doubled, difference", "23.07%", "21.34%", "1.73 [1.54, 1.92]"],
        ],
        height=24,
        emph=(2, 4),
    )
    y = b.note(
        y + 13,
        "847 token queries from 72 questions. All 12 heads applied to both books. Relative vector norm, adjusted paired intervals on whole questions. The earlier studies used these books.",
    )
    y = b.two(
        y + 17,
        (
            "What fits in 399,360 bytes?",
            "Each head has 128 keys, weights and values. The record is 139 or 187 times smaller than the original half-precision K and V in this virtual layer. It excludes text and the query encoder.",
        ),
        (
            "What cost more?",
            "Observing derivatives uses extra arithmetic. The derivative search also had more alternatives. Refitting only the outputs on those learned keys reduced ordinary error further to 6.19%.",
        ),
    )
    y = b.note(
        y + 8,
        "MiniLM read short passages independently. We then let a query attend to every position in one book. This additional operation differs from a model trained to read a complete novel in one context.",
    )
    b.stop(y)
    b.foot(
        "evidence/TANGENTS.md   /   tangent_pairs.csv   /   tangent_inventory.csv   /   Theory 405-406"
    )


def pins(b):
    y = b.section(
        "pins",
        "P   /   A book without the original network      03",
        "What could an equation retain exactly?",
        "Choose any finite list of query directions and strengths. In exact arithmetic, at most four entries per choice suffice to preserve the response, its normalization and both of their derivatives. The values may have to be very large.",
        1,
    )
    y = b.heading(y, "How the construction works")
    for number, line in [
        (
            "01",
            "For each chosen direction record the exponential weights and their derivatives. With 32 probes this gives 64 rows. Reserve a basis of at most 64 columns to reproduce every requested value coordinate.",
        ),
        (
            "02",
            "Retain part of the positive mass at each basis position. Express the remaining mass as a positive sum of at most 64 columns. A linear dependence lets us drop one redundant column at a time.",
        ),
        (
            "03",
            "Solve for the value coordinates on the basis. Preserving the unnormalized response and mass together preserves their ratio. Keeping their derivatives also preserves its derivative.",
        ),
    ]:
        b.label(L, y, number, 9.3, MONO, TEAL)
        y = b.par(y, line, L + 32, U - 32, 10.15, 14.4) + 9
    y = b.heading(y + 9, "The result on different questions")
    y = b.table(
        y,
        [U - 194, 94, 100],
        [
            ["Fit with 128 rows or fewer", "Ordinary", "Doubled"],
            ["Exact at 32 calibration points", "30.28%", "117.20%"],
            ["Use the remaining freedom to adapt", "12.96%", "47.11%"],
            ["Release the response equalities", "9.03%", "20.82%"],
            ["Learn keys with the derivative", "6.64%", "17.00%"],
        ],
        height=24,
        emph=(1, 4),
    )
    y = b.note(
        y + 13,
        "Relative vector error. The exact construction used 110 to 127 entries per head. The largest observed coordinate error on the selected probes was below 3.3 × 10^-13 before rounding. Fitted values reached magnitude 218.",
    )
    y = b.callout(
        y + 17,
        "Why the exact result cannot cover every possible question",
        "If the complete normalization function is required on an open set, exponentials of different projected keys are linearly independent along a generic direction. An exact finite sum of this form generally needs all distinct keys.",
        warm=True,
    )
    b.stop(y)
    b.foot("evidence/TANGENTS.md   /   tangent_pins_precision.csv   /   Theory 407-408")


def mesh_limit(b):
    y = b.section(
        "meshLimit",
        "P   /   A book without the original network      04",
        "When a finer mesh stops helping",
        "The original book and the compact equation give two different reference answers. We increased the number of integration steps 256 times. The solution converged accurately to the compact equation.",
        2,
    )
    y = b.heading(y, "Relative error at ordinary query strength")
    left, right = L + 63, R - 12
    top = y + 9
    for level, s in (
        (2, "100%"),
        (0, "1%"),
        (-2, "0.01%"),
        (-4, "0.0001%"),
        (-6, "10^-6%"),
        (-8, "10^-8%"),
    ):
        pos = top + 17.6 * (3 - level)
        b.label(left - 9, pos + 3, s, 8.35, MONO, MID, "right")
        b.line(left, pos, right, pos, LINE, 0.65)
    anchors = {k: [] for k in ("source", "solver")}
    for j in range(9):
        x = left + (right - left) * j / 8
        data = row("tangent_resolution", book="all", strength=1, method=f"fixed{2**j}")
        b.label(x, top + 211, str(2**j), 8.65, MONO, MID, "center")
        for k in anchors:
            anchors[k].append((x, top + 17.6 * (3 - math.log10(float(data[k]) * 100))))
    for key, color, label, offset in [
        ("source", RUST, "Error against original attention", 0),
        ("solver", TEAL, "Error against compact equation", 241),
    ]:
        for i, (x, pos) in enumerate(anchors[key]):
            if i:
                b.line(*anchors[key][i - 1], x, pos, color, 1.8)
            b.box(x - 2.2, pos - 2.2, 4.4, 4.4, color)
        b.box(L + offset, top + 230, 10, 3, color)
        b.label(L + offset + 16, top + 235, label, 9, BOLD, color)
    y = b.note(
        top + 256,
        "Horizontal axis shows integration steps per query. Each horizontal guide is a factor of 100 below the previous one. One marker aggregates the results of 20,328 calculations in 12 attention heads.",
    )
    y = b.two(
        y + 20,
        (
            "A more precise answer",
            "At eight steps the solver error was 0.0894%. By 256 steps it was under 0.000001%. Error against the original attention was 6.63% and 6.64% at those settings.",
        ),
        (
            "The same weak citation",
            "Rank by the cosine of mean responses. The 128-entry model found evidence for 3 of 72 questions in the top three. Even the full operation found only four. Original hidden states found 42.",
        ),
    )
    y = b.callout(
        y + 14,
        "An adaptive stop can certify precision while doing more work",
        "At a tolerance of 0.001 in total variation the solver stopped at 8.17 steps on average. Its attempts took 5.98 repeated squarings. A fixed 16-step calculation met the bound in four squarings. Direct evaluation remains available.",
    )
    b.stop(y)
    b.foot(
        "evidence/TANGENTS.md   /   tangent_resolution.csv   /   tangent_retrieval.csv   /   Theory 409-410"
    )


def bearings(b):
    y = b.section(
        "bearings",
        "P   /   A book without the original network      06",
        "Where in the book is the answer?",
        "Give every paragraph a variable. Add it to the scores of the tokens inside. Take the log of the sum of the exponentiated scores. Its derivative in each paragraph variable equals that paragraph's share of attention.",
        2,
    )
    y = b.heading(y, "Locating evidence for 406 questions on four novels")
    items = [["Passage ranking", "Hit in 3", "All in 8", "Words in 8"]]
    for k, label in (
        ("native_mass_t1_flat", "Original query and key projections"),
        ("pooled", "Mean hidden states"),
        ("bm25", "BM25 word search"),
        ("v_log_t05_idf", "Same V projection on both sides"),
        ("hidden_log_tmax_idf", "Best token match in hidden states"),
        ("old_local", "Earlier trained reranker"),
    ):
        a = row("bearings_quality", book="pooled", subset="all", method=k)
        items.append(
            [
                label,
                *(str(round(float(a[j]) * 406)) for j in ("any3", "complete8")),
                f"{float(a['words8']):,.0f}",
            ]
        )
    y = b.table(y, [U - 221, 64, 69, 88], items, emph=(4,), height=25)
    y = b.note(
        y + 14,
        "Hit means at least one marked paragraph. All means that each of the marked paragraphs occurs in the first eight. The last column gives the average number of words in those eight passages.",
    )
    y = b.two(
        y + 22,
        (
            "Why only eight hits?",
            "The original layer compared tokens inside short blocks. Here its queries came from a question and its keys from a separate book. Large paragraphs also collect more total weight.",
        ),
        (
            "What changed in the V rule?",
            "We used the same value projection to describe each side. We scored each paragraph by a log average of exponentials, weighted rare question words more, and kept the addresses.",
        ),
    )
    y = b.par(
        y + 11,
        "We chose the rule on two different books. Its strength changes how much the best local match matters. With this choice the reader completed 140 questions. Doubling the strength raised that to 143 at the cost of 410 more words on average. Taking the maximum reduced it to 117.",
    )
    y = b.callout(
        y + 8,
        "Finding a scene leaves a second problem",
        "Of 105 questions with four marked sources, the V rule found at least one source in three for 83 questions. It found all four in eight just once. The trained reader did so three times.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "evidence/BEARINGS.md   /   bearings_quality.csv   /   bearings_pairs.csv   /   Theory 411-412"
    )


def compass(b):
    y = b.section(
        "compass",
        "P   /   A book without the original network      07",
        "A record for finding a paragraph",
        "The V reader starts with a different vector for every word occurrence. We substituted one shared table, a compressed stream of token codes and a short correction per paragraph. Only the new question needs the original encoder.",
        1,
    )
    y = b.heading(y, "What changes if the original V arrays are unavailable?")
    lines = [["Reader", "Error", "Same at 8", "Hit in 3", "All in 8"]]
    for k, label in (
        ("reference", "Full V arrays"),
        ("vector", "Fitted paragraph vector"),
        ("other", "Maximum with correction"),
        ("field", "Selected finite strength"),
        ("raw_tilt", "No correction"),
        ("tilt_slope", "Match initial slope"),
        ("tilt_angular", "Slope and mean curvature"),
    ):
        r = row("compass_scores", book="pooled", subset="all", reader=k)
        lines.append(
            [
                label,
                *(f"{float(r[j]):.2%}" for j in ("error", "overlap")),
                *(str(round(float(r[j]) * 406)) for j in ("any3", "complete8")),
            ]
        )
    y = b.table(y, [U - 275, 64, 83, 64, 64], lines, height=24.5, emph=(4,))
    y = b.note(
        y + 14,
        "Error compares all paragraph scores after subtracting their mean for each question. Same at 8 measures the average fraction of addresses retained, ignoring order. The last two columns count questions out of 406.",
    )
    y = b.heading(y + 18, "The price of the shared dictionary")
    sums = [
        ("Original V arrays", 412566528, DARK),
        ("Dictionary, basis and four records", 26199675, TEAL),
    ]
    for name, value, color in sums:
        b.label(L, y, name, 9.3, BOLD, color)
        b.label(R, y, f"{value:,} bytes", 9.6, MONO, color, "right")
        b.box(L, y + 7, U, 8, LINE)
        b.box(L, y + 7, U * value / sums[0][1], 8, color)
        y += 35
    y = b.note(
        y - 2,
        "The four records alone cost 1,578,385 bytes. Paying for the dictionary and basis once reduces the factor from 261.39 to 15.75. Both comparisons exclude the source text and encoder.",
    )
    y = b.callout(
        y + 9,
        "Closer scores left more gaps in the evidence",
        "The selected fit passed the 20% error test but missed the 80% retention target. It completed 123 questions. The curvature correction completed 139, despite having higher numerical error.",
    )
    b.stop(y)
    b.foot(
        "evidence/COMPASS.md   /   compass_choices_test.csv   /   compass_scores.csv   /   Theory 413-416"
    )


def carriers(b):
    y = b.section(
        "carriers",
        "P   /   A book without the original network      08",
        "How much can a rare word change?",
        "The earlier dictionary had seen 5,942 types. On four books the rest received 38% to 42% of the weight in questions. We gave all 30,522 token types eight contexts in two different books and recorded the encoder's responses.",
        1,
    )
    y = b.heading(y, "What did the transfer keep and lose?")
    for x, v, s, c in (
        (L, "322", "questions with a hit in each reader's tally", DARK),
        (L + U / 3, "14", "lost all hits among the first three passages", RUST),
        (L + 2 * U / 3, "14", "other questions gained their first hit", TEAL),
    ):
        b.stat(x, y + 8, v, s, w=U / 3 - 14, color=c)
    y = b.par(
        y + 76,
        "Identical headline counts concealed 28 changes in whether the reader found a source. The answers also changed at eight passages. Eight questions gained a complete set and nine lost one. The total fell from 140 to 139.",
    )
    y = b.heading(y + 18, "Hold the 16-bit format constant")
    items = [["Setting", "Error", "Same at 8", "All in 8"]]
    for k, label in (
        ("drop_dict", "Use the old word table"),
        ("swap_panel", "Use ordinary calibration words only"),
        ("field", "New choice with half the probes from this book"),
        ("maximum", "Selected maximum with a correction"),
    ):
        r = row("carriers_scores", book="pooled", subset="all", reader=k)
        items.append(
            [
                label,
                *(f"{float(r[j]):.2%}" for j in ("error", "overlap")),
                str(round(float(r["complete8"]) * 406)),
            ]
        )
    y = b.table(y, [U - 208, 62, 81, 65], items, height=26, pt=9.25, emph=(3,))
    y = b.note(
        y + 14,
        "The chosen table averaged the observed occurrences and eight new responses per type. We gave 32 times as much weight to paragraphs in the first eight for each practice direction. We chose the rule on 72 questions in two other books.",
    )
    y = b.callout(
        y + 12,
        "How confidently can we say the originals were preserved?",
        "The estimated loss in completion was 0.25 points. The adjusted interval ran from a 2.71-point gain to a 3.20-point loss. With 23.32% error and 70.57% address retention, we missed both numerical targets.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "evidence/CARRIERS.md   /   carriers_pick.csv   /   carriers_scores.csv   /   Theory 417-419"
    )


def rays(b):
    y = b.section(
        "rays",
        "P   /   A book without the original network      05",
        "How far does the derivative help?",
        "For the same number of products with the original values, a direct reader could see twice as many directions. Derivative training helped near ordinary strength. The direct reader led as we increased the strength of the query.",
        1,
    )
    y = b.heading(y, "Relative attention error on four additional books")
    top = y + 5
    left, right = L + 38, R - 11
    for p in (0, 5, 10, 15, 20, 25):
        yp = top + (25 - p) * 5.85
        b.label(left - 8, yp + 3, f"{p}%", 8.75, MONO, MID, "right")
        b.line(left, yp, right, yp, LINE, 0.65)
    strengths = (0.5, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5)
    for t in strengths:
        x = left + (right - left) * (t - 0.5) / 2
        b.label(x, top + 162, f"{t:g}", 8.65, MONO, MID, "center")
    for rule, color, label, offset in (
        ("field256", TEAL, "Learned with derivatives", 0),
        ("direct", RUST, "More ordinary observations", 210),
    ):
        pts = []
        for t in strengths:
            val = float(row("rays_scores", rule=rule, strength=t)["relative"])
            pts.append((left + (right - left) * (t - 0.5) / 2, top + (25 - 100 * val) * 5.85))
        b.polyline(pts, color, 1.7)
        for x, yp in pts:
            b.dot(x, yp, 2.75, color)
        b.box(L + offset, top + 182, 11, 3, color)
        b.label(L + offset + 17, top + 187, label, 9, BOLD, color)
    y = b.note(
        top + 207,
        "Horizontal axis gives query strength. Each point compares the compact and complete responses across all four titles, 12 heads and 10,912 question-token directions. Lines join observations.",
    )
    y = b.two(
        y + 22,
        (
            "Ordinary query",
            "Response error fell from 7.14% to 5.62%. The estimated reduction was 1.53 points, with an adjusted interval of 1.50 to 1.55. Error in the difference between books fell from 13.02% to 10.70%.",
        ),
        (
            "Twice as strong",
            "Response error rose from 13.42% to 14.45%. The increase was 1.03 points, with an adjusted interval of 0.97 to 1.09. Error in the difference between books rose from 18.66% to 20.07%.",
        ),
    )
    y = b.callout(
        y + 12,
        "The original operation also failed to identify the book",
        "We summed the logs of mean attention weights before normalization. The full and compact readers picked This Side of Paradise for every question at both strengths. They were right 77 times out of 406. The nearest paragraph by hidden-state cosine identified the title 390 times.",
        warm=True,
    )
    b.stop(y)
    b.foot("evidence/RAYS.md   /   rays_scores.csv   /   rays_effects.csv   /   rays_origins.csv")


def widths(b):
    y = b.section(
        "recordWidths",
        "P   /   A book without the original network      09",
        "When fewer bits keep more detail",
        "At a fixed price, more paragraphs mean less room for each. We made the two practice books use exactly the widths affordable on each longer book. The new reader kept more coordinates and corrected the score after rounding.",
        1,
    )
    y = b.heading(y, "How many coordinates fit in a passage?")
    for _j, (book, label) in enumerate(
        (
            (24, "Sense and Sensibility"),
            (27, "Sherlock Holmes"),
            (32, "This Side of Paradise"),
            (41, "Anne of Green Gables"),
        )
    ):
        s = row("widths_geometry", book=book)
        b.label(L, y + 9, label, 9.3, BOLD, MID)
        for i, k in enumerate(("r16", "r4")):
            n = int(s[k])
            color = RUST if i == 0 else TEAL
            width = (U - 182) * n / 240
            b.box(L + 146, y - 3 + 10 * i, width, 6.6, color)
            b.label(L + 151 + width, y + 3 + 10 * i, str(n), 8.65, MONO, color)
        y += 30
    b.box(L, y, 10, 4, RUST)
    b.label(L + 16, y + 5, "16-bit coordinates", 9, BOLD, RUST)
    b.box(L + 146, y, 10, 4, TEAL)
    b.label(L + 162, y + 5, "4-bit coordinates", 9, BOLD, TEAL)
    y = b.heading(y + 36, "What reached the reader?")
    tab = [["Correction", "Error", "Same at 8", "Hits in 3", "All in 8"]]
    for k, label in (
        ("repeat", "Former 16-bit choice"),
        ("precision", "Change precision only"),
        ("unmatched", "Full fit on short books"),
        ("field", "Fit at affordable widths"),
        ("maximum", "Equally tuned maximum"),
        ("reference", "Original V arrays"),
    ):
        v = row("widths_scores", book="pooled", subset="all", reader=k)
        tab.append(
            [
                label,
                *(f"{float(v[j]):.2%}" for j in ("error", "overlap")),
                *(str(round(float(v[j]) * 406)) for j in ("any3", "complete8")),
            ]
        )
    y = b.table(y, [U - 280, 64, 80, 70, 66], tab, emph=(4,), height=23)
    y = b.note(
        y + 14,
        "Same at 8 is the share of the original set of eight addresses that the record retained. The final two columns count questions with at least one source in three or a complete evidence set in eight, out of 406.",
    )
    y = b.callout(
        y + 11,
        "Both numerical targets were reached on this panel",
        "All four records and the shared table occupied 26.20 MB versus 412.57 MB for the original V arrays. Six complete sets were gained and six lost. The adjusted interval of ±2.22 points still allows a loss larger than one point.",
    )
    b.stop(y)
    b.foot("evidence/WIDTHS.md   /   widths_scores.csv   /   widths_pairs.csv   /   Theory 419-421")


def shelves(b):
    y = b.section(
        "shelves",
        "P   /   A book without the original network      10",
        "What survived a hundredfold reduction?",
        "For 16 larger editions we replaced 4.40 GB of source vectors with 16.92 MB of records and a shared 24.62 MB table. A new question could search all the paragraphs in its assigned novel using only this memory and the question encoder.",
        1,
    )
    y = b.heading(y, "Two ways to ask whether the reader remembers")
    tab = [["Reader", "Same at 8", "Any at 3", "All at 8", "Words"]]
    for k, label in (
        ("reference", "Original value vectors"),
        ("raw_tilt", "Word table alone"),
        ("field", "Corrected record"),
        ("static_field", "Simpler question too"),
        ("late", "Late interaction"),
        ("trained", "Trained reranker"),
    ):
        v = row("shelves_scores", book="pooled", subset="all", reader=k)
        tab.append(
            [
                label,
                f"{float(v['overlap']):.2%}",
                *(f"{round(float(v[j]) * int(v['n'])):,}" for j in ("any3", "complete8")),
                f"{float(v['words8']):,.0f}",
            ]
        )
    y = b.table(y, [U - 262, 76, 64, 59, 63], tab, emph=(3,), height=24)
    y = b.note(
        y + 15,
        "Same at 8 measures overlap with the original eight addresses. The next columns count questions with one or more sources in three and every source in eight, out of 1,547. Words gives the mean length of eight passages.",
    )
    y = b.two(
        y + 21,
        (
            "Reproducing the score",
            "The centered error was 13.68%. Retention just cleared 80%, with an adjusted interval from 79.35% to 81.12%. The entire set stayed the same on 182 questions. Including the same question model and tokenizer reduces the storage factor from 105.94 to 33.80.",
        ),
        (
            "Preserving the answer",
            "Fourteen evidence sets appeared and thirteen disappeared. One of 404 questions needing four pieces had all four. Retaining a good approximation to this score still leaves a gap of 95 complete sets to the stronger trained reader.",
        ),
    )
    y = b.callout(
        y + 14,
        "Two editions turn a narrow pass into an open question",
        "We found that an edition labeled Billy Budd also contained Moby-Dick. Across 16 labels the adjusted lower limit for the change in completion was -0.97 points. Grouping by the 15 distinct works moved it to -1.06. A loss greater than our one-point tolerance is still plausible.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "evidence/SHELVES.md   /   shelves_scores.csv   /   shelves_sensitivity.csv   /   volume_editions.csv"
    )


def water(b):
    y = b.section(
        "water",
        "P   /   A book without the original network      11",
        "Which paragraphs can we safely skip?",
        "Suppose a question asks who found a letter. A name might match a paragraph so well that its average looks impressive. The reader also needs a match for the letter and the action. How good could those other matches possibly be?",
        1,
    )
    y = b.heading(
        y,
        "Give the unread passage every advantage",
        "A cheap pass computes a total match for each paragraph. The full score rewards balance between question terms. The best possible allocation initially gives each term the same amount. Looking up just a few likely matches can reveal that one term already accounts for too much of that total.",
    )
    y = b.par(
        y + 4,
        "Leave the known large amounts intact and share the remainder as evenly as possible. This gives an upper limit. Once eight checked passages beat it, skip that paragraph. A close contest keeps the reader working.",
    )
    y = b.heading(y + 17, "The same eight choices on all 1,547 new questions")
    tab = [["Known word types per term", "Opened", "Share", "Work", "With table"]]
    tab.append(["Full scan", "8,325,122", "100%", "100%", "100%"])
    for k, label in ((0, "Total only"), (1, "One type"), (4, "Four types")):
        v = row("water_long_audit", book="all", input="context", mode=k)
        tab.append(
            [
                label,
                f"{int(v['opened']):,}",
                *(f"{float(v[j]):.2%}" for j in ("candidates", "fraction", "combined")),
            ]
        )
    y = b.table(y, [U - 280, 81, 60, 61, 78], tab, emph=(4,), height=24)
    y = b.note(
        y + 15,
        "Work counts pair visits, list visits and reopened interactions. The last column also counts each shared 384-coordinate vector product once. The columns measure operations with different costs.",
    )
    y = b.callout(
        y + 13,
        "Why the smallest search took longer in the pilot",
        "On four familiar titles the version looking up four types took 1.623 seconds. A simpler adaptive pass took 1.179 and a tuned full scan 1.891. The 1.60-fold advantage fell to 1.07 once we included the common table preparation. These are totals for 1,624 calls, before question encoding.",
    )
    y = b.par(
        y + 22,
        "An independent check bounded rounding for both question modes. It proved set membership on 3,094 of 3,094 requests and the exact real-valued order on 3,090. Four close contests remained. All four finite orders matched a full calculation.",
    )
    b.stop(y)
    b.foot(
        "evidence/WATER.md   /   water_long_audit.csv   /   stream_times.csv   /   Theory 422-423"
    )
