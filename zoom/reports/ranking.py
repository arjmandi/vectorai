"""Differences among numerical error, acquisition and relevance on public queries."""

import numpy as np

from .charts import track
from .layout import (
    BOLD,
    DARK,
    LINE,
    MID,
    MIST,
    MONO,
    ROOT,
    RUST,
    SKY,
    SLATE,
    TEAL,
    L,
    R,
    U,
    row,
)


def survey(b):
    y = b.section(
        "survey",
        "H   /   Finding a useful observation      01",
        "Did the book model travel?",
        "We took the learned rules for matching words in books and applied them to 13 English search tasks. There were 649 queries. Each collection received equal weight.",
        3,
    )
    y = b.heading(y, "Ranking before any new human judgment")
    data = [["Method", "nDCG at 10", "MRR at 10", "Recall at 100"]]
    for k, name in [
        ("supplied", "Supplied BM25 order"),
        ("bekko", "Bekko, full width"),
        ("shimmer", "Shimmer"),
        ("combined_direct", "Book features, direct"),
        ("combined_pairs", "Book features, word pairs"),
        ("bge", "BGE-small with query instruction"),
        ("together_pairs", "Context and book features, pairs"),
        ("static_review32", "Static search, check 32"),
        ("hybrid_review16", "Hybrid search, check 16"),
    ]:
        r = row("nano", task="macro", method=k)
        data.append([name] + [f"{100 * float(r[z]):.2f}" for z in ("ndcg10", "mrr10", "r100")])
    y = b.table(y, [U - 260, 84, 82, 94], data, emph=(4, 9), height=22)
    y = b.note(
        y + 14,
        "Scores out of 100. nDCG rewards early relevant items relative to an ideal order. MRR averages the reciprocal of the first correct rank. Recall counts the share of relevant items in the first 100.",
    )
    y = b.two(
        y + 15,
        (
            "Where the formula failed",
            "Word pairs lost 0.98 points against the direct book model. The adjusted interval ran from -2.18 to +0.01. Adding context was more useful. We reproduced the 53.71 reported for Bekko.",
        ),
        (
            "When to stop refining",
            "At 256 numerical steps the adaptive 32M reader bought the same checks as at full precision. It took 1,048,576 to recover every rank. Even then it lost 1.38 points to a fixed mixture.",
        ),
    )
    y = b.callout(
        y + 7,
        "Give the evidence a better order",
        "With the same purchases, keeping the 32M reader's own scores moved nDCG from 62.67 to 64.74. The fixed mixture scored 64.05. This difference remains uncertain. The larger Ettin model was selected using NanoBEIR, which limits claims of independent transfer.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "evidence/NANOBEIR.md   /   nano.csv   /   nano_purchase_static_diff.csv   /   nano_purchase_static_mesh.csv"
    )


def forum(b):
    y = b.section(
        "forum",
        "H   /   Finding a useful observation      02",
        "What the actual reader cost",
        "The question asks for a duplicate forum post. The system can open any of 32 candidates. Across nine communities the buyer spent at most half the token price of opening the first 16 in each queue.",
        1,
    )
    y = b.heading(y, "10,901 queries against 378,480 documents")
    items = [["Method", "Reads", "nDCG", "Review", "Warm", "Cold"]]
    for key, tag in [
        ("full_8", "First 8"),
        ("full_16", "First 16"),
        ("full_32", "First 32"),
        ("direct", "Direct, four waves"),
        ("gradient", "Two integration points"),
        ("area", "Sixteen points"),
        ("field", "Neural field"),
        ("integral", "Predict integral only"),
        ("primary_prior", "Initial probability"),
    ]:
        z = row("forum_live_test", panel="nine", method=key)
        items.append(
            [tag, f"{float(z['pairs']):.2f}", f"{float(z['ndcg10']) * 100:.2f}"]
            + [f"{float(z[f]):,.2f}" for f in ("seconds", "warm", "cold")]
        )
    y = b.table(y, [U - 335, 55, 60, 67, 70, 83], items, emph=(7, 9), height=22.3)
    y = b.note(
        y + 14,
        "Reads per query. All times total seconds. Warm includes each query and search. Cold includes indexing, token preparation and startup. Earlier common stage costs were added to each measured review stage. The first three fixed depths have their own budgets.",
    )
    y = b.heading(y + 16, "Where 251.38 warm seconds went")
    z = row("forum_live_test", panel="nine", method="field")
    y = track(
        b,
        y + 2,
        [
            (k, float(z[t]), color)
            for k, t, color in [
                ("Read purchased pairs", "review_s", TEAL),
                ("Find candidates", "search", SKY),
                ("Price the inputs", "price_s", MID),
                ("Allocate reviews", "allocation_s", RUST),
            ]
        ],
        180,
        wide=160,
    )
    y = b.par(
        y + 3,
        "The final ordering took another 0.03 seconds. Removing the allocator entirely would recover less than 0.2% of warm time. A faster formula for the same purchases has a limited effect on the whole service.",
        pt=10.05,
        leading=14.7,
    )
    b.stop(y)
    b.foot(
        "evidence/FORUM.md   /   forum_live_test.csv   /   forum_index.csv   /   forum_tape_test.csv"
    )


def example_curve(b, y):
    from src.brush import Artist
    from src.harmonic import Curves

    with np.load(ROOT / "output/harmonic-numbers.npz", allow_pickle=False) as z:
        p = z["p"][:1]
        solver = Curves(32, z["a"], z["b"])
    net = Artist.load("field", ROOT / "output/brush/field.npz")
    t = np.linspace(0, 1, 201)
    g, _ = solver(p).read(t)
    pred = net.draw(p).gradient(t)
    left = L + 47
    right = R - 15
    height = 139

    def x(v):
        return left + (right - left) * v

    def yy(v):
        return y + height * (0.0215 - v) / 0.0055

    for v in range(16, 22):
        b.label(left - 9, yy(v / 1000) + 3, f"{v}", 8.6, MONO, SLATE, "right")
        b.line(left, yy(v / 1000), right, yy(v / 1000), LINE, 0.5)
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        b.label(x(v), y + height + 15, f"{v:g}", 8.7, MONO, SLATE, "center")
    for j, c in [(6, TEAL), (19, RUST)]:
        b.polyline([(x(v), yy(u)) for v, u in zip(t, g[0, :, j], strict=True)], c, 1.9)
        for v, u in zip(t[::10], pred[0, ::10, j], strict=True):
            b.dot(x(v), yy(u), 1.85, c)
    b.label(L, y - 12, "Extra value, thousandths", 8.8, BOLD, MID)
    for i, (tag, c) in enumerate([("Post 7", TEAL), ("Post 20", RUST)]):
        a = R - 143 + i * 75
        b.line(a, y - 15, a + 14, y - 15, c, 2)
        b.label(a + 19, y - 12, tag, 9.1, BOLD, c)
    b.label(
        (left + right) / 2,
        y + height + 32,
        "Probability that each rival has already been checked",
        9.1,
        BOLD,
        SLATE,
        "center",
    )
    return y + height + 51


def brush(b):
    y = b.section(
        "brush",
        "H   /   Finding a useful observation      03",
        "One network draws 32 curves",
        "Read each curve as the value of one more inspection. A post that is useful before any other checks may become less useful once another post has been read.",
        0,
    )
    y = b.heading(y, "Two candidates in the first English forum query")
    y = example_curve(b, y + 14)
    y = b.note(
        y,
        "The lines show exact rates under the assumed response law. Dots show estimates from a single neural pass. The model sees the same 32 prior probabilities. It has no access to the actual replies at this point.",
    )
    y = b.two(
        y + 15,
        (
            "A change of priority",
            "At the beginning post 7 adds 20.70 thousandths and post 20 adds 18.06. At the end post 20 is worth more. The exact curves cross near 0.62. The network predicts the switch near 0.73.",
        ),
        (
            "Integrate the benefit",
            "The areas are 18.40 and 17.88 thousandths respectively. The buyer divides those areas by the square root of the fee. The two reviews cost 73 and 146 tokens. Both were purchased.",
        ),
    )
    y = b.callout(
        y + 8,
        "What comes from AI",
        "A 6,992-parameter network emits 32 Bernstein coefficients for each candidate. The exact integral of its predicted curve is their mean. The source words are recoverable by address. No arrow image or attention matrix enters this computation.",
    )
    y = b.note(
        y + 13,
        "The rank model allows one marked site, possibly outside the list. Real relevance judgments can include several positives. The horizontal axis measures progress in inspection. It is independent of page location.",
    )
    b.stop(y)
    b.foot(
        "evidence/BRUSH.md   /   output/harmonic-numbers.npz, row 1   /   output/brush/field.npz   /   Theory 220-222"
    )


def grid(b):
    y = b.section(
        "grid_error",
        "H   /   Finding a useful observation      04",
        "What a finer drawing repairs",
        "We held the predicted curves fixed and integrated them with left endpoints. Taking more steps reduces the error of this operation. It cannot change which curves the network produced.",
        0,
    )
    items = [["Steps", "Integration error", "Price error", "Changed winners", "nDCG"]]
    for n in (1, 2, 4, 8, 16, 32, 64, 0):
        v = row("brush", panel="forums", method=f"left_{n}" if n else "field")
        items.append(
            [
                str(n) if n else "Analytic",
                f"{1e6 * float(v['quadrature_mae']):.2f}",
                f"{1e6 * float(v['mae']):.2f}",
                f"{int(float(v['winners'])):,}",
                f"{100 * float(v['ndcg10']):.3f}",
            ]
        )
    y = b.table(y, [U - 412, 118, 92, 128, 74], items, emph=(7, 8), height=23)
    y = b.note(
        y + 14,
        "Both errors are mean absolute deviations in millionths. Integration error uses the learned curve's exact integral. Price error compares with the true integral of the specified equation. Changed winners use the latter as reference across 10,901 searches.",
    )
    y = b.heading(y + 17, "Does training on the whole curve matter?")
    y = b.par(
        y,
        "In 12 matched pairs we fixed the architecture and initial parameters. One model learned just the integral. The other also learned rates at specified times. On the forums the rate targets lowered the average field error by about 70% and the integral error by 4.14%. The ranking gain was only 0.067 points.",
    )
    y = b.callout(
        y + 8,
        "The 64-step answer agreed more often than the analytic one",
        "It changed 79 winners rather than 83. A small numerical error can offset a model error. A more accurate solution of the learned equation need not be a better estimate of the original decision.",
        warm=True,
    )
    b.stop(y)
    b.foot("evidence/BRUSH.md   /   brush.csv   /   brush_matched_diff.csv   /   Theory 228")


def conserve(b):
    y = b.section(
        "conserve",
        "H   /   Finding a useful observation      05",
        "Make the parts add up",
        "Together the 32 predicted gains should equal the value of reading everything over reading nothing. On new extreme examples the uncorrected total missed by as much as 0.224.",
        2,
    )
    y = b.heading(y, "Pay for one reliable total")
    y = b.par(
        y,
        "We compute the true total under the assumed response law and the starting rate of each post. We find the closest set of predicted prices with this sum and within the allowable range for each post. Then we give each post a whole curve with its corrected integral.",
    )
    items = [["Input", "Original", "Same shift", "Full repair", "Direct, repaired"]]
    for key, label in [
        ("forums", "Forum searches"),
        ("ordinary", "Ordinary random"),
        ("adverse", "Gaps and ties"),
        ("two", "Two strong leaders"),
    ]:
        items.append(
            [label]
            + [
                f"{1e6 * float(row('conserve_integral', panel=key, method=k)['rmse']):,.1f}"
                for k in ("field", "field_offset", "field_full", "integral_full")
            ]
        )
    y = b.table(y + 3, [U - 374, 79, 91, 88, 116], items, emph=(3,), height=24)
    y = b.note(
        y + 14,
        "Root mean squared price error, in millionths. The last column applies the same repair to a network trained to predict integrals directly. Each of the last three rows contains 1,024 new numerical examples.",
    )
    y = b.heading(y + 16, "What finer observations tell us")
    y = b.par(
        y,
        "With a fixed forecast, measure the exact total after each of several equal intervals. Divide the discrepancy equally among all 32 sites within each interval. This signed correction can assign negative gains, but it isolates the effect of knowing the total more often.",
    )
    y = b.two(
        y + 15,
        (
            "The total curve improves",
            "On 288 forum examples, the error of the aggregate trajectory fell from 303.48 millionths with one constraint to 0.91 with 32. The integrated squared field error cannot increase on subdivision.",
        ),
        (
            "Individual errors can survive",
            "The final price error was 153.61 millionths at both levels. Equal shifts add up to the same final change at any resolution. Two posts can have opposite errors that no total can detect.",
        ),
    )
    y = b.note(
        y + 7,
        "The full repair reduced price RMSE on all forum inputs by 1.84%. The largest individual error rose on 3,554 questions. Absolute errors and top choices lack the squared-distance guarantee.",
    )
    b.stop(y)
    b.foot(
        "evidence/CONSERVE.md   /   conserve_integral.csv   /   conserve_path.csv   /   Theory 349-352"
    )


def harmonic(b):
    y = b.section(
        "harmonic",
        "H   /   Finding a useful observation      06",
        "A faster exact solution",
        "The first field network was 255 times faster than evaluating a much slower numerical reference. Replacing the reference twice brought that advantage down to 3.53 times.",
        1,
    )
    y = b.heading(y, "Sort possible scores once")
    y = b.par(
        y,
        "Each post has a known initial score and 16 possible scores after review. As we pass these scores in order, keep the probability distribution of how many posts rank above the threshold. A discrete Fourier transform makes a change at one post inexpensive.",
    )
    y = b.par(
        y + 6,
        "Accumulate the result over score height. Each post needs a payment only at its own possible scores. Sixteen sample points along the inspection path suffice to integrate each degree-31 rate exactly in real arithmetic.",
    )
    y = b.heading(y + 16, "Cost from priors to all 348,832 prices")
    data = []
    for k, name, color in [
        ("crossing", "Earlier exact crossing", SLATE),
        ("fixed16", "New exact calculation", TEAL),
        ("conserve", "Corrected neural field", SKY),
        ("fixed5", "Five numerical points", SLATE),
        ("field", "Neural field", SKY),
        ("fixed2", "Two numerical points", RUST),
    ]:
        data.append((name, float(row("harmonic_clock", panel="price", method=k)["seconds"]), color))
    y = track(b, y + 4, data, 4.35, wide=161)
    y = b.callout(
        y + 2,
        "A two-point shortcut challenged the reason to use AI",
        "Its mean absolute price error was 2.27 millionths, against 70.51 for the neural field. It was also faster. The neural method still produces a full curve in one pass. A two-point integral alone cannot do that.",
        warm=True,
    )
    y = b.note(
        y + 17,
        "Timings use the same nine communities, a single numerical thread and five shuffled repeats. The exact calculation was 5.64 times faster than crossing [5.61, 5.67]. Across 14,997 numerical problems the maximum discrepancy between these two methods was below 1.4 times 10 to the power -15.",
    )
    b.stop(y)
    b.foot(
        "evidence/HARMONIC.md   /   harmonic_clock.csv   /   harmonic_accuracy.csv   /   Theory 353"
    )


def precision(b):
    y = b.section(
        "precision",
        "H   /   Finding a useful observation      07",
        "Which questions need precision?",
        "Test whether uncertainty in the field could change any purchase. A hard queue budget couples the questions. A contender can overtake a selected post on a different question.",
        2,
    )
    b.box(L, y, U, 70, MIST)
    for i, (tag, value, detail) in enumerate(
        [
            ("START", "10,901", "Five points each"),
            ("RECHECK", "273", "Eight additional points"),
            ("FALLBACK", "0", "Full integration needed"),
        ]
    ):
        x = L + 14 + i * 166
        b.label(x, y + 15, tag, 8.2, MONO, SLATE)
        b.label(x, y + 39, value, 17.4, BOLD, DARK)
        b.label(x, y + 56, detail, 9.0, color=MID, limit=152)
        if i != 2:
            b.arrow(x + 107, y + 34, x + 132, y + 34, TEAL, 1.1)
    y = b.heading(y + 96, "Try to invalidate the proposed purchases")
    y = b.par(
        y,
        "Give each selected post its lowest possible priority. Give each outsider its highest. If every outsider still costs too much when its turn arrives, the whole set is stable. Otherwise spend more precision on the questions that could change it.",
    )
    items = [["Buying rule", "Seconds", "Changed sets", "Top result changes"]]
    for k, tag in [
        ("previous", "Previous adaptive algorithm"),
        ("fixed16", "Exact, 16 points"),
        ("basis", "Polynomial bound alone"),
        ("adaptive", "Use movement and rank"),
        ("fixed5", "Five, unchecked"),
        ("fixed4", "Four, unchecked"),
        ("field", "Neural field"),
        ("prior", "Initial probability"),
    ]:
        timing = row("harmonic_clock", panel="receipt", method=k)
        q = row("harmonic_purchases", method=k)
        items.append(
            [
                tag,
                f"{float(timing['seconds']):.3f}",
                f"{int(q['changed']):,}",
                f"{int(q['winners']):,}",
            ]
        )
    y = b.table(y + 1, [U - 296, 74, 96, 126], items, emph=(4,), height=22)
    y = b.note(
        y + 14,
        "Changes relative to full integration. The bounds use the expected number of rivals that could cross a score threshold. A five-point estimate happened to make the same purchases on every example before any checking.",
    )
    y = b.par(
        y + 9,
        "With the shared tables ready, the checked decision was 2.32 times faster than the new complete solver [2.30, 2.35]. Preparing them again for each forum raised its time to 0.524 seconds. The much cheaper probability rule scored slightly higher for actual relevance.",
        pt=10.05,
        leading=14.75,
    )
    b.stop(y)
    b.foot("harmonic_purchases.csv   /   harmonic_ratios.csv   /   Theory 233 and 354-355")


def verification(b):
    y = b.section(
        "verification",
        "H   /   Finding a useful observation      08",
        "Can the computer prove the choice?",
        "The fast calculation uses floating point. A separate integer computation checks the actual purchase sets, treating the stored inputs as exact fractions. It can run without the trained models or any text.",
        3,
    )
    y = b.heading(y, "Start with a price interval for every post")
    y = b.par(
        y,
        "Normalize each probability vector exactly and round onto a grid with 2 to the power 55 units. Recompute the chance of each rival moving up or down. Include the maximum possible error from changing probabilities, discounting, ordering and rounding the count calculations.",
    )
    y = b.par(
        y + 6,
        "The resulting price can miss the exact value by at most 4,506 grid units. We need to compare each price divided by the square root of its fee. Square both sides and multiply through by the positive fees to make this an integer test.",
    )
    y += 12
    b.box(L, y, U, 69, MIST)
    b.label(L + 14, y + 21, "AHEAD OF ITS RIVAL IF", 8.7, MONO, SLATE)
    b.label(
        L + 14,
        y + 44,
        "low price A²  ×  fee B  >  high price B²  ×  fee A",
        11.6,
        MONO,
        DARK,
        limit=U - 28,
    )
    b.label(
        L + 14, y + 59, "At equality use the original order of the two offers.", 8.65, color=MID
    )
    y = b.heading(y + 96, "All 223 queues passed")
    y = b.par(
        y,
        "The proof covered every one of the 116,673 purchases at a cost of 15,714,126 review tokens. Even the closest skipped offer needed one more token than remained after guaranteed earlier purchases. The independent computation took another 7.71 seconds.",
    )
    y = b.callout(
        y + 10,
        "Exactly what the result establishes",
        "The recorded fast decisions are correct under the specified response model and purchase rule on these numerical inputs. A different set of priorities can still produce more relevant answers. The proof does not cover future inputs or human judgment.",
        warm=True,
    )
    y = b.heading(y + 26, "Recheck the file from the study directory")
    b.label(
        L,
        y,
        "python -m src.harmonic_integer output/harmonic-numbers.npz",
        10.05,
        MONO,
        TEAL,
        limit=U,
    )
    y = b.note(
        y + 19,
        "The 3.29 MB file contains priors, laws, discounts, fees, community sizes and paid sets. The checker needs Python, NumPy, pybind11 and a C++17 compiler with unsigned 128-bit integer support.",
    )
    b.stop(y)
    b.foot(
        "HARMONIC-INTEGER.md   /   harmonic_proof.csv   /   harmonic_blocks.csv   /   Theory 356-358"
    )
