"""From a numerical field at the words to a budget for an entire queue."""

import math

from .layout import BOLD, INK, MID, MONO, PALE, RUST, SANS, SLATE, TEAL, WHITE, L, R, U

TOPIC = "AL   /   From words to decisions      "


def wording(b):
    y = b.section(
        "phrase_words",
        TOPIC + "01",
        "Two plausible answers can overlap",
        "Suppose the first choice is Ada Lovelace. The alternatives Lovelace and Charles Babbage suggest different kinds of doubt. A score gap alone cannot tell the difference.",
        2,
    )
    y = b.heading(y, "Which words do two proposed quotations share?")
    for name, marked, color in [
        ("First choice", (0, 1), TEAL),
        ("Shorter", (1,), TEAL),
        ("Different name", (4, 5), RUST),
    ]:
        b.label(L, y + 13, name, 9.5, BOLD, INK)
        x = L + 110
        for k, (word, w) in enumerate(
            zip(
                ("Ada", "Lovelace", "worked", "with", "Charles", "Babbage"),
                (42, 75, 63, 53, 65, 75),
                strict=True,
            )
        ):
            b.box(x, y - 2, w - 3, 21, color if k in marked else PALE, r=1)
            b.label(
                x + (w - 3) / 2,
                y + 12,
                word,
                9.5,
                BOLD if k in marked else SANS,
                WHITE if k in marked else MID,
                "center",
            )
            x += w
        y += 24
    y = b.par(
        y + 17,
        "An illustration. In the actual test we used the predicted start and end scores to assign probability to every quotation up to 30 tokens long. Varying how sharply we concentrate that probability tells us how stable the answer is.",
    )
    y = b.heading(y + 14, "F1 lost by trusting the most promising initial answers")
    y = b.table(
        y - 5,
        [200, 74, 74, 74, U - 422],
        [
            ["What the model saw", "10% kept", "25%", "40%", "50%"],
            ["Question words and distance", "0.225", "1.022", "3.049", "5.062"],
            ["All quotations, one strength", "0.238", "0.931", "2.918", "5.036"],
            ["Three strengths", "0.223", "0.846", "2.971", "4.756"],
        ],
        emph=(3,),
        height=24,
    )
    y = b.note(
        y + 16,
        "On 3,072 design questions. The remaining requests went to the full eight-read system.",
    )
    y = b.callout(
        y + 14,
        "When another source cannot fix the problem",
        "For the three-strength model at 25% and 40%, over nine tenths of lost credit arose when both readers selected the right paragraph. To leave more answers unchecked, we had to improve the words we returned.",
    )
    b.stop(y)
    b.foot("HALO.md   /   Illustrative wording above   /   Results from recorded replies")


def scores(b):
    y = b.section(
        "phrase_exact",
        TOPIC + "02",
        "How many numbers settle a quotation?",
        "For each position, measure how much probability covers it at each of 30 possible lengths. A differential equation combines those numbers to estimate how much of a proposed answer would overlap the true interval.",
        2,
    )
    y = b.heading(
        y,
        "A short record with a checkable remainder",
        "We approximate the limiting solution with a few columns per token. For every proposed answer, bound the effect of the missing columns. Accept the leader only if no rival can catch it. Otherwise check the surviving alternatives against the original probabilities.",
    )
    y = b.heading(y + 13, "How often could we prove the answer was exact?")
    y = b.table(
        y - 4,
        [118, 126, 117, U - 361],
        [
            ["Columns", "Field matched", "Field proved", "Interpolation proved"],
            ["1", "2,311", "51", "51"],
            ["3", "3,008", "2,102", "328"],
            ["4", "3,062", "2,901", "439"],
            ["6", "3,071", "3,065", "1,770"],
            ["8", "3,071", "3,068", "2,144"],
        ],
        emph=(4,),
        height=22,
    )
    y = b.note(
        y + 15,
        "Across 3,072 paragraphs with 12,988,812 alternatives. The reference maximizes expected position overlap under an integer probability distribution. A human answer can use different words.",
    )
    y = b.two(
        y + 19,
        (
            "One million synthetic positions",
            "A three-column scan narrowed a near tie to two possible answers. Only overlapping alternatives affect the comparison, so checking 1,290 local entries sufficed to settle it.",
        ),
        (
            "Ordinary short paragraphs",
            "Preparing probabilities and selecting the answer took 149 ms for three columns with local repair, 139 ms for six with full fallback and 255 ms for the fastest direct comparison.",
        ),
    )
    y = b.par(
        y + 7,
        "Even exact decoding lost 2.946 F1 points when we trusted 40% of the initial answers.",
    )
    b.stop(y)
    b.foot("DICE.md   /   DUEL.md   /   Numerical times exclude inference and retrieval")


def width(b):
    y = b.section(
        "phrase_width",
        TOPIC + "03",
        "How much context should we show?",
        "Cutting just before a quotation could hide who said it. A model estimates how far the reader needs to see on either side. The predicted loss can guide which requests receive longer excerpts.",
        2,
    )
    y = b.heading(y, "When we supply the correct paragraph")
    y = b.table(
        y - 4,
        [242, 122, U - 364],
        [
            ["How we set the width", "Mean input tokens", "Answer F1"],
            ["Use every token", "171.38", "91.06"],
            ["Mix fixed widths", "119.15", "88.93"],
            ["Adapt to the risk of a cut", "119.15", "90.20"],
        ],
        emph=(3,),
    )
    y = b.note(
        y + 15,
        "A design check on 2,978 questions with an available correct paragraph. At the same token bill the adaptive gain was 1.27 F1 points [0.69, 1.81]. The bill includes the question.",
    )
    y = b.heading(y + 18, "Now the reader has to choose the paragraph too")
    y = b.table(
        y - 3,
        [183, 74, 69, 82, U - 408],
        [
            ["SQuAD development", "Tokens", "F1", "Late F1", "Hard F1"],
            ["Eight full reads", "1,492.61", "83.44", "58.47", "42.26"],
            ["One full read", "174.71", "82.61", "45.75", "12.68"],
            ["One adaptive excerpt", "119.85", "82.51", "46.77", "13.28"],
            ["Use only answer location", "119.84", "82.59", "46.14", "12.62"],
        ],
        emph=(3,),
        height=23,
    )
    y = b.note(
        y + 15,
        "Of 10,570 requests, 2,869 received 64 passage positions, 2,776 got 96, 1,002 got 128 and 3,923 got the full passage. All one-read rules started at the same address.",
    )
    y = b.callout(
        y + 11,
        "Shortening the passage cost little compared with choosing the wrong one",
        "The adaptive reader beat the best fixed mixture at equal cost by 0.65 points. A simpler adaptive method did as well. On 153 hard questions, even reading the chosen paragraph in full left a deficit of nearly 30 points.",
        warm=True,
    )
    b.stop(y)
    b.foot("MARGIN.md   /   IRIS.md   /   Two different populations and two separate tests")


def locator(b):
    y = b.section(
        "phrase_blind",
        TOPIC + "04",
        "When to hide the first model's answer",
        "One model suggests where to look. A second can see the same highlighted words or form an independent judgment from the question, passage and search results. The difference matters most when the first model is mistaken.",
        2,
    )
    y = b.heading(y, "First improve the word matcher")
    y = b.par(
        y,
        "Give each token 64 learned coordinates. Compare each question word with passage words and measure how close their matches are to one another. On SQuAD development the chance of selecting the right source rose from 87.95% to 89.46%. Individual word similarities alone reached 89.40%.",
    )
    y = b.heading(y + 15, "Then vary how much the second model gets to see")
    y = b.table(
        y - 4,
        [201, 140, U - 341],
        [
            ["Input to the classifier", "Right out of 30,000", "Right out of 480 hard"],
            ["See the highlighted words", "26,909", "51"],
            ["Combine the two forecasts", "26,895", "60"],
            ["Hide the highlighted words", "26,551", "91"],
        ],
        emph=(3,),
        height=25,
    )
    y = b.note(
        y + 15,
        "The counts show where each model put the correct source first. The hard group consists of questions where the original locator ranked that source fourth or worse among the eight candidates.",
    )
    y = b.heading(y + 18, "Finding a source and keeping it are separate decisions")
    y = b.par(
        y,
        "An early adaptive rule lost 3.315 F1 points on these hard questions. The revised reader paid for the correct source 348 times in this group but returned it only 271 times. Removing the last classifier's vote raised the second number to 294, at a cost of 0.347 F1 points across all questions.",
    )
    y = b.callout(
        y + 11,
        "The best exploratory setting became a demanding competitor",
        "It used 1.0758 full reads and met all four lower quality limits across 30,000 requests. The best eligible fixed mixture then needed 2.2704. On adversarial questions fixed reading still scored higher at the same allowance.",
    )
    b.stop(y)
    b.foot("GATHER.md   /   SCOUT.md   /   RESCUE.md   /   Measured work counts full evaluations")


def field(b):
    y = b.section(
        "phrase_ode",
        TOPIC + "05",
        "What the second model actually draws",
        "Give the model the question and two stored projections of each token. It predicts 48 values at each position. Four groups of twelve values can each have a different confidence and a different link to the next token.",
    )
    y = b.heading(y, "Two linked positions, one scalar per position")
    size = 151
    origin = (L + 16, y + 4)

    def xy(x1, x2):
        return origin[0] + x1 * size, origin[1] + (1 - x2) * size

    b.box(*xy(0, 1), size, size, PALE)
    for i in range(10):
        for j in range(10):
            u, v = (i + 0.5) / 10, (j + 0.5) / 10
            a, d = v - 2 * u, 1 + u - 2 * v
            m = max(0.65, math.hypot(a, d)) / 0.033
            b.arrow(*xy(u - a / m, v - d / m), *xy(u + a / m, v + d / m), SLATE, 0.68, 2.4)
    for u, v in ((0.04, 0.15), (0.94, 0.84), (0.95, 0.05)):
        pts = []
        for j in range(141):
            t = j / 20
            slow = (u + v - 1) * 0.5 * math.exp(-t)
            fast = (u - v + 1 / 3) * 0.5 * math.exp(-3 * t)
            pts.append(xy(1 / 3 + slow + fast, 2 / 3 + slow - fast))
        b.polyline(pts, TEAL, 1.65)
        b.dot(*pts[0], 2.2, TEAL)
    b.dot(*xy(1 / 3, 2 / 3), 3.8, RUST)
    for text, u, v in (
        ("0", -0.07, 0.02),
        ("1", -0.07, 0.98),
        ("0", 0.01, -0.07),
        ("1", 0.99, -0.07),
    ):
        b.label(*xy(u, v), text, 8, MONO, SLATE, "center")
    b.label(*xy(0.5, -0.085), "First value", 8.1, BOLD, MID, "center")

    x = L + 194
    b.label(x, y + 12, "First rate  =  second - 2 × first", 10.1, MONO, TEAL)
    b.label(x, y + 29, "Second rate =  1 + first - 2 × second", 10.1, MONO, TEAL)
    b.par(
        y + 53,
        "An exact example with anchors 0 and 1, unit confidence and a unit connection. Horizontal position is the first value. Height is the second. Arrows show the direction of change. Three starting pairs converge to the same point, (1/3, 2/3).",
        x,
        U - 194,
        10.1,
        14.6,
    )
    b.par(
        y + 138,
        "With many positions the numerical solver balances all the forces at once. A small decoder reads the solution and predicts which original words to quote.",
        x,
        U - 194,
        10.1,
        14.6,
    )
    y = b.heading(y + 205, "Two models with 192,742 parameters each")
    y = b.table(
        y - 5,
        [132, 93, 94, U - 319],
        [
            ["Answer F1", "One update", "Equilibrium", "Gain and 95% interval"],
            ["Original 30,000", "66.22", "67.13", "+0.91 [0.65, 1.17]"],
            ["Development", "71.15", "72.42", "+1.27 [0.91, 1.62]"],
            ["AdversarialQA", "15.44", "15.10", "-0.34 [-1.07, 0.42]"],
        ],
        emph=(1,),
        height=23,
    )
    y = b.note(
        y + 15,
        "Same input paragraph, initialization and training examples. Each trained with its own solver. One paired seed on previously studied questions. The source text and offsets remain available.",
    )
    y = b.par(
        y + 14,
        "Changing only the solver after training dropped the equilibrium reader to 55.91 on the original questions. Comparing two separately trained readers gave a much smaller estimate of the benefit.",
    )
    b.stop(y)
    b.foot("FEATHER.md   /   THEORY section 701   /   Example trajectories calculated analytically")


def extent(b):
    y = b.section(
        "phrase_extent",
        TOPIC + "06",
        "How far did we push resolution?",
        "We solved the same kind of equation on a chain with more positions than could fit in memory. Every position was visited, reconstructed and checked. Here the coefficients came from a formula so we could regenerate them exactly.",
    )
    y += 14
    b.stat(L, y, "68.72 billion", "Positions actually solved", 168)
    b.stat(L + 185, y, "18.94 MB", "Working numerical arrays", 142)
    b.stat(L + 355, y, "29 min 42 s", "One CPU thread", 149)
    y = b.heading(y + 62, "Keep the endpoints of each block")
    y = b.par(
        y,
        "Eliminate the internal positions, solve for the endpoints and reopen one block at a time. Rebuild the interior from those endpoints and the original coefficients. One stored double for each output would have required over 512 GiB.",
    )
    y = b.table(
        y + 6,
        [148, 106, 111, U - 365],
        [
            ["Positions", "Endpoints", "Workspace", "Seconds"],
            ["1,048,577", "1,025", "0.139 MB", "0.026"],
            ["1,073,741,825", "32,769", "2.425 MB", "26.79"],
            ["4,294,967,297", "65,537", "4.784 MB", "107.33"],
            ["68,719,476,737", "262,145", "18.940 MB", "1,782.26"],
        ],
        emph=(4,),
        height=24,
    )
    y = b.note(
        y + 15,
        "Mixed connection strengths. Workspace excludes runtime, probes and a separate cross-check. The largest case spent 634 s eliminating, 0.011 s on the reduced chain and 1,148 s rebuilding and checking.",
    )
    y = b.two(
        y + 20,
        (
            "With the fine coefficients",
            "The residual and rounding analysis bounded absolute error everywhere by 1.093 times ten to the power minus eleven. Every sampled value passed a second local check.",
        ),
        (
            "With interpolation alone",
            "The same retained endpoints gave a root mean square error of 0.339 on a scale from -1 to 1. Adding pixels between them could not recover the local input.",
        ),
    )
    y = b.par(
        y + 9,
        "This test measures the reach of a scalar numerical solver. It uses no text, model inference or generated image. Recomputing real word features would have its own cost.",
    )
    b.stop(y)
    b.foot("STRIDE.md   /   THEORY sections 704 and 705   /   Synthetic data, single timings")


def missing(b):
    y = b.section(
        "phrase_need",
        TOPIC + "07",
        "Which values must we see?",
        "On a second, implicit chain we could query any one of 1,125,899,906,842,625 positions. How far away can an unseen value still change the answer? A larger domain does not by itself make a query harder.",
    )
    y = b.heading(
        y,
        "Two books can agree on everything the solver has seen",
        "For constant connections and unit confidence, each anchor contributes a positive weight that falls with distance. Read the largest weights first. Every unseen anchor can be anywhere from -1 to 1.",
    )
    y += 8
    for j in range(17):
        x = L + j * 30 + 1
        height = 68 * math.exp(-abs(j - 8) * 0.35)
        b.box(x, y + 68 - height, 23, height, TEAL if 5 <= j <= 11 else RUST)
    b.label(L, y + 86, "Unseen", 9.2, BOLD, RUST)
    b.label(L + U / 2, y + 86, "Known weights and values", 9.2, BOLD, TEAL, "center")
    b.label(R, y + 86, "Unseen", 9.2, BOLD, RUST, "right")
    y = b.note(
        y + 106,
        "Illustrative weights. Filling both tails with +1 or with -1 moves the result by twice the missing mass. The midpoint attains exactly that mass as its worst error. No adaptive reader can promise less from the same observations.",
    )
    y = b.heading(y + 17, "Minimum anchors at the midpoint for two connection strengths")
    y = b.table(
        y - 5,
        [163, 165, U - 328],
        [
            ["Absolute tolerance", "2 to power 22", "2 to power 40"],
            ["0.01", "18,863", "9,657,742"],
            ["One millionth", "56,589", "28,973,226"],
            ["One trillionth", "113,177", "57,946,452"],
        ],
        emph=(3,),
        height=24,
    )
    y = b.callout(
        y + 13,
        "Two different reasons the first attempt failed",
        "For the weaker links, integer arithmetic repaired the error at the original radius. For the stronger links, even perfect arithmetic left uncertainty above 0.88. We had to read farther. Reusing powers of the weights then cut the time for 64 difficult queries from 4.51 to 3.64 seconds against the tighter alternative.",
    )
    b.stop(y)
    b.foot("STRIDE-OPTIMAL.md   /   STRIDE-BLOCKS.md   /   THEORY sections 706 to 710")


def exchange(b):
    y = b.section(
        "phrase_links",
        TOPIC + "08",
        "Let a question link distant words",
        "Two names at opposite ends of a passage may both match the same question word. Attention supplies links to that word. It becomes part of the equation, allowing evidence to travel between the two names.",
    )
    y = b.two(
        y,
        (
            "One exchange",
            "Gather evidence from the passage at the question words. Hold the resulting question values fixed and solve the whole passage. Even one exchange can connect distant positions.",
        ),
        (
            "Joint equilibrium",
            "Let information flow back and forth. Eliminate the passage variables, solve the small system on question positions and recover the passage. Both models have 193,134 parameters.",
        ),
    )
    y = b.heading(y + 15, "Which solution gave better answers?")
    y = b.table(
        y - 5,
        [132, 94, 99, U - 325],
        [
            ["Answer F1", "Earlier path", "One exchange", "Joint equilibrium"],
            ["Original 30,000", "67.13", "68.21", "67.82"],
            ["Development", "72.42", "73.07", "72.95"],
            ["AdversarialQA", "15.10", "15.90", "15.53"],
        ],
        emph=(1,),
        height=24,
    )
    y = b.note(
        y + 16,
        "One exchange scored higher in all five blocks. Joint equilibrium lost 0.38 points [0.19, 0.58] in the original pool. The earlier path used 392 fewer parameters. All three kept the same initial paragraph.",
    )
    y = b.heading(y + 16, "Could the solver have stopped sooner?")
    y = b.par(
        y,
        "Freeze the joint model. After two exchanges, 31 of 2,560 answers had stayed the same since the last check and were still wrong relative to the direct solution. After eight, every answer matched. A local error check could prove 2,317 of those matches.",
    )
    y = b.callout(
        y + 10,
        "An accurate solution and a better answer are different goals",
        "Removing the attention links from the trained joint model cost 2.51 F1 points. Replacing the joint solve by a single exchange changed the score by just 0.004. The strongest evidence favors adding the links. It gives little reason to keep iterating here.",
    )
    b.stop(y)
    b.foot("JUNCTION.md   /   Paired training and a separate check of 2,560 numerical answers")


def proposals(b):
    y = b.section(
        "phrase_bill",
        TOPIC + "09",
        "What is a small proposal worth?",
        "If a small model supplies a reliable answer, the full reader can skip that request. To know how much we saved, count every proposal, including the ones that lost.",
        2,
    )
    y = b.heading(y, "Cost of answering the same 30,000 questions")
    y = b.table(
        y - 4,
        [171, 90, 83, 73, U - 417],
        [
            ["Rule", "Proposals", "Full reads", "F1", "At 5%"],
            ["Earlier adaptive", "0", "32,275", "84.94", "1.07583"],
            ["Offer a proposal", "19,542", "31,273", "84.83", "1.07500"],
            ["Skip if gain looks small", "8,144", "31,775", "84.92", "1.07274"],
            ["Simple probability cut", "11,845", "31,354", "84.85", "1.06488"],
        ],
        emph=(3,),
        height=25,
    )
    y = b.note(
        y + 15,
        "The last column charges 0.05 of a full read per additional proposal. Common costs are excluded. This price is a scenario. It has to be checked against real service times.",
    )
    y = b.heading(y + 17, "The calculation that decides the comparison")
    y = b.par(
        y,
        "Offering the new proposal saved 1,002 full reads but required 19,542 smaller calls. The break-even price was 5.13% of a full read. With a 5% charge only 24.9 full reads of savings remain across the whole collection.",
    )
    y = b.par(
        y + 8,
        "Deciding to skip 11,398 proposals added 502 full reads. The forecast saved another 67.9 full-read equivalents at the same price. A simpler rule using a probability cut cost even less.",
    )
    y = b.callout(
        y + 12,
        "Another rule spent fewer than 30,000 full reads",
        "A more aggressive opening and a stronger final vote used 28,150 full reads and 29,531 proposals. It reached 84.58 F1 against 83.09 for a fixed mixture at equal full work. It missed two quality checks. The extra vote gained 0.181 points overall but lost 3.62 points on the 480 hard questions.",
        warm=True,
    )
    b.stop(y)
    b.foot("DIVIDEND.md   /   PLEDGE.md   /   ACCORD.md   /   Prices in units of one full read")


def capacity(b):
    y = b.section(
        "phrase_capacity",
        TOPIC + "10",
        "Use the next read where it helps most",
        "Give the reader as many full reads as there are questions. When it sees a strong proposal, it can leave that question alone. Another question can then receive a second opinion.",
        2,
    )
    y = b.heading(y, "How 30,000 requests shared 30,000 full reads")
    labels = [
        ("Proposal only", 7890, SLATE),
        ("One full read", 18348, TEAL),
        ("Several", 3762, RUST),
    ]
    x = L
    for name, n, color in labels:
        w = U * n / 30000
        b.box(x, y, w, 26, color)
        b.label(x + w / 2, y + 17, f"{n:,}", 10.1, BOLD, WHITE, "center")
        b.label(x + w / 2, y + 43, name, 9.2, BOLD, color, "center")
        x += w
    y = b.note(
        y + 64,
        "Three independent queues of 10,000. Every question first received a small proposal. Among those that needed several full reads, 69 received all eight.",
    )
    y = b.heading(y + 15, "How many requests should be ready at once?")
    y = b.table(
        y - 4,
        [133, 87, 94, 92, U - 406],
        [
            ["Queue limit", "F1", "Source %", "Late F1", "Hard F1"],
            ["1", "82.79", "88.19", "58.82", "40.67"],
            ["16", "84.48", "91.22", "68.20", "58.09"],
            ["128", "84.73", "91.40", "69.15", "58.78"],
            ["1,024", "84.81", "91.41", "69.22", "59.17"],
            ["10,000", "84.82", "91.41", "69.28", "59.12"],
        ],
        emph=(3,),
        height=23,
    )
    y = b.note(
        y + 15,
        "The table limits the scheduler's access to consecutive requests. Each row spends exactly one full read per question on average. A lone question cannot borrow a second read.",
    )
    y = b.callout(
        y + 12,
        "Why reusing the old answers in a resample gives a false pass",
        "Repeating old decisions gave an acceptable lower F1 change of -0.939 points but allowed 1.052 full reads. Rescheduling every queue preserved the budget. The lower change then fell to -1.064, just outside the one-point limit. Work and quality have to come from the same run.",
        warm=True,
    )
    b.stop(y)
    b.foot("CAPACITY.md   /   10,000 paired article resamples within collections")


def uncertainty(b):
    y = b.section(
        "phrase_uncertainty",
        TOPIC + "11",
        "One full read and one small proposal",
        "The new reader measures how much the alternative quotations disagree. That information changes which requests go to the full reader. All four lower quality estimates passed on the pooled original questions.",
        2,
    )
    y = b.heading(y, "Compared with reading eight passages for every question")
    y = b.table(
        y - 4,
        [205, 86, 95, U - 386],
        [
            ["Original 30,000", "Score", "Change", "Lower change"],
            ["F1", "84.908", "-0.576", "-0.921"],
            ["Correct source", "91.463", "+0.287", "-0.062"],
            ["F1 on 1,244 late requests", "69.287", "+3.836", "+1.036"],
            ["F1 on 480 hard requests", "59.560", "+4.108", "+0.050"],
        ],
        emph=(1,),
        height=23,
    )
    y = b.note(
        y + 15,
        "The cutoff was -1.000 in each row. Articles were resampled 10,000 times and all the requests in each resample competed again. None of the three individual collections passed all four lower checks.",
    )
    y = b.heading(y + 17, "Where did the extra 0.089 F1 points come from?")
    y = b.par(
        y,
        "Changing only the proposal returned at zero full reads moved F1 from 84.818 to 84.820. Changing only who got the reads raised it to 84.901. Changing both gave 84.908. Neither individual contribution had a strictly positive lower confidence limit.",
    )
    y = b.heading(y + 14, "Let a fixed policy mix any of 6,346 alternatives")
    y = b.table(
        y - 5,
        [145, 94, 151, U - 390],
        [
            ["Collection", "Our F1", "Lead at equal full work", "Fixed minimum"],
            ["Original 30,000", "84.91", "+0.84 [0.59, 1.07]", "2.221"],
            ["Development", "84.21", "+0.33 [-0.18, 0.75]", "1.385"],
            ["AdversarialQA", "22.83", "-3.69 [-4.56, -2.82]", "0.840"],
        ],
        emph=(3,),
        accent=RUST,
        height=23,
    )
    y = b.note(
        y + 15,
        "The minimum counts full reads needed for the four sample means. A much stronger adaptive rival already used 1.0758 full reads without this extra proposal. Timing both remains essential.",
    )
    b.stop(y)
    b.foot("CONDUIT.md   /   Cost and accuracy from the same decisions   /   Familiar data")


def release(b):
    y = b.section(
        "phrase_release",
        TOPIC + "12",
        "How many times must a queue wait?",
        "A new answer can make the next purchase unnecessary. Waiting after every call would waste the device's ability to handle many calls together. Buying too many at once means paying for the mistakes.",
        2,
    )
    y = b.heading(
        y,
        "Release two fifths of the remaining budget",
        "At the end, compare the last winning priority with the strongest outstanding offer, respecting ties. Later offers from the same request cannot improve. If the check fails, buy the missing replies and count every extra call.",
    )
    y = b.table(
        y + 7,
        [163, 79, 87, 88, U - 417],
        [
            ["Schedule", "Rounds", "Changed", "Repaired", "Extra calls"],
            ["Original", "249", "0", "249", "0"],
            ["Tighter proof in advance", "167", "0", "167", "0"],
            ["Two fifths", "87", "0", "87", "0"],
            ["Half", "68", "74", "74", "87"],
            ["All at once", "5", "16,379", "40", "15,169"],
        ],
        emph=(3,),
        height=23,
    )
    y = b.note(
        y + 15,
        "Totals for five queues and 43,570 requests. Changed counts initial decisions that chose different answers by source or method. Repaired gives total rounds through final agreement.",
    )
    y = b.heading(y + 17, "What we could actually save on these requests")
    y = b.two(
        y + 4,
        (
            "Fewer waits",
            "The two-fifths rule cut rounds by 65.1% and reduced padded tokens by 4.71%. Replaying the controller on stored replies took 0.384 seconds versus 0.631.",
        ),
        (
            "Less arithmetic",
            "On 3,072 design requests we used moving sums over possible phrase endings. Measuring uncertainty took 32.85 ms versus 203.98 ms for direct compiled enumeration.",
        ),
    )
    y = b.callout(
        y + 8,
        "The expensive part remains",
        "All purchase and answer decisions matched in the arithmetic test. The neural network alone took 4.67 seconds. Even removing all 572 ms of the original measurement would speed the proposal up by only about 1.12× on that CPU.",
    )
    b.stop(y)
    b.foot("RELEASE.md   /   FAST-QUOTE.md   /   Isolated measurements, separate from service time")
