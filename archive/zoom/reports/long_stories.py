"""Whole-story memory, adaptive question depth and limits from a perfect selector."""

from .layout import BOLD, INK, MID, MIST, MONO, RUST, SLATE, TEAL, WHITE, L, R, U, row

TOPIC = "AP   /   Ask a story a new question      "


def _reader(name):
    return row("folio_horizon_summary", name=name)


def write_first(b):
    y = b.section(
        "novel_question",
        TOPIC + "01",
        "Write before the question arrives",
        "Take an entire story. Let a language model prepare a small memory of it. Hide the questions until the memory is finished. How much does that reader still know?",
        0,
    )
    y += 9
    b.stat(L, y, "86", "Stories", 140)
    b.stat(L + 162, y, "1,552", "New four-choice questions", 165)
    b.stat(L + 345, y, "49,664", "Timed answers", 150)
    y = b.heading(
        y + 67,
        "One field for each part of the model",
        "In each of 36 layers a stored token has eight pairs of vectors. A key k determines how strongly a query q seeks out the word. A value v carries its contribution. Keep a positive weight m for each retained pair.",
    )
    y = b.par(
        y + 6,
        "Write the following function for each of the 288 groups. The sum runs over the retained token positions. Use a scaled query and an extra vector s in the space of the values.",
    )
    b.box(L, y + 3, U, 42, MIST)
    b.label(
        L + U * 0.5,
        y + 29,
        "F(q,s) = log [ sum of m exp(q dot k + s dot v) ]",
        11.8,
        MONO,
        TEAL,
        "center",
    )
    y = b.par(
        y + 65,
        "At s = 0, the gradient in q gives the weighted average of keys. The gradient in s gives the weighted average of values. This second quantity is the attention response. The exponential of F gives the total weight needed when the new question competes for attention.",
    )
    y = b.heading(
        y + 17,
        "What the AI does",
        "The writer uses actual attention queries from the language model. It can read the story a second time or adjust a sample of the first pass to predict future positions. We select keys and fit the functions on these trial queries. The writer never sees the questions or their lengths.",
    )
    y = b.two(
        y + 15,
        (
            "What is stored",
            "The functions retain numerical vectors and weights. The reader evaluates them directly. A drawing of directions alone would lose the size of the response.",
        ),
        (
            "What is still needed",
            "The language model processes each new question. We score its choice against the human answer and, separately, against the choice with full memory.",
        ),
    )
    y = b.note(
        y + 8,
        "QuALITY v1.0.1 development, Gutenberg stories, both question sets together. Qwen3-4B-Instruct-2507 with quantized weights. These stories were held out of our training and selection. Pretraining overlap is unknown.",
    )
    b.stop(y)
    b.foot(
        "HORIZON.md   /   566,726 story-prefix tokens and 132,483 question tokens   /   32 readers"
    )


def more_keys(b):
    y = b.section(
        "novel_keys",
        TOPIC + "02",
        "More detail helps, unevenly",
        "The same writer can keep 96, 192, 384 or 768 interior keys on average. Each level keeps every previous position. Which questions change their answer?",
        0,
    )
    y = b.heading(y, "Correct answers per 100 questions")
    x0 = L + 48
    gap = (U - 82) / 4
    x = [x0 + gap * i for i in range(5)]

    def at(v):
        return y + 125 - (v - 50) * 5.35

    for v in (50, 55, 60, 65, 70):
        b.line(x0 - 10, at(v), R, at(v))
        b.label(L, at(v) + 3, str(v), 8.7, MONO, SLATE)
    p = []
    for i, (tag, label) in enumerate(
        zip(
            ("low", "once", "high", "wide", "native"),
            ("96", "192", "384", "768", "All keys"),
            strict=True,
        )
    ):
        value = 100 * float(_reader(tag)["accuracy"])
        p.append((x[i], at(value)))
        b.label(x[i], at(value) - 11, f"{value:.2f}", 9.65, BOLD, TEAL if i < 4 else RUST, "center")
        b.label(x[i], y + 145, label, 9.25, MONO, MID, "center")
    b.polyline(p[:4], TEAL, 1.9)
    for i, point in enumerate(p):
        b.dot(*point, 3.8, TEAL if i < 4 else RUST)
    y = b.note(
        y + 166,
        "The four green points use one ranking. We checked 18,427,392 retained positions. Weights and values can change between levels. The separate point shows the original reader on the same questions.",
    )
    y = b.table(
        y + 6,
        [157, 84, 86, 86, U - 413],
        [
            ["Change in detail", "Changed", "Fixed", "Lost", "Net right"],
            ["96 to 192", "287", "158", "55", "+103"],
            ["192 to 384", "171", "77", "50", "+27"],
            ["384 to 768", "86", "33", "25", "+8"],
            ["96 to 768 directly", "355", "205", "67", "+138"],
        ],
        height=22,
        emph=(4,),
    )
    y = b.par(
        y + 22,
        "The eightfold increase gained 8.89 percentage points, with a paired 99% interval of +6.01 to +11.91. It helped 59 stories on balance, harmed 11 and tied on 16. In 83 cases a wrong letter changed to a different wrong letter.",
    )
    y = b.heading(
        y + 16,
        "What the finer view actually bought",
        "The writer supplied more of the story. A finer numerical solution of the smallest function would have kept exactly the same 96-key budget. Storing all four levels independently would take 234.25 MB per story on average.",
    )
    y = b.callout(
        y + 5,
        "The remaining gap",
        "At the widest setting, the model still got 116 fewer answers right. Whether the reader can also produce a faithful short summary needs a separate test.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "folio_horizon_levels.csv   /   folio_horizon_summary.csv   /   folio_horizon_contrasts.csv"
    )


def rates(b):
    y = b.section(
        "novel_derivative",
        TOPIC + "03",
        "Should the writer fit the derivative?",
        "Keep exactly the same keys. Change only how the writer assigns values and weights. A small change in the direction of a query lets us test whether the memory responds like the original.",
    )
    y = b.heading(
        y,
        "Two ways of matching a response",
        "One fit tries to match what the full reader would return. Another also tries to match how quickly that response changes as the query rotates. Both fits used probes from a second reading of the story.",
    )
    y = b.table(
        y + 9,
        [191, 86, 70, 76, U - 423],
        [
            ["Same selected keys", "Rate error", "KL", "Right", "Agreed"],
            ["Original values", "12.10%", "1.511", "943", "1,163"],
            ["Local reference fit", "16.74%", "2.298", "793", "975"],
            ["Relative fit", "13.25%", "1.348", "926", "1,165"],
            ["Include angular change", "12.59%", "1.345", "927", "1,163"],
            ["Conserve mass, one step", "12.81%", "2.043", "808", "1,001"],
            ["Conserve mass, four steps", "12.70%", "1.786", "858", "1,062"],
        ],
        height=22,
        emph=(1, 4),
    )
    y = b.note(
        y + 16,
        "The local test uses the first question per story. KL measures divergence from the original probabilities on all questions in nats. Lower is better on both. Agreed counts matches with the original choice. Right uses the human grade.",
    )
    y = b.heading(
        y + 17,
        "Tiny movement in the final probabilities",
        "Adding angular changes improved the local rate estimate. Divergence fell by 0.0031 nats. The 99% interval for the change ran from -0.0170 to +0.0105. The evidence leaves both directions open.",
    )
    y = b.par(
        y + 5,
        "The mass-conserving method kept all value coordinates within their source ranges. One step changed divergence by -0.2550 nats relative to the local reference. Its 99% interval ran from -0.5055 to +0.0056. Four integration steps recovered 50 more answers than one.",
    )
    y = b.callout(
        y + 8,
        "Why keep the original values in the comparison?",
        "They gave the most correct answers and the smallest local rate error of these six readers. Better numerical behavior alone cannot identify the best reader.",
    )
    y = b.note(
        y + 18,
        "The local Attention Matching implementation has different probe access and numerical details from the published algorithm. All six use a 192-key average, on a different selection from the preceding page.",
    )
    b.stop(y)
    b.foot(
        "MATCH.md   /   folio_horizon_heads.csv   /   folio_horizon_bounds.csv   /   folio_horizon_contrasts.csv"
    )


def charge(b):
    y = b.section(
        "novel_cost",
        TOPIC + "04",
        "A small memory can cost more",
        "The 192-key memory needed just 3.53% of the original storage. It saved 285 seconds answering questions. Preparing the stories cost an extra 390 seconds.",
    )
    y = b.heading(y, "One deployment across the 86 stories")
    table = [["Memory", "MB each", "Setup, s", "Read, s", "Total, s", "Right"]]
    for tag, label in (
        ("low", "96 keys"),
        ("once", "192 keys"),
        ("high", "384 keys"),
        ("wide", "768 keys"),
        ("int4", "All, four bits"),
        ("native", "All, original"),
    ):
        v = _reader(tag)
        table.append(
            [label]
            + [f"{float(v[k]):,.2f}" for k in ("mean_mb", "build", "serve", "wall")]
            + [f"{int(v['correct']):,}"]
        )
    y = b.table(y, [119, 82, 84, 76, 82, U - 443], table, emph=(2, 6), height=22, pt=9.4)
    y = b.note(
        y + 17,
        "Storage is the average cache per story. Timing starts with tokenized inputs and ends with the scores for four letters. The setup charge includes all the required writing. Model startup, training and diagnostic checks are separate.",
    )
    y = b.heading(
        y + 16,
        "Could more requests pay for writing?",
        "The storage ratio was 28.31 to one. With the memory ready, a question took 426 ms instead of 610. At those rates the costs meet at about 25 requests per story. We observed 18.05. The ratio of original to compact total time was 0.971, with a 99% interval from 0.966 to 0.977.",
    )
    y = b.par(
        y + 5,
        "Even with unlimited reuse at those rates, the ratio approaches only 1.43. The smaller memory also cost 151 correct answers. Quantizing every position to four bits lost just four answers on balance, but took longer than the original.",
    )
    y = b.heading(
        y + 15,
        "One more shortcut",
        "Four readers reduced the upper layers on another 192-key memory. Each more than halved ready time. The best recovered just 697 correct answers, compared with 1,062 for the original.",
    )
    y = b.callout(
        y + 5,
        "Use the reader that already reuses the story",
        "On the first question of each story, rereading the entire input made the ready cache appear 51.55 times faster. That comparison would hide how small the extra savings really are.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "folio_horizon_prices.csv   /   folio_horizon_competition.csv   /   folio_horizon_checks.csv"
    )


def early(b):
    y = b.section(
        "novel_exit",
        TOPIC + "05",
        "How early can a reader decide?",
        "Keep the complete story. At each of eight points from layer 12 through 34, try to predict the final letter from the current state and its change across four layers. The reader can answer or continue.",
        2,
    )
    y = b.table(
        y,
        [164, 66, 65, 58, 66, U - 419],
        [
            ["Live reader", "Layers", "Agreed", "Right", "Hard", "Total, s"],
            ["Full, small output", "36.00", "1,552", "1,062", "542", "3,530.78"],
            ["Direct scores, 1%", "33.98", "1,546", "1,063", "544", "3,492.60"],
            ["Predict change, 1%", "32.32", "1,547", "1,062", "543", "3,445.03"],
            ["Account for order, 1%", "31.95", "1,545", "1,062", "543", "3,436.58"],
            ["Account for order, 5%", "27.55", "1,496", "1,047", "530", "3,327.47"],
        ],
        height=24,
        emph=(3,),
    )
    y = b.note(
        y + 16,
        "Layers are averages. Hard counts correct answers on the 873 questions marked difficult. The percentages set the allowed risk of changing a final choice. The last two rules use the order in which the opportunities arrive.",
    )
    y = b.heading(
        y + 18,
        "Five changes in 1,552 answers",
        "The change predictor checked confidence 3,110 times. It answered 240 questions at layer 24 and 340 at layer 28. None stopped earlier. The five differences from the final letter included one correction, one loss and three changes between wrong answers.",
    )
    y = b.par(
        y + 6,
        "Against the best mixture of 58 fixed readers at the same arithmetic, agreement rose from 98.99% to 99.68%. The gain was 0.69 points, with a paired 99% interval of +0.11 to +1.14. A fixed reader using raw scores at layer 28 still got 11 more human answers right.",
    )
    y = b.heading(
        y + 14,
        "Which cost fell?",
        "Stopping saved 10.1% of the question arithmetic and 9.9% of the time with memory ready. After charging for preparation, the ratio against the fastest qualifying direct alternative was only 1.025. Allowing 5% risk cost 1.37 points on hard questions.",
    )
    y = b.callout(
        y + 6,
        "What the guarantee covers",
        "The risk calculation concerns expected disagreement on exchangeable stories. We calibrated on 59 other stories. The new questions averaged 85 tokens versus 96 in calibration. Exchangeability is an assumption. A model can also repeat the same wrong answer.",
    )
    b.stop(y)
    b.foot(
        "VELOCITY-LIVE.md   /   folio_horizon_policy.csv   /   folio_horizon_static.csv   /   THEORY section 589"
    )


def ceiling(b):
    y = b.section(
        "novel_ceiling",
        TOPIC + "06",
        "Give the reader perfect foresight",
        "Imagine knowing the final answer in advance. Stop the first time a permitted forecast offers it. Could those ideal choices halve the question arithmetic?",
        2,
    )
    y = b.heading(y, "Maximum ratio at 15 or fewer changed answers")
    a = L + 166
    w = U - 220
    for i, (tag, label) in enumerate(
        (
            ("raw", "Direct scores"),
            ("change", "Predict change"),
            ("union", "All seven forecasts"),
            ("perfect", "Always right at 12"),
        )
    ):
        t = y + 14 + i * 36
        b.label(L, t + 4, label, 9.3, BOLD, INK)
        for setting, c, dy in (("open", TEAL, -6), ("capped", SLATE, 7)):
            val = float(row("crest_summary", method=tag, setting=setting, percent=1)["speed"])
            b.box(a, t + dy - 5.3, w * val / 3.01, 10.6, c)
            b.label(a + 9, t + dy + 3.1, f"{val:.3f}x", 8.6, MONO, WHITE)
    x = a + w * 2 / 3.01
    b.line(x, y - 4, x, y + 139, RUST, 1.05, [2, 2])
    b.label(x, y - 9, "2x", 9.1, BOLD, RUST, "center")
    b.label(L, y + 164, "Upper bar     No exit limit", 9.25, BOLD, TEAL)
    b.label(L + 235, y + 164, "Lower bar     Present exit limit", 9.25, BOLD, SLATE)
    y = b.note(
        y + 185,
        "All ratios count dense multiply-adds once the story is ready. We give the selector and its output projections free computation. The last pair assumes that layer 12 can always supply the final answer.",
    )
    y = b.heading(
        y + 16,
        "What rules out a twofold gain?",
        "The current 1% risk formula permits only 893 early exits in these stories. Even if every question offered the right letter at layer 12, the cap alone limits the ratio to 1.785. This is a restriction of the present rule.",
    )
    y = b.par(
        y + 5,
        "Remove the cap. Even knowing the final answers, the change predictor would have to disagree at least 118 times to reach 2x. The enlarged menu of seven forecasts could in principle achieve 2.080 with zero disagreements.",
    )
    y = b.callout(
        y + 6,
        "A different answer key changes the problem",
        "Give the selector the human answers instead. Require at least 1,047 correct overall and 534 difficult, within one point of the original. The ideal ratio rises to 2.258 for the change predictor and 2.731 for the seven forecasts. A real selector never sees that answer key.",
    )
    b.stop(y)
    b.foot(
        "CREST.md   /   crest_summary.csv   /   crest_grades.csv   /   Bounds for these measured forecasts only"
    )


def exchange(b):
    y = b.section(
        "novel_proof",
        TOPIC + "07",
        "Price one extra disagreement",
        "For each question, look up the earliest layer that offers the final answer. Calculate how much work that would save. Then calculate the larger saving from taking any letter at layer 12.",
        2,
    )
    y = b.heading(
        y,
        "A story with two early exits",
        "Here is an example in invented units of work. With no mistakes allowed, we choose A and B. They save 21 units together. Where should the first permission to disagree go?",
    )
    y = b.table(
        y + 6,
        [117, 126, 126, U - 369],
        [
            ["Question", "Match required", "Any answer", "Extra if kept"],
            ["A", "12", "18", "6"],
            ["B", "9", "18", "9"],
            ["C", "6", "24", "18"],
        ],
        height=24,
        emph=(1, 2),
    )
    y = b.two(
        y + 25,
        (
            "Keep both choices",
            "Use the permission on B to turn 9 into 18. The total becomes 30. Changing A instead would give only 27.",
        ),
        (
            "Make an exchange",
            "Drop B, the smaller protected saving. Let C give any answer and save 24. With A this saves 36, the optimum.",
        ),
    )
    y = b.heading(
        y + 17,
        "Why these two moves suffice",
        "Compare the old optimum and the best plan with one more permission. Draw an arrow for every question that changed category. Its three possible categories are protected, unrestricted and unused.",
    )
    y = b.par(
        y + 6,
        "The arrows form cycles and one path from protected to unrestricted. A cycle preserves all the old counts. A profitable cycle would contradict the original optimum. The path thus gives the entire gain. It goes directly or through unused once.",
    )
    y = b.par(
        y + 6,
        "The gains from successive permissions cannot increase. Comparing plans two permissions apart gives two such paths. Give one path to each copy of the earlier plan and assign each cycle once. The two middle plans together match the two outer savings, so the best middle value is at least their average.",
    )
    y = b.callout(
        y + 5,
        "A calculation we can check",
        "We merged each story's decreasing gains to price the pooled allowance. An independent dynamic program agreed in all 5,946 cases. The public numerical replay reconstructs 22,023 points along the cost curves.",
    )
    b.stop(y)
    b.foot(
        "THEORY sections 777 to 779   /   src/crest.py   /   experiments/crest_replay.py   /   crest_checks.csv"
    )


def votes(b):
    y = b.section(
        "novel_vote",
        TOPIC + "08",
        "Which early answer should we trust?",
        "At each opportunity the reader sees seven sets of scores for A, B, C and D. It may return one of the proposed letters or pay for another layer of evidence.",
        2,
    )
    y = b.heading(
        y,
        "An equation for four competing answers",
        "Start with equal probabilities. Each letter gets a learned score g from the current proposals and their changes. During a step its probability p grows at a rate equal to p times the difference between its score and the current weighted average.",
    )
    b.box(L, y + 4, U, 44, MIST)
    b.label(
        L + U / 2,
        y + 31,
        "New probability = p exp(g) / sum of all p exp(g)",
        11.15,
        MONO,
        TEAL,
        "center",
    )
    y = b.par(
        y + 69,
        "This exact one-step solution follows by differentiation. Repeating it gives the same answer as adding the scores and applying softmax. We can train the scores to predict the final model letter or to choose the human answer.",
    )
    y = b.table(
        y + 9,
        [173, 62, 70, 69, 62, U - 436],
        [
            ["Rule", "Layers", "Ratio", "Agreed", "Right", "Hard"],
            ["Original", "36.00", "1.000x", "1,552", "1,062", "542"],
            ["Predict final letter", "27.94", "1.293x", "1,549", "1,061", "542"],
            ["Protect accuracy", "24.73", "1.459x", "1,275", "1,021", "511"],
            ["Halve the work", "17.44", "2.075x", "582", "538", "292"],
            ["Current votes at 28", "28.00", "1.287x", "1,356", "1,093", "561"],
        ],
        height=22,
        emph=(2, 5),
    )
    y = b.note(
        y + 16,
        "Exploratory replay on the same questions. Ratios compare dense arithmetic, including attempted output projections. They do not measure elapsed time. The last reader always stops at 28. It uses only the seven sets of current scores and their votes.",
    )
    y = b.heading(
        y + 16,
        "Where early information was lost",
        "At layer 12 a match to the final answer was available on 808 questions. The trained selector found just 544. Even perfect stopping with its chosen letters tops out at 1.863 times the original arithmetic efficiency for at most 15 differences.",
    )
    y = b.callout(
        y + 5,
        "A changed guarantee",
        "We used 39 stories to fit the new selectors and 20 to choose stopping rules. These were the previous calibration stories. The earlier 1% protection no longer applies.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "COUNCIL.md   /   council_test_summary.csv   /   council_test_potential.csv   /   THEORY sections 780 to 781"
    )


def verdict(b):
    y = b.section(
        "novel_verdict",
        TOPIC + "09",
        "Imitating a model or getting it right",
        "The new selector reproduced 1,549 of 1,552 letters while saving 22.7% of the question arithmetic. A fixed reader got more of the human answers right at the same price.",
        3,
    )
    y = b.heading(y, "How much did choosing the depth help?")
    y = b.table(
        y,
        [185, 75, 72, 61, U - 393],
        [
            ["Rule and measure", "Adaptive", "Fixed", "Gain", "95% interval"],
            ["Imitate, agreement", "99.81%", "97.05%", "+2.76", "+1.87 to +3.43"],
            ["Imitate, accuracy", "68.36%", "70.17%", "-1.81", "-3.37 to -0.50"],
            ["Protect accuracy", "65.79%", "64.68%", "+1.10", "-0.23 to +2.46"],
            ["Halve work, accuracy", "34.66%", "42.67%", "-8.00", "-10.78 to -5.79"],
        ],
        height=24,
        pt=9.25,
        emph=(1, 2),
    )
    y = b.note(
        y + 17,
        "Gains are percentage points, calculated before rounding. Choose the best mixture of 114 fixed settings within each actual arithmetic budget. Repeat the competition in 5,000 paired story resamples.",
    )
    y = b.heading(
        y + 16,
        "One result worth testing again",
        "The fixed reader trained on human answers at layer 28 corrected 90 mistakes and introduced 59. It got 1,093 right, 31 ahead of the original. We noticed this particular reader after examining the scores. It needs a trial on different stories.",
    )
    y = b.par(
        y + 5,
        "Twelve of the 42 adaptive rules halved the arithmetic. The best of those twelve got just 581 right. None stayed within one point of the original on either quality measure. A faster implementation would still have to address that loss.",
    )
    y = b.heading(
        y + 14,
        "How to check the evidence",
        "The live trial shuffled all 32 readers on one GPU. We verified all 86 story records before opening the grades. Its five primary comparisons used 20,000 paired story resamples and 99% intervals. Two favored the proposed direction, two remained uncertain and the total time favored the original.",
    )
    y = b.callout(
        y + 5,
        "What the archive establishes",
        "The public replay checks the live totals, fixed comparisons, answer changes and intervals from anonymous observations. The later voting study reuses the recorded trajectories. It adds no new timing evidence.",
    )
    b.stop(y)
    b.foot(
        "council_test_effects.csv   /   council_test_fixed.csv   /   experiments/horizon_replay.py"
    )
