"""The observation model, its numerical resolution, and a field of training histories."""

from .layout import BOLD, GRAY, INK, MID, MIST, RUST, TEAL, L, R, U, row

TOPIC = "BC   /   How much to read     "
MAIN = "twice_0.75_3_0.9_0.06"


def model(b):
    y = b.section(
        "plan_model",
        TOPIC + "01",
        "What would one more read be worth?",
        "Imagine two likely passages. You can spend the same effort on both, or look at the first one and decide whether the second would change the answer.",
        0,
    )
    y = b.heading(y, "A worked example with two possible replies")
    y = b.par(
        y,
        "Suppose just one passage is useful. Give the first a 60% chance and the second 40%. A positive reply is 80% likely at the useful passage and 20% likely at the other. Assume independent replies given that choice. Award one for selecting the right passage if read, 0.9 if unread. Charge 0.06 for each read.",
    )
    y += 14
    x = L + 176
    for j, (label, sub, z) in enumerate(
        (
            ("Positive   ·   56%", "Stop and keep the first passage.", TEAL),
            ("Negative   ·   44%", "Read the second before choosing.", RUST),
        )
    ):
        a = y + j * 53
        b.box(x, a, U - 176, 45, MIST if not j else GRAY)
        b.label(x + 13, a + 17, label, 10.15, BOLD, z)
        b.label(x + 13, a + 33, sub, 9.3, color=MID)
        b.line(x - 25, a + 22, x, a + 22, z, 1.3)
    b.line(x - 25, y + 22, x - 25, y + 75, MID, 1.2)
    b.line(L + 113, y + 48, x - 25, y + 48, MID, 1.2)
    b.label(L, y + 52, "Read the first", 11.4, BOLD, INK)
    y = b.note(
        y + 115,
        "The positive probability is 0.6 × 0.8 + 0.4 × 0.2. If the first reply is positive, even a second positive leaves the first passage ahead.",
    )
    y = b.heading(y + 17, "Expected reward for the best final choice")
    table = [
        ["Which passages are checked?", "Gross reward", "Mean cost", "Net reward"],
        ["Neither", "0.5400", "0.0000", "0.5400"],
        ["First only", "0.7680", "0.0600", "0.7080"],
        ["Both", "0.8320", "0.1200", "0.7120"],
        ["Follow the first reply", "0.8320", "0.0864", "0.7456"],
    ]
    y = b.table(y, [U - 265, 96, 79, 90], table, emph=(4,), height=21.5)
    y = b.callout(
        y + 15,
        "Why this example works",
        "After a negative first reply, two further outcomes matter. A positive second reply favors the second passage. Two negatives favor the first. Buying that distinction selectively saves the cost of the second read on 56% of requests.",
    )
    b.stop(y)
    b.foot(
        "Illustrative probabilities   /   THEORY §§842 to 843   /   The actual model uses noisy continuous signals"
    )


def allocate(b):
    y = b.section(
        "plan_use",
        TOPIC + "02",
        "Who received the extra observations?",
        "The planner forecasts the worth of a reply from an unread region. It can stop immediately, or buy one read and then choose a second batch. The joint network supplies each actual reply.",
    )
    y = b.heading(y, "Reading budgets assigned to 1,800 questions")
    d = [row("cedar_allocation", primary=1, reads=k) for k in range(1, 9)]
    w = (U - 6) / 8
    for i, r in enumerate(d):
        n = int(r["questions"])
        z = L + 3 + (i + 0.5) * w
        h = 99 * n / 705
        b.box(z - 17, y + 112 - h, 34, h, TEAL if i < 2 else RUST)
        b.label(z, y + 104 - h, f"{n:,}", 9.4, BOLD, INK, "center")
        b.label(z, y + 129, str(i + 1), 9.2, BOLD, MID, "center")
    b.line(L, y + 112, R, y + 112)
    y = b.note(
        y + 148,
        "Neural reads per question. Everyone received at least one. The 705 questions on the left stopped there. Five reached seven. The planner did not spend its last available read.",
    )
    y = b.heading(y + 18, "How this forecast uses a differential equation")
    y = b.par(
        y,
        "Picture a noisy signal at each passage. The signal drifts up if a passage is useful, down otherwise. We can calculate the distribution of its final value. One estimate puts possible outcomes into eight bins. Integrating over these outcomes prices a whole batch of observations.",
    )
    y = b.two(
        y + 17,
        (
            "One assumption that helps",
            "With equal prices and the same symmetric observation law, a best single batch can be taken from the front of the current ranking.",
        ),
        (
            "Where it can go wrong",
            "Real passages vary in cost. Relevant passages may support each other. The new network score need not follow the proposed distribution.",
        ),
    )
    y = b.callout(
        y + 14,
        "What was selected in advance",
        "Of 1,836 configurations tested on 16 validation books, the chosen rule reached 701 complete matches in 1,440 excerpts. It awards 90% credit for identifying a useful passage without a joint read and charges 0.06 per observation.",
    )
    b.stop(y)
    b.foot("cedar_validation.csv   /   cedar_allocation.csv   /   Same 60 evaluation books")


def comparisons(b):
    y = b.section(
        "plan_results",
        TOPIC + "03",
        "Did the planner choose well?",
        "Assigning the same reading counts to random questions within each book would produce 2,629.5 complete quotations on average. The planner found 2,701.",
    )
    y = b.heading(y, "Replay of 5,400 excerpts from recorded observations")
    table = [["Reading policy", "Reads", "Input tokens", "Matches"]]
    for label, mode, key in (
        ("Two fixed", "bekko_late", "fixed2"),
        ("Forecast twice", "cedar", MAIN),
        ("Forecast after each", "cedar", "step_1.5_1_0.9_0.015"),
        ("Earlier, after each", "bekko_late", "next_1_8_6"),
        ("Earlier, twice", "bekko_late", "second_1_8_5"),
        ("Three fixed", "bekko_late", "fixed3"),
        ("Four fixed", "bekko_late", "fixed4"),
    ):
        d = row("cedar_summary", mode=mode, method=key)
        table.append([label, *[f"{int(d[k]):,}" for k in ("reads", "tokens", "hits")]])
    y = b.table(y, [U - 265, 75, 105, 85], table, emph=(2,), height=20.5)
    y = b.note(
        y + 13,
        "Compared with the earlier two-round rule, the new one rescued 24 excerpts, spoiled 36 and used 15.5% fewer joint input tokens. None of the 10,000 random redistributions reached its score.",
    )
    y = b.heading(y + 17, "Two ways to charge for the work")
    table = [
        ["Fixed alternatives at equal cost", "Net gain in points", "95% interval"],
        ["33 counts, same memory and tokens", "+1.03", "+0.40 to +1.58"],
        ["1,418 policies, same arithmetic", "+0.46", "-0.60 to +0.99"],
    ]
    y = b.table(y, [U - 234, 114, 120], table, emph=(1,), height=23)
    y = b.note(
        y + 13,
        "The second comparison lets readers using smaller networks process more tokens within the price. Each comparison gives the fixed side its best expected mixture on the evaluation distribution.",
    )
    y = b.callout(
        y + 14,
        "The stricter quality floor was 2,699",
        "The new rule cleared it by two hits. When we selected the floor anew in each sample of 60 books it passed 2,560 times in 10,000 draws. That is weak evidence of transferable quality at this price.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "cedar_summary.csv   /   cedar_shuffle.csv   /   cedar_prices.csv   /   cedar_changes.csv"
    )


def resolution(b):
    y = b.section(
        "plan_bins",
        TOPIC + "04",
        "How much resolution was enough?",
        "Keep the equation and the neural reader fixed. Vary only the number of bins for a hypothetical observation. The planner is allowed to change how much real evidence it buys.",
    )
    y = b.heading(y, "Purchases and complete quotations")
    data = [["Observer", "Skip all", "Reads", "Input tokens", "Matches"]]
    for k in (1, 2, 4, 8, 16, 128, 4096, 0):
        name = "Continuous" if not k else f"{k:,} bin" + ("s" if k != 1 else "")
        if k and k <= 128:
            v = row("cedar_resolution", primary=1, bins=k)
            keys = ("skips", "reads", "tokens", "hits")
        else:
            v = row("alder_paths", method=MAIN, bins=k)
            keys = ("skipped", "reads", "tokens", "matches")
        data.append([name, *[f"{int(v[f]):,}" for f in keys]])
    y = b.table(y, [U - 332, 70, 69, 105, 88], data, emph=(4, 8), height=22)
    y = b.note(
        y + 13,
        "The endpoint for the continuous model requires integrating an unbounded normal distribution. All 3,600 decisions in this policy were resolved without a discrete fallback.",
    )
    y = b.heading(y + 18, "A bigger field did two different things")
    y = b.two(
        y,
        (
            "One to eight bins",
            "The ability to distinguish different replies changed the plan. The reader bought 2,856 additional observations. It obtained 244 extra complete phrases.",
        ),
        (
            "Eight bins to a continuum",
            "Nineteen questions received different reading budgets. Two extra phrases qualified. Above 128 bins even the purchase counts stayed fixed.",
        ),
    )
    y = b.callout(
        y + 14,
        "Which effect belongs to resolution?",
        "Changing the forecasts changed some decisions. More real evidence was then purchased. This does not show that finer numerical evaluation of a fixed memory provides more information at equal cost.",
    )
    b.stop(y)
    b.foot("cedar_resolution.csv   /   alder_paths.csv   /   One fixed set of policy parameters")


def integral(b):
    y = b.section(
        "plan_integral",
        TOPIC + "05",
        "A cheaper way to compute a decision",
        "There is no need to evaluate every possible reply. Ask how likely it is that at least one of the proposed reads will beat a given score. Its expected improvement is an area.",
    )
    y = b.heading(y, "The chance of a score above a threshold")
    z = L + 44
    w = U - 70
    h = 112
    b.line(z, y + 1, z, y + h, MID)
    b.line(z, y + h, z + w, y + h, MID)
    for k, label in ((0, "1"), (0.5, "0.5"), (1, "0")):
        b.label(z - 10, y + k * h + 3, label, 8.5, color=MID, align="right")

    def value(t):
        return 1 - (1 - (1 - t) ** 3) * (1 - (1 - t) ** 5)

    for j in range(100):
        a, bx = j / 100, (j + 1) / 100
        b.box(z + w * a, y + h * (1 - value(bx)), w / 100, h * value(bx), MIST if j >= 29 else GRAY)
        b.line(z + w * a, y + h * (1 - value(a)), z + w * bx, y + h * (1 - value(bx)), TEAL, 1.8)
    b.line(z + w * 0.29, y, z + w * 0.29, y + h, RUST, 1.3, [3, 2])
    b.label(z + w * 0.29 + 7, y + 6, "Current outside option", 9.1, BOLD, RUST)
    b.label(z + w, y + h + 16, "Higher threshold   >", 9.15, color=MID, align="right")
    y = b.note(
        y + h + 35,
        "Illustration for two independent scores under the reference law. The area to the right of the orange line gives the expected gain above the current outside option. Each proposed batch can have a different outside option.",
    )
    y = b.heading(y + 18, "Compute only enough area to separate the choices")
    y = b.par(
        y,
        "First bound each curve over an interval from its two endpoint values and its average. The average is available in closed form. Combine the two bounds across the proposed observations. Refine the intervals that leave the most doubt between the best two plans.",
    )
    y = b.par(
        y + 10,
        "Stop when one plan’s lower value, after charging for the reads, exceeds every other upper value. If that still fails after 64 additional knots, use an exact merge for the finite experiment.",
    )
    y = b.callout(
        y + 12,
        "What the calculation certifies",
        "The expected winner is determined for a specific model of replies. That model supposes one useful location. Selecting the correct number under those assumptions says little about an actual question requiring several sources.",
    )
    b.stop(y)
    b.foot("THEORY §§851 to 854   /   Expected reward of a prefix under a reference measure")


def timing(b):
    y = b.section(
        "plan_clock",
        TOPIC + "06",
        "When the large field pays off",
        "At 128 outcomes per observation, integrating bounds made the same 3,600 purchase decisions 9.84 times faster than the quicker exact algorithm. The saving was 54 milliseconds.",
    )
    y = b.heading(y, "Time for the main two-round plan, milliseconds")
    items = [["Bins", "Sort", "Merge", "Bound", "Speed ratio"]]
    for m in (8, 128, 4096):
        group = [
            row("alder_cost", method=MAIN, bins=m, solver=k) for k in ("sort", "merge", "enclose")
        ]
        items.append(
            [
                f"{m:,}",
                *[f"{1000 * float(x['seconds']):,.2f}" for x in group],
                f"{float(group[-1]['ratio']):.2f}×",
            ]
        )
    y = b.table(y, [U - 391, 96, 98, 94, 103], items, emph=(2,), height=24)
    y = b.note(
        y + 13,
        "Medians of seven paired repeats with shuffled order. The ratio is the quicker exact time divided by time for the bound, including fallbacks. All received the same posterior states. Neural reading and preparation are separate.",
    )
    y = b.heading(y + 17, "Where a proof reduces the work")
    y = b.two(
        y,
        (
            "At 128 outcomes",
            "The exact merge inspected 1,635,433 events. The bound required 165,831 marginal probes and 1,167,848 comparisons. No fallback was needed.",
        ),
        (
            "At 4,096 outcomes",
            "Only one decision went to the exact merge. The seven paired speed ratios ranged from 223 to 229. A finer calculation found no extra quotations.",
        ),
    )
    y = b.heading(y + 16, "Where a direct answer still wins")
    y = b.par(
        y,
        "At eight outcomes all four tested planners were faster with a direct calculation. When just one read was under consideration, a single search for a cutoff beat the new bound at every tested size.",
    )
    y = b.callout(
        y + 13,
        "51,402 finite decisions agreed",
        "Across four planners, the number of exact fallbacks rose from zero at eight outcomes to 38 at 128 and 59 at 4,096. An independent integral checked another 5,160 continuous values. The proof assumes real arithmetic.",
    )
    b.stop(y)
    b.foot("alder_jobs.csv   /   alder_timing.csv   /   alder_cost.csv   /   alder_continuous.csv")


def diffusion(b):
    y = b.section(
        "plan_heat",
        TOPIC + "07",
        "Can we learn the gain from experience?",
        "Each point describes a question’s ranking and the part already checked. Diffuse the training mass and the observed change in success separately. Their ratio forecasts the value of one more read.",
    )
    y = b.heading(y, "How many examples changed the answer score?")
    nums = (138, 54, 38, 15, 3, 6, 4, 0)
    w = U / 8
    for i, n in enumerate(nums):
        x = L + w * (i + 0.5)
        h = 87 * n / 138
        b.box(x - 14, y + 104 - h, 28, h, TEAL)
        b.label(x, y + 98 - h, str(n), 9.2, BOLD, INK, "center")
        b.label(x, y + 121, str(i + 1), 9, color=MID, align="center")
    b.line(L, y + 104, R, y + 104)
    y = b.note(
        y + 141,
        "Step number. Of 5,760 transitions on 720 training questions, only 258 changed the count of successful excerpts. We withheld each book when fitting the scoring models that supplied its training observations.",
    )
    y = b.heading(y + 17, "A numerical problem we could fix")
    y = b.par(
        y,
        "Following a smoothed forecast repeatedly can give dense neighborhoods extra influence. Suppose all eight observations are compulsory. The true average increase in the training sample was 0.16944 complete quotations per question. One smoothed forecast predicted 0.14879.",
    )
    y = b.par(
        y + 9,
        "Giving every row and column of the training transition matrix unit mass preserved this average. The largest drift over all balanced tests fell below a trillionth of a quotation per question.",
    )
    y = b.callout(
        y + 13,
        "What the average leaves out",
        "A model can predict the correct total improvement and assign it to the wrong questions. It can also combine a first gain from one book with a second gain that was possible only in a different one.",
    )
    b.stop(y)
    b.foot("larch_training.csv   /   larch_balance.csv   /   THEORY §§855 to 857")


def learned(b):
    y = b.section(
        "plan_uniform",
        TOPIC + "08",
        "When learning chooses a fixed policy",
        "The selected model gave every question seven neural reads. Mixing uniformly across every training example did better on the validation criterion than any tested local forecast in its family.",
    )
    y = b.heading(y, "Decisions from changes in the displayed evidence")
    table = [["Forecast", "Validation", "Reads", "Input tokens", "Hits"]]
    for label, key in (
        ("Future choices", "option"),
        ("Next change only", "next"),
        ("Read all eight", "terminal"),
        ("Current error", "error"),
        ("One batch", "batch"),
        ("Two batches", "twice"),
    ):
        x = row("larch_summary", role=key)
        v = row("larch_choices", role=key)
        table.append([label, v["hits"], *[f"{int(x[j]):,}" for j in ("reads", "tokens", "hits")]])
    y = b.table(y, [U - 307, 79, 64, 100, 64], table, emph=(1,), height=22)
    y = b.note(
        y + 13,
        "The validation target was 700 of 1,440 excerpts. The last three columns refer to 5,400 excerpts on the same 60 books. Two controls missed the validation target and retained their best observed settings.",
    )
    y = b.heading(y + 17, "More successes at a high cost")
    y = b.par(
        y,
        "The model with future choices improved 80 excerpts and worsened 35 compared with the earlier observation planner. The extra 45 successes required 3.21 times as much neural input. Shuffling the budgets had no effect. Every question already had the same budget.",
    )
    y = b.par(
        y + 10,
        "Choosing from the next change alone was much less expensive. At 2,680 successes this alternative missed the basic target by two. The earlier forecast based on possible observations spent less and found 21 more complete quotations.",
    )
    y = b.callout(
        y + 13,
        "What to take forward",
        "The signal we care about most is sparse. A useful model must learn which reply can change the evidence without assuming that every weak answer is repairable.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "larch_choices.csv   /   larch_summary.csv   /   larch_changes.csv   /   larch_prices.csv"
    )
