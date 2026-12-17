"""Which observation changes a purchase, and what is it worth?"""

from .layout import BOLD, MID, MONO, PALE, RUST, SLATE, TEAL, L, R, U

TOPIC = "AK   /   Paying for evidence      "


def bars(b, y, data, scale, start=184, places=3):
    left = L + start
    span = U - start - 62
    for name, value, color in data:
        b.label(L, y + 10, name, 9.5, BOLD if color == TEAL else MONO, MID, limit=start - 9)
        b.box(left, y, span, 11, PALE)
        b.box(left, y, span * value / scale, 11, color)
        b.label(R, y + 10, f"{value:.{places}f}", 9.7, BOLD, color, "right")
        y += 23
    return y


def signal(b):
    y = b.section(
        "paid_signal",
        TOPIC + "01",
        "What does the reader need to know?",
        "A search returns eight passages. We can keep the cheap quotation or read the first one, two, four or eight passages. How much more information does it take to make this choice well?",
        2,
    )
    y = b.heading(
        y,
        "Four promises about the answers",
        "Stay within one point of eight reads on word overlap and source accuracy overall. Also protect word overlap on 1,244 questions where search placed the source fourth or later, and on 480 where a second model placed it there.",
    )
    y = b.heading(y + 12, "Minimum full reads per question", "")
    y = bars(
        b,
        y - 3,
        [
            ("Same lottery for all", 7.800, SLATE),
            ("Suggested rank", 7.587, SLATE),
            ("Rank and quote length", 7.290, SLATE),
            ("Plus a perfect yes or no", 0.938, TEAL),
            ("Plus one of three signals", 0.372, TEAL),
            ("All outcomes available", 0.330, RUST),
        ],
        8,
        193,
    )
    y = b.note(
        y + 5,
        "Each bar is an optimum in hindsight over 30,000 questions. An ideal sender can see all five outcomes. Its receiver knows the visible features and can share a random draw with the sender.",
    )
    y = b.two(
        y + 22,
        (
            "What does a fraction of a bit buy?",
            "At one full read on average, the decision must contain at least 0.114803 more bits per question beyond rank and length. This lower bound concerns average information shared with the outcomes.",
        ),
        (
            "What fits in a single message?",
            "An ideal yes or no can just reach the target. At 0.9 reads even that perfect signal fails. A real predictor can transmit many bits while missing the clue that matters.",
        ),
    )
    y = b.callout(
        y + 12,
        "Why the hard questions change the result",
        "With just the two overall limits, a lottery using rank and length needs 2.341 reads. Protecting both small groups raises that to 7.290. The task is to recognize those cases without already paying for their answers.",
        warm=True,
    )
    b.stop(y)
    b.foot("CHANNEL.md   /   SIGNAL.md   /   channel_exact.csv   /   THEORY section 635")


def first(b):
    y = b.section(
        "paid_first",
        TOPIC + "02",
        "The first passage has two jobs",
        "It can contain the answer. It can also tell us whether to buy a second passage. In a search across 30,000 questions, allowing a single response to change the decision improved both cost and answer quality.",
        2,
    )
    y = b.heading(y, "Three possible winners, all equally likely")
    x = L + 10
    for j, (label, sub, color) in enumerate(
        (
            ("Read once", "Cost 0.30", MID),
            ("Winner", "Stop here", TEAL),
            ("Otherwise", "Read two more", RUST),
        )
    ):
        xp = x + j * 175
        b.box(xp, y - 3, 131, 52, PALE)
        b.label(xp + 65.5, y + 17, label, 10.3, BOLD, color, "center")
        b.label(xp + 65.5, y + 35, sub, 9.1, MONO, MID, "center")
    b.arrow(x + 132, y + 23, x + 170, y + 23, SLATE)
    b.line(x + 149, y + 23, x + 149, y + 61, SLATE)
    b.line(x + 149, y + 61, x + 416, y + 61, SLATE)
    b.arrow(x + 416, y + 61, x + 416, y + 50, SLATE)
    y = b.par(
        y + 86,
        "If the first read perfectly reveals whether it wins, the total expected cost is 0.30 plus two thirds of 0.60, or 0.70. If it says nothing useful about winning, checking all three costs 0.90. This is an illustration.",
    )
    y = b.heading(y + 12, "What the actual reader heard after the first check")
    y = b.table(
        y - 6,
        [187, 77, 76, 80, U - 420],
        [
            ["Reply available", "Reads", "F1", "Late F1", "Hard F1"],
            ["No reply before commitment", "1.981", "84.408", "64.568", "53.507"],
            ["A single score bit", "1.933", "84.676", "65.362", "55.170"],
            ["Five score groups", "1.929", "84.743", "65.846", "54.792"],
            ["Fifteen combinations", "1.938", "84.775", "66.178", "55.417"],
        ],
        emph=(4,),
        height=24,
    )
    y = b.note(
        y + 16,
        "Same design and price for these four variants. F1 measures overlap with accepted answer words on a scale of 100. Late and hard refer to the two groups defined on the preceding page.",
    )
    y = b.callout(
        y + 11,
        "The price of committing to all the reads",
        "Against the earlier primary policy that tried to predict the final winner in advance, the two-stage policy saved 0.543 reads [0.490, 0.595] and gained 0.291 F1 points [0.200, 0.382]. This comparison changes the policy as well as the observations.",
    )
    b.stop(y)
    b.foot("BEACON.md   /   LANTERN.md   /   lantern_selection.csv   /   THEORY section 651")


def forecast(b):
    y = b.section(
        "paid_source",
        TOPIC + "03",
        "Which passage should win?",
        "The human source is where the accepted answer came from. The winner is the passage whose quotation the exhaustive model prefers. Forecasting one does not automatically protect the other.",
        2,
    )
    y = b.heading(y, "Commit to the entire purchase before opening any response")
    y = b.table(
        y - 4,
        [166, 61, 64, 69, 69, U - 429],
        [
            ["Rule", "Reads", "F1", "Source", "Late F1", "Hard F1"],
            ["First search result", "1.000", "-8.86", "-10.16", "-54.45", "-37.60"],
            ["Largest locator gap", "1.565", "-0.37", "-0.37", "-7.76", "-19.00"],
            ["One-read target", "0.959", "-2.21", "-1.33", "-19.48", "-35.24"],
            ["Predict the source", "2.167", "-0.93", "-0.21", "+0.17", "+0.02"],
            ["Predict the winner", "2.480", "-1.00", "-0.34", "+0.65", "-0.84"],
        ],
        emph=(4,),
        height=24,
    )
    y = b.note(
        y + 16,
        "Three familiar collections of 10,000 questions. Quality columns are changes from reading eight. The unrounded overall F1 loss for the final row was 0.999 point.",
    )
    y = b.heading(
        y + 16,
        "How likely is it that another passage wins?",
        "Suppose the same unusual phrase puts two rivals ahead. Adding their separate risks counts that situation twice. Assuming independence can miss some of it. One extra number helps when available. It measures the chance that any of the seven rivals wins.",
    )
    y = bars(
        b,
        y + 4,
        [
            ("Add, capped at one", 0.752, SLATE),
            ("Assume independence", 0.497, SLATE),
            ("Include the joint risk", 0.125, TEAL),
        ],
        0.8,
        170,
    )
    y = b.note(
        y + 6,
        "Mean reconstruction error in percentage points on the evaluation sample, given aggregate measurements. These are errors in the probability model, separate from errors in predicting its inputs on a new question.",
    )
    y = b.callout(
        y + 10,
        "Why the best forecast need not give the cheapest decision",
        "After two reads, the updated model put the risk of missing the final winner at 9.60%, close to 9.43% observed. The earlier estimate was 8.90%. The new reader spent 0.054 more reads, with an uncertain gain of 0.033 F1 points.",
        warm=True,
    )
    b.stop(y)
    b.foot("BEACON.md   /   CANOPY.md   /   FUSION.md   /   Three distinct experiments")


def resolution(b):
    y = b.section(
        "paid_resolution",
        TOPIC + "04",
        "What a finer grid can settle",
        "With fifteen possible replies from each of eight passages, recording every partial observation would give over four billion states. In this model, a single accumulated score and the set of unread passages suffice.",
        2,
    )
    y = b.two(
        y,
        (
            "Upper limit",
            "Join neighboring values with a straight line. The decision value is convex, so that chord gives an upper limit between the two known points.",
        ),
        (
            "Attainable value",
            "Follow a real plan from one of those points, including what it will do after later responses. This gives a lower limit. Refine the grid where the gap matters.",
        ),
    )
    y = b.heading(y + 17, "The same reply categories at three resolutions")
    y = b.table(
        y - 5,
        [124, 113, 88, 83, U - 408],
        [
            ["Intervals", "Mean gap", "Reads", "F1", "Hard F1"],
            ["8", "0.0063313", "1.9208", "84.766", "54.514"],
            ["32", "0.0006106", "1.9093", "84.766", "55.287"],
            ["128", "0.0000540", "1.9083", "84.757", "55.287"],
            ["Adaptive", "0.0000612", "1.9084", "84.757", "55.287"],
        ],
        emph=(3,),
        height=25,
    )
    y = b.note(
        y + 16,
        "The gap measures model decision value. F1 uses the actual answer keys. A 128-interval grid across all 256 sets of unread addresses has 33,024 entries before associated tables.",
    )
    y += 27
    b.stat(L, y, "117×", "Smaller numerical gap", 143)
    b.stat(L + 162, y, "0.0125", "Full reads saved per question", 166)
    b.stat(L + 342, y, "-0.009", "Change in F1 points", 155, RUST)
    y = b.callout(
        y + 62,
        "The order was already nearly settled",
        "In a separate experiment, searching for the next address after every reply visited 703 states per question. Following a fixed order of predicted benefit and adapting only when to stop visited 79. The two strategies bought different sets just five times in 30,000 questions.",
    )
    y = b.par(
        y + 23,
        "More accurate integration gave a better account of the decision inside the model. The uncertainty that mattered most to the reader was which passage would supply the missing evidence.",
    )
    b.stop(y)
    b.foot("TRAIL.md   /   PRISM.md   /   Evidence and numerical resolution compared separately")


def clock(b):
    y = b.section(
        "paid_clock",
        TOPIC + "05",
        "What if each reply told the time?",
        "Imagine a clock for each passage. The first clock to ring wins. A passage likely to win gets a faster clock. Paying for one observation reveals just that clock's time.",
        2,
    )
    y = b.heading(
        y,
        "Time here measures evidence",
        "A model looks at the paid reply and estimates its chance of winning. We convert that chance into a time under independent exponential clocks. The smallest time seen and the remaining clocks determine the next decision.",
    )
    y = b.par(
        y + 6,
        "Between changes of strategy the value is a straight line in a transformed probability. We can solve for these lines directly. The first decision used just 1,076 pieces on average across all 255 nonempty sets.",
    )
    y = b.heading(y + 14, "Change the solver first, then the measurement")
    y = b.table(
        y - 6,
        [185, 71, 72, 75, U - 403],
        [
            ["Rule", "Reads", "F1", "Late F1", "Hard F1"],
            ["Grid, fifteen categories", "1.908", "84.757", "66.287", "55.287"],
            ["Clocks, same categories", "1.948", "84.781", "65.795", "54.861"],
            ["Clocks, direct probability", "1.670", "84.828", "66.678", "55.190"],
            ["Read all", "8.000", "85.483", "65.451", "55.452"],
        ],
        emph=(3,),
        height=23,
    )
    y = b.note(
        y + 16,
        "The more informative measurement saved 0.278 reads. The exact solution by itself used 0.040 more. On hard questions uncertainty still allowed a loss of more than one F1 point.",
    )
    y = b.two(
        y + 20,
        (
            "An option can be worth buying",
            "A first read tells us whether a second read will win or lose a point, each equally likely. Buying both earns zero on average. Buying the second only when it helps earns half a point for 1.5 reads.",
        ),
        (
            "Learning that value proved harder",
            "One trained rule sometimes stopped even at a price of zero. Fitting the log of the price fixed that failure. At the selected positive price, protecting against losses still required 5.52 reads.",
        ),
    )
    b.stop(y)
    b.foot("CHIME.md   /   SNELL.md   /   RESERVE.md   /   THEORY sections 662 to 673")


def proof(b):
    y = b.section(
        "paid_proof",
        TOPIC + "06",
        "Can we prove it is time to stop?",
        "One bound proves that some purchase will pay for itself. Another proves that even the best future strategy cannot earn back its price. Where the bounds disagree, the decision remains open.",
        2,
    )
    y = b.heading(
        y,
        "A favorite can lose credibility",
        "Suppose only one answer can be returned. Reading might expose a mistake, but no other answer can replace it. A calculation that allows the favorite to gain value and never lose any will overstate the benefit of reading.",
    )
    y = b.heading(y + 14, "How often could we certify an optimal stop?")
    y = bars(
        b,
        y,
        [
            ("Separate fees", 747, SLATE),
            ("Joint constraints on fees", 879, SLATE),
            ("Separate, allow a loss", 943, SLATE),
            ("Joint, allow a loss", 1075, TEAL),
            ("True optimal stops", 1092, MID),
        ],
        1092,
        184,
        0,
    )
    y = b.note(
        y + 5,
        "Exact calculations on 3,072 synthetic decisions at six prices, with zero false certificates. We also proved why even the best separate prices can leave a gap.",
    )
    y = b.heading(
        y + 17,
        "What happens on 30,000 real questions?",
        "Of 79,766 visited decisions, just 54 fell between the bounds. Among 28,949 early exits, 28,895 had a proof under the predicted reply distribution. Its accuracy remains a separate empirical question.",
    )
    y = b.callout(
        y + 9,
        "The remaining error is visible at the same price",
        "Using the same 1.694 purchases per question, the old quotation selector scored 85.41 F1 versus 84.92 for the new one. Changing the purchase weights in a later study gave a secondary rule at 1.452 reads that narrowly met all four quality criteria.",
        warm=True,
    )
    b.stop(y)
    b.foot("CEILING.md   /   SEPARATOR-PROOF.md   /   VERDICT.md   /   TILT.md")


def cheaper(b):
    y = b.section(
        "paid_open",
        TOPIC + "07",
        "Who needs even one full read?",
        "A small model has already proposed a quotation. A second model can check or replace it. Before building another stopping rule we asked which decision would save the most if we could make it perfectly.",
        2,
    )
    y = b.heading(y, "Minimum average reads on 3,072 design questions")
    y = bars(
        b,
        y + 1,
        [
            ("Two common prices", 1.272068, SLATE),
            ("Perfect stopping", 0.719104, SLATE),
            ("Perfect opening", 0.353969, TEAL),
            ("Both perfect", 0.288036, MID),
        ],
        1.3,
        162,
    )
    y = b.note(
        y + 5,
        "The final choice follows the direct score. Perfect decisions use the answer key in hindsight. The first row optimizes a mixture across every opening and continuation price in the tested family.",
    )
    y = b.heading(
        y + 16,
        "Why another round of price tuning could not get there",
        "Even choosing among all paid replies that could survive a rank bonus required 1.111 reads with the two common prices. Permitting any paid reply reduced the minimum to 0.995. Permitting the original proposal too brought it to 0.912.",
    )
    y = b.heading(
        y + 13,
        "An observation we can afford before opening",
        "Approach the quotation from each side. Every time a question word appears, renew its strength. Let the strength decay with distance over 4, 16 or 64 tokens. Compare the result with ordinary counts inside windows of the same widths.",
    )
    y = b.callout(
        y + 8,
        "The practical test is which examples can go unchecked",
        "On 2,709 questions where the initial source was correct, mean squared error for predicting the shortfall fell from 0.12159 to 0.11617. Fixed windows reached 0.11686. The difference between the two was uncertain. Neither result guaranteed safe early exits.",
    )
    b.stop(y)
    b.foot("SWEEP.md   /   LEVER.md   /   NEARBY.md   /   The proposal cost is common to all rows")


def competitors(b):
    y = b.section(
        "paid_menu",
        TOPIC + "08",
        "Give the rival the same starting order",
        "If one reader can put the right passage first more often, an apparent gain from stopping early may come from its ranking. We gave the fixed reader all 1,800 additional combinations of order, scoring and depth.",
        2,
    )
    y = b.heading(y, "Full reads required per question")
    y = b.table(
        y - 4,
        [147, 84, 80, 84, U - 395],
        [
            ["Questions", "108 fixed", "1,908 fixed", "Field", "Word order"],
            ["Original 30,000", "5.037", "3.811", "1.638", "1.392"],
            ["SQuAD development", "3.555", "2.612", "1.950", "1.654"],
            ["AdversarialQA", "1.346", "1.216", "4.363", "3.896"],
        ],
        emph=(1,),
    )
    y = b.note(
        y + 15,
        "Fixed entries can mix depths independently of the question. Each column gives their minimum for the four sample means, or the actual work of a previously selected adaptive rule.",
    )
    y = b.heading(y + 17, "How much better was F1 at that same work?")
    y = b.table(
        y - 5,
        [141, 176, U - 317],
        [
            ["Questions", "Field less fixed", "Word order less fixed"],
            ["Original 30,000", "+0.886 [0.654, 1.076]", "+1.521 [1.287, 1.725]"],
            ["SQuAD development", "-0.022 [-0.398, 0.295]", "-0.006 [-0.460, 0.353]"],
            ["AdversarialQA", "-0.652 [-1.499, -0.254]", "-1.262 [-2.079, -0.868]"],
        ],
        emph=(3,),
        accent=RUST,
        height=25,
        pt=9.0,
    )
    y = b.note(
        y + 15,
        "The primary rule used the exponential field. A secondary setting used counts and word order. Both estimated when a rival could supply a winning reply.",
    )
    y = b.callout(
        y + 12,
        "How a 3.18× comparison changed",
        "An earlier transfer test on SQuAD development took 1.87 reads against a fixed minimum of 5.94. Later readers faced much stronger competition. The full comparison here gives only 1.34× for the field on development, with no clear F1 gain at equal work.",
        warm=True,
    )
    b.stop(y)
    b.foot("CROSSING.md   /   OVERTAKE.md   /   YARDSTICK.md   /   Counts from recorded replies")
