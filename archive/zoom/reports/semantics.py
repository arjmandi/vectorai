"""What higher resolution does for an attention head, editor, paragraph and explanation."""

from math import exp

from .layout import (
    BOLD,
    DARK,
    GRAY,
    INK,
    MID,
    MIST,
    MONO,
    RUST,
    SKY,
    SLATE,
    TEAL,
    L,
    U,
)


def attention(b):
    y = b.section(
        "attention",
        "J   /   From attention to an explanation      01",
        "A word with no effect",
        "A word may receive most of a head's attention. If its value already equals the head's output, suppressing the word leaves that output unchanged. We can compute this effect without decoding a summary.",
        0,
    )
    y = b.heading(y, "Intervene at the first decoder position")
    y = b.par(
        y,
        "In one head, collect the subwords of a word. Let their attention share be a and their mean value be u. Subtract t from their query-key scores and hold everything upstream fixed. The head output m follows a differential equation.",
    )
    b.box(L, y, U, 54, MIST)
    b.label(L + 14, y + 21, "a(t) = a exp(-t) / (1 - a + a exp(-t))", 11, MONO, DARK)
    b.label(L + 14, y + 40, "dm/dt = -a(t) [u - m(t)]", 11, MONO, DARK)
    y += 80
    b.label(L, y, "One head, three hypothetical words", 11.4, BOLD, INK)
    y += 22
    x = L + 21
    w = 239
    for v in (0, 0.25, 0.5):
        h = y + 99 - 198 * v
        b.line(x, h, x + w, h, GRAY, 1)
        b.label(x - 5, h + 2.7, f"{v:g}", 7.8, MONO, SLATE, "right")
    for j in range(5):
        b.label(x + w * j / 4, y + 115, str(j), 8.2, MONO, SLATE, "center")
    for i, (a, d, c) in enumerate(((0.70, 0, SKY), (0.20, 2, TEAL), (0.08, 1.3, RUST))):

        def distance(t, aa=a, dd=d):
            return aa * (1 - exp(-t)) * dd / (1 - aa + aa * exp(-t))

        b.polyline([(x + w * j / 80, y + 99 - 198 * distance(j / 20)) for j in range(81)], c, 2.1)
        left = L + 284
        b.dot(left, y + 4 + i * 21, 3.3, c)
        b.label(left + 11, y + 7 + i * 21, f"Share {a:.0%}    Distance {d:.1f}", 9.5, MONO, c)
    b.par(
        y + 76,
        "The curve measures movement from the original output. Distance is how far the word's value lies from that output.",
        L + 281,
        U - 281,
        9.2,
        12.7,
        color=MID,
    )
    b.label(x + w / 2, y + 131, "Amount subtracted, t", 8.5, BOLD, SLATE, "center")
    y = b.par(
        y + 158,
        "We measured attention and displacement in actual BART and PEGASUS heads. A model combined these quantities with text, links and encoder projections to select an excerpt. Direct head checks differed by less than 0.00006. The two models still missed words in 170 and 145 accounts because their input stopped at 1,024 tokens.",
    )
    y = b.callout(
        y + 8,
        "What this tells us about a book",
        "The response belongs to a particular head at a particular position. It cannot supply the source words by itself. A generated headline plus a guided quotation beat two generated views by 1.63 ROUGE-L points. That gain includes other features and a change of task.",
    )
    b.stop(y)
    b.foot(
        "evidence/FIRST.md   /   src/removal.py   /   first_test_diff.csv   /   Theory 105   /   See page 8"
    )


def release(b):
    y = b.section(
        "release",
        "J   /   From attention to an explanation      02",
        "Make every earlier word stay",
        "On 511 of 908 long accounts, choosing the two best displays independently would have withdrawn at least one word. We gave each word a release time so that once it appeared it could stay.",
        0,
    )
    y = b.heading(y, "The purpose of the view changes")
    y = b.par(
        y,
        "Short labels might name the parties, while a longer account can also tell us what happened. Predict rates for both purposes, allow adjacent words to be worth more together and preserve recognized qualifications. Optimize the whole slider at once.",
    )
    y = b.table(
        y + 2,
        [U - 236, 52, 55, 61, 68],
        [
            ["Multi-LexSum", "Tiny", "Short", "Equal", "Paired"],
            ["Extend a tiny choice greedily", "22.23", "41.80", "32.02", "29.84"],
            ["Independent choices", "22.68", "44.06", "33.37", "31.77"],
            ["Four slider positions", "12.03", "39.05", "25.54", "23.84"],
            ["25 slider positions", "22.80", "43.98", "33.39", "31.83"],
            ["Continuous release times", "22.94", "43.98", "33.46", "31.87"],
            ["Released model rewrites", "25.84", "42.59", "34.22", "33.66"],
        ],
        emph=(5,),
        height=24,
    )
    y = b.note(
        y + 14,
        "ROUGE-L points. Tiny and short use 48 and 144 words at most. Equal gives the two scores the same weight over 312 and 616 references. Paired uses the 312 accounts with both references.",
    )
    y = b.two(
        y + 15,
        (
            "How much did continuity cost?",
            "The continuous view retained 99.89% of the integrated reward the model could earn by retracting words. The cue checks never broke a marked dependency. Unrecognized exceptions remain possible.",
        ),
        (
            "What did people actually write?",
            "Against the two generators the continuous reader lost 0.76 points [-1.69, +0.12] overall. Requiring both human references increased that loss to 1.80 points [0.83, 2.85].",
        ),
    )
    y = b.callout(
        y + 7,
        "A numerical improvement that matters at first",
        "Replacing four slider positions with 25 lifted the score from 25.54 to 33.39. Going all the way to a continuous solution added 0.07. Fixing the first coarse approximation was useful. Improving how the reader predicts meaning matters more now.",
        warm=True,
    )
    b.stop(y)
    b.foot("evidence/REVEAL.md   /   reveal_graph_test_audit.csv   /   Theory 99 to 104")


def corrections(b):
    y = b.section(
        "corrections",
        "J   /   From attention to an explanation      03",
        "When continuous is faster",
        "Start with a grid. Move each group of words entering at the same time to its best point within half a grid cell. This correction preserves order. It gives the continuous solution a stronger competitor.",
        1,
    )
    y = b.heading(y, "Time to plan the 908 accounts")
    y = b.table(
        y + 1,
        [U - 317, 65, 68, 67, 61, 56],
        [
            ["Loss per word", "Nodes", "Grid, s", "Exact, s", "Ratio", "Diff."],
            ["0.0001", "49", "0.159", "0.412", "0.39×", "104"],
            ["0.00001", "145", "0.415", "0.412", "1.01×", "22"],
            ["0.000001", "289", "0.797", "0.412", "1.94×", "8"],
            ["0.0000001", "961", "2.579", "0.412", "6.27×", "0"],
        ],
        emph=(3,),
        height=24,
    )
    y = b.note(
        y + 14,
        "Grid times include correction. Exact denotes the continuous algorithm in floating point. Diff. counts accounts showing different screens. On development we selected the number of grid nodes for each loss target.",
    )
    y = b.heading(y + 17, "Could a nearly optimal reader have shown different words?")
    y = b.par(
        y,
        "Fix one word at a proposed time. Combine the best schedules to its left and right. Exclude times that would now be too expensive. Check whether every remaining time classifies the word the same way at each of our screens, accounting for the word cap.",
    )
    y = b.table(
        y + 2,
        [U - 227, 103, 124],
        [
            ["Allowed loss per word", "Both certified", "Seen to change"],
            ["Numerical allowance only", "812 of 908", "0"],
            ["Plus 0.00000001", "610 of 908", "1"],
            ["Plus 0.000001", "89 of 908", "4"],
            ["Plus 0.0001", "0 of 908", "648"],
        ],
        emph=(3,),
        height=22.5,
    )
    y = b.callout(
        y + 15,
        "Unresolved is an important outcome",
        "At a tolerance of one millionth, 89 pairs of displays passed the sufficient check and four had an actual alternative. The other 815 remained unresolved. These are mathematical checks with numerical padding. They do not prove outward rounding or factual accuracy.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "REVEAL-GRID.md   /   reveal_grid_test.csv   /   reveal_guard_book_audit.csv   /   REVEAL-AUDIT.md"
    )


def fragments(b):
    y = b.section(
        "fragments",
        "J   /   From attention to an explanation      04",
        "A clue inside a paragraph",
        "A short phrase can matter little to the average representation of a long paragraph. We stored groups of roughly 23 words as additional clues, while still returning whole paragraphs to readers.",
        0,
    )
    y = b.heading(y, "Finding every reference within a word limit")
    y = b.table(
        y + 2,
        [U - 291, 77, 69, 67, 78],
        [
            ["Book view", "Earlier", "New", "Gain", "Interval"],
            ["512 words", "35.84%", "36.73%", "+0.88", "0.09, 1.91"],
            ["1,024 words", "41.64%", "42.83%", "+1.19", "0.45, 1.84"],
            ["1,536 words", "43.96%", "46.05%", "+2.09", "0.75, 3.50"],
        ],
        emph=(2,),
        height=26,
    )
    y = b.note(
        y + 15,
        "Complete paragraph recovery, averaged equally over 19 novels and 1,861 requests. The main 1,024-word setting improved 15 titles, tied two and lost two. Other limits are exploratory. Gains use unrounded scores.",
    )
    y = b.heading(y + 15, "How the smaller clues are used")
    y = b.par(
        y,
        "The system scores a question as a whole and as up to eight pieces. For a paragraph, start with the mean of its local matches and tilt their weights toward the best ones. The rate of change is the variance of the tilted scores. This path connects an average with a maximum.",
    )
    y = b.two(
        y + 13,
        (
            "What made the difference",
            "The 512-way ranking model and the way it filled the page both changed. On an unreviewed ranking, adding intermediate values to the mean and maximum gave just 0.11 coverage points [-0.05, +0.28].",
        ),
        (
            "What it cost",
            "Across all 20 test volumes, 222,546 groups required an extra 88.50 MB. Building them took 900.73 seconds alongside other work. The original book and paragraph index cost extra.",
        ),
    )
    y = b.callout(
        y + 8,
        "Be careful with the four-source questions",
        "At 1,024 words the fraction of supporting paragraphs found improved from 41.70% to 43.60%. The fraction of questions with every paragraph found went from 3.59% to 3.11%. Across the main group the new view showed 5.50 more paragraphs per answer on average.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "evidence/FRAGMENTS.md   /   completion_words_test.csv   /   completion_words_extra.csv   /   Theory 107"
    )


def balance(b):
    y = b.section(
        "balance",
        "J   /   From attention to an explanation      05",
        "What belongs together?",
        "For one question a passage can be crucial because it connects two others. Can an equation change the chance of those passages occurring together, while keeping each passage's expected share of the answer?",
        2,
    )
    y = b.heading(y, "Hold one prediction fixed while changing a second")
    y = b.par(
        y,
        "Imagine several possible explanations. Each specifies how many sources are needed, how many are on hand and a distribution over their locations. Give each passage a correction x. Multiply its weight in every explanation by exp(x) and adjust x until the average shares match a trusted estimate.",
    )
    b.box(L, y, U, 44, MIST)
    b.label(L + 14, y + 26, "dx/dt = log(target share) - log(current share)", 11, MONO, DARK)
    y = b.note(
        y + 61,
        "The same adjustment for a passage applies across explanations. With a compatible positive target, the model's convex potential decreases. Shifting every x by a common amount leaves the result unchanged.",
    )
    y = b.heading(y + 14, "1,858 uniquely aligned questions across 19 novels")
    y = b.table(
        y + 2,
        [U - 248, 86, 80, 82],
        [
            ["Distribution over sources", "Set loss", "Inclusion", "Share"],
            ["One component", "5.95279", "1.30892", "0.21359"],
            ["Mixture of topics", "5.92024", "1.32464", "0.21637"],
            ["Mixture with matched shares", "5.88440", "1.30909", "0.21359"],
        ],
        emph=(3,),
        height=24,
    )
    y = b.note(
        y + 14,
        "Lower is better. Set loss is conditional log loss in nats at the known counts, for evaluation only. Inclusion and share are summed squared errors. The last column agrees by design.",
    )
    y = b.two(
        y + 16,
        (
            "Probability improved",
            "Conditional loss fell 0.0684 nats [0.0355, 0.0991] versus one component. The model assigned more probability to combinations that actually appeared in the references.",
        ),
        (
            "The final reading did not",
            "On 1,861 requests, the new rule found all required evidence in eight paragraphs on 40.78% against 41.03% for direct ranking. The difference was inconclusive.",
        ),
    )
    y = b.callout(
        y + 7,
        "A separate saving for the solver",
        "Across three designs the adaptive solve met its mathematical tolerance on all 5,859 requests. Twelve fixed steps already chose the same sets, but left 570 bounds unresolved. Paying for a guarantee and paying for an answer can cost different amounts.",
    )
    b.stop(y)
    b.foot(
        "evidence/BALANCE.md   /   balance_test_calibration.csv   /   balance_repair.csv   /   Theory 111 to 113"
    )


def bids(b):
    y = b.section(
        "bids",
        "J   /   From attention to an explanation      06",
        "Put a price on a second opinion",
        "A reader has room for 1,024 words. A machine can pay a specialist to inspect up to 32 passages. A passage whose score is uncertain can still be a poor use of the specialist's time.",
        2,
    )
    y = b.heading(y, "Ask when a new score can change the page")
    y = b.par(
        y,
        "First solve for the best page that leaves the passage out. Then reserve space for it and compute how much value is left. The difference is what the passage must earn to be included. Price the chance of crossing that threshold, accounting for the cost of the new review.",
    )
    y = b.table(
        y + 3,
        [U - 305, 54, 69, 71, 55, 56],
        [
            ["Service", "Pairs", "Warm s", "First s", "All", "Share"],
            ["Skip all reviews", "0", "161.80", "2,841.09", "40.89", "65.24"],
            ["Eight fixed", "8", "721.84", "3,401.13", "41.60", "66.39"],
            ["Earlier allocation", "8.61", "744.95", "3,424.24", "41.84", "66.49"],
            ["Two waves at a quarter", "8.41", "773.30", "3,452.59", "42.18", "66.94"],
            ["All available reviews", "32", "2,349.74", "5,029.03", "42.90", "67.54"],
        ],
        emph=(4,),
        height=25,
    )
    y = b.note(
        y + 15,
        "All and share are percentages for complete recovery and fraction found, averaging 19 novels. Pairs are reviews per question. First includes 2,679.29 seconds of book preparation. Timings cover 1,953 requests.",
    )
    y = b.two(
        y + 17,
        (
            "Against all 32 reviews",
            "The quarter policy used 24.994% of the specialist's input tokens. It ran 3.04 times as fast warm, or 1.46 at first use. Completion fell 0.73 points [0.31, 1.18].",
        ),
        (
            "Against eight reviews",
            "Completion improved by 0.58 points [0.29, 0.90]. We used more tokens and 51.46 extra seconds. The improvement over the earlier allocator was uncertain.",
        ),
    )
    y = b.callout(
        y + 8,
        "An incomplete answer can look good",
        "The reader found about two thirds of the evidence overall. On questions needing four passages, it assembled the whole explanation just 3.40% of the time. This is the capability to improve before promising that a concise view is sufficient.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "evidence/BIDS.md   /   words_live_test.csv   /   words_live_test_diff.csv   /   WORDS-SERVICE.md"
    )


def admissions(b):
    y = b.section(
        "admissions",
        "J   /   From attention to an explanation      07",
        "What must we read to be sure?",
        "Suppose every unread passage could reach the top of its own score interval. A proof that the selected set cannot change imposes a minimum bill. Even perfect foresight fails the quarter-budget test here.",
        2,
    )
    y = b.heading(y, "The first outsider would have to fit")
    y = b.par(
        y,
        "Take a passage outside the proposed display. At its best possible priority, count how many words of the chosen display are guaranteed to enter earlier. If that leaves too little room for the outsider, it can never be the first outsider admitted. Check this for each excluded passage and each locked level.",
    )
    y = b.table(
        y + 3,
        [U - 260, 91, 78, 91],
        [
            ["View required", "Minimum", "One by one", "In waves"],
            ["Single 1,024-word page", "42.85%", "45.96%", "52.67%"],
            ["Four nested views", "65.15%", "68.47%", "73.25%"],
            ["Four independent views", "68.02%", "70.93%", "75.81%"],
        ],
        emph=(2,),
        height=25,
    )
    y = b.note(
        y + 14,
        "Shares of the 11,372,671 review tokens for 1,953 requests. The minimum uses hindsight. Each real decision must pay to reveal a score before using it. Replay charges model inputs, without real-time inference.",
    )
    y = b.two(
        y + 17,
        (
            "The price of waiting",
            "Buying one score at a time took 24.14 rounds for four nested views. Asking for an estimated proof in waves took 1.74 on average but needed 4.78 percentage points more of the tokens.",
        ),
        (
            "How we checked it",
            "Every tested policy reproduced the fully paid set. An independent integer solver matched the minimum fee in 480 checks. Five purchase lists differed while achieving the same cost.",
        ),
    )
    y = b.callout(
        y + 10,
        "The proof applies to a particular reader",
        "We needed independent uncertainty intervals and a fixed priority rule that skips oversized passages. Constraining the model in this way lost 1.70 completion points [1.09, 2.33] versus the unrestricted blend on one display. A different reader, a probabilistic promise or a new signal can change the bound.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "ADMISSIONS.md   /   admission_test_proofs.csv   /   admission_test_independent.csv   /   Theory 124 to 126"
    )


def race(b):
    y = b.section(
        "race",
        "J   /   From attention to an explanation      08",
        "Waiting for the last passage",
        "Think of a clock for each paragraph. A high score gives it a faster rate. We trained a reader to bring in the last required paragraph while there is still room to read it. Extra attention to a single obvious clue earns little.",
        1,
    )
    y = b.heading(y, "A smaller model can inspect more rivals")
    y = b.table(
        y + 2,
        [U - 311, 54, 69, 71, 60, 57],
        [
            ["Reader", "Pairs", "Warm s", "First s", "All", "Share"],
            ["Original, 400M parameters", "32", "2,526.52", "5,216.73", "42.83", "67.66"],
            ["Selected prior", "0", "163.51", "2,842.80", "41.55", "66.35"],
            ["Adapted 32M, fixed", "8", "201.58", "2,891.80", "42.18", "67.02"],
            ["Adapted 32M, fixed", "24", "269.08", "2,959.29", "42.57", "67.47"],
            ["Adapted 32M, fixed", "48", "367.15", "3,057.37", "42.69", "67.54"],
            ["Adapted 32M, fixed", "96", "554.40", "3,244.61", "43.17", "67.96"],
            ["Adaptive quarter", "23.52", "265.61", "2,955.82", "42.36", "67.32"],
            ["Adaptive half", "47.32", "363.00", "3,053.21", "43.01", "67.68"],
        ],
        emph=(6, 8),
        height=22.5,
    )
    y = b.note(
        y + 15,
        "Staged CPU shortlist plus measured reviews and text recovery on 1,953 requests. All and share are percentages for complete recovery and fraction found on 1,861 aligned cases. Both views are built. These scores are for one 1,024-word display.",
    )
    y = b.two(
        y + 14,
        (
            "The 96-check model",
            "It ran 4.56 times as fast as the large reader with the book ready, or 1.61 including preparation. Completion differed by +0.34 points [-0.62, +1.33].",
        ),
        (
            "The adaptive contribution",
            "At half cost the model gained 0.25 points [-0.31, +0.61] against the best mix of fixed readers at the same warm seconds. At quarter cost it lost 0.19.",
        ),
    )
    y = b.callout(
        y + 6,
        "Why the adaptive part still has to earn its place",
        "Replacing the large model did most of the work. Fixed eight already finished in 201.58 seconds on a ready collection. Accuracy losses were below one point on average, though the uncertainty intervals allow larger losses.",
    )
    b.stop(y)
    b.foot("evidence/RACE.md   /   RACE-PURCHASE.md   /   Theory 127 to 131")


def race_field(b):
    y = b.section(
        "race_field",
        "J   /   From attention to an explanation      09",
        "How large was the field?",
        "For the last-passage model we solved a synthetic million-position example. Each position had a rate. We computed a normalized probability of finishing, plus the sensitivity of its logarithm to every score.",
        2,
    )
    y = b.heading(y, "1,048,576 positions, one training objective")
    y = b.par(
        y,
        "With a constant rate r, the chance of still waiting follows H' = -rH from H = 1. Independent arrival times give an order. We assume exponentially distributed patience in words, and condition the score on having room for the required words alone.",
    )
    y = b.table(
        y + 2,
        [U - 190, 55, 61, 74],
        [
            ["Computation", "Nodes", "ms", "Passed"],
            ["Full integration", "76", "534.1", "Yes"],
            ["Stop when the tail is small enough", "33", "231.6", "Yes"],
            ["Share coefficients across the grid", "33", "34.0", "Yes"],
            ["Use the mean only", "0", "32.2", "No"],
            ["Shared coefficients, fixed spacing", "43", "33.0", "Yes"],
        ],
        emph=(3,),
        height=24,
    )
    y = b.note(
        y + 14,
        "The large gain came from sharing work across times. A well-chosen fixed spacing used ten more samples and was slightly faster here. These are model calculations on rates and word counts.",
    )
    y = b.heading(y + 16, "What about ordinary books?")
    y = b.par(
        y,
        "We tested 1,379 questions from 16 training novels with all required evidence in the proposals. At a tolerance of one millionth, the full grid took 228 milliseconds. Sharing took 119. A fixed grid took 106 but missed a tighter target of one billionth on 946 questions.",
    )
    y = b.callout(
        y + 9,
        "A numerical failure we could repair",
        "The first version failed six of 1,032 precision checks. We changed how small terms are added and how long products are formed. All 1,032 checks passed on rerun. These tests use known targets for training. A reader still needs to predict which passages matter.",
    )
    b.stop(y)
    b.foot(
        "evidence/RACE-FIELD.md   /   race_clock_summary.csv   /   race_precision_summary.csv   /   Theory 127 to 131"
    )


def allotment(b):
    y = b.section(
        "allotment",
        "J   /   From attention to an explanation      10",
        "Let a hard question borrow words",
        "A reading list can share a page allowance across questions. At the 1,024-word setting a queue of 32 can spend 32,768 words. One answer may grow to 4,096 words while an easier one uses less.",
        0,
    )
    y = b.heading(y, "Complete answers at four levels")
    y = b.par(
        y,
        "Keep both reviewers available. Give each question a first excerpt, then assign room according to the estimated value of the next passage. Keep the earlier addresses visible at 256, 512, 1,024 and 1,536 words on average.",
    )
    y = b.table(
        y + 2,
        [U - 179, 89, 90],
        [
            ["Reading schedule", "Complete", "Share"],
            ["Fixed individual limit, keep earlier choices", "37.82%", "61.03%"],
            ["Open first, divide the rest evenly", "38.41%", "62.59%"],
            ["Best fixed mixture for each stage", "40.02%", "64.61%"],
            ["Direct scheduling by predicted density", "41.03%", "65.08%"],
            ["Shared words with a first excerpt", "41.01%", "65.46%"],
        ],
        emph=(4, 5),
        height=25,
    )
    y = b.note(
        y + 14,
        "Each of the four levels has equal weight. Two separate fixed mixtures maximize the two scores at the observed mean budget of each stage. The mixture may change across levels and can be selected in hindsight.",
    )
    y = b.two(
        y + 16,
        (
            "What the extra freedom bought",
            "Completion improved 0.99 points [0.45, 1.12] against the fixed mixtures. If a reader can spend the pooled average on one view, the fixed method instead leads by 0.62.",
        ),
        (
            "A simpler rival",
            "Compared with direct scheduling the new plan lost 0.02 completion points [-0.37, +0.31]. It found a larger share of the evidence by 0.38 points [0.20, 0.55].",
        ),
    )
    y = b.callout(
        y + 8,
        "The number of necessary passages matters",
        "Complete answers rose from 88.58% to 93.25% for one required paragraph, from 47.31% to 51.93% for two, from 11.38% to 13.32% for three and from 2.58% to 4.04% for four, relative to the locked individual limits. More room helps only if the clues reach the reader.",
        warm=True,
    )
    b.stop(y)
    b.foot("evidence/ALLOTMENT.md   /   allot_both_test_diff.csv   /   Theory 132 to 134")


def alignment(b):
    y = b.section(
        "alignment",
        "J   /   From attention to an explanation      11",
        "Does resolution improve meaning?",
        "A controlled test on 124 additional papers from 2025 kept the model, text and word limits fixed. We changed only where successive sentences could divide their predicted matches with a human summary.",
        0,
    )
    y = b.heading(y, "More slots for aligning sentences")
    y = b.table(
        y + 1,
        [U - 300, 58, 98, 75, 69],
        [
            ["Alignment slots", "Short", "Contributions", "Abstract", "Mean"],
            ["1", "29.69", "33.30", "23.79", "28.92"],
            ["2", "29.30", "35.10", "23.91", "29.43"],
            ["4", "29.25", "35.61", "24.21", "29.69"],
            ["8", "29.13", "35.80", "24.31", "29.75"],
            ["16", "29.13", "35.88", "24.46", "29.82"],
            ["32", "29.13", "35.87", "24.44", "29.81"],
        ],
        emph=(1, 6),
        height=23,
    )
    y = b.note(
        y + 14,
        "ROUGE-L points. At test time the model estimates likely overlaps with a reference it cannot see. A common split prevents two sentences from both claiming the same part of that anticipated target.",
    )
    y = b.two(
        y + 16,
        (
            "The gain is real on this sample",
            "32 slots gained 0.89 points [0.22, 1.55] over one. A separate embedding score rose by 0.00887. Most of the gain went to contributions. The shortest view got worse.",
        ),
        (
            "The gain runs out",
            "32 slots beat eight by 0.068 points but lost 0.011 to 16. In a separate comparison the best combined reader scored 31.15 and a matched direct reader scored 31.17.",
        ),
    )
    y = b.heading(y + 14, "The next source of error")
    y = b.par(
        y,
        "At 32 slots, imposing the grid on the true word overlaps lost only 0.06 points in path selection. The learned estimate of overlap was still wrong by 8.34 points on average across 27,820 proposed views. These measurements describe different stages.",
    )
    y = b.callout(
        y + 6,
        "Spend the next unit of effort on estimating the relationship",
        "We could skip most fine evaluations and match every chosen address. The selector fell from 4.145 to 2.562 seconds. Constructing the graph in a separate run had already taken 146.14 seconds. A faster solver cannot repair a missing candidate.",
        warm=True,
    )
    b.stop(y)
    b.foot("evidence/ALIGNMENT.md   /   alignment_defer_test_summary.csv   /   Theory 135 to 141")
