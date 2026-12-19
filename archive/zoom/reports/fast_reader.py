"""What reaches the reader when fewer words, positions or proposals are paid."""

from .layout import BOLD, MID, MIST, MONO, RUST, TEAL, L, R, U, row

TOPIC = "AQ   /   Time and accuracy together      "


def first_pass(b):
    y = b.section(
        "provisional",
        TOPIC + "01",
        "Which words can wait?",
        "A short description names a garden, a letter and a train. The reader knows the book. Its only job is to find the chapter. Which clues deserve attention first?",
        0,
    )
    y = b.heading(
        y,
        "Measure the cost of a new string",
        "First we compiled the entire reader. The full method took 60.15 ms for 949 requests. Stopping early cut this to 33.55 ms. In a separate detailed measurement, processing matches with the book alone took 22.04 ms of the adaptive time. That is where we looked for a saving.",
    )
    y = b.heading(
        y + 15,
        "Read with a smaller vocabulary",
        "Keep a term for the first pass only if it occurs in at most three quarters of this book’s chapters and has a use outside a list of common words. Follow the equation that records where words tend to occur and in what order they arrive.",
    )
    y += 14
    steps = (
        ("48", "3", "Return the chapter if it leads by 3."),
        ("96", "2", "Take a smaller lead after 96 words."),
        ("192", "1", "Make one last check before reading to the end."),
    )
    y = b.table(
        y,
        [92, 83, U - 175],
        [["Words read", "Min. lead", "Rule when more of the description remains"], *steps],
        height=26,
        left=(0, 2),
        pt=9.6,
    )
    y = b.par(
        y + 24,
        "When we reach the end, we restore every eligible word in its original place and recompute the full score. The earlier words have already been turned into identifiers. We pay again for matches with the chapters. Moving the skipped clues to the end would change their order and the signed area of the path.",
    )
    y = b.two(
        y + 16,
        (
            "How we chose the rule",
            "On 1,312 descriptions from 19 books, compare five predictors, six vocabulary choices and 20,736 settings for each combination. Use the same fitted scores throughout.",
        ),
        (
            "What could go wrong",
            "A common word can still matter. A late detail may point to a different chapter. A score lead is a reason to stop, with a measured error rate. It gives no guarantee for that request.",
        ),
    )
    y = b.note(
        y + 10,
        "The title is supplied. Thresholds measure differences in fitted scores. We already knew earlier results on these test titles. The first attempt exposed mixed spellings for a stem. We fixed the vocabulary rule before selection.",
    )
    b.stop(y)
    b.foot("GLIDE-FAST.md   /   GLINT.md   /   GLINT-STEMS.md   /   THEORY.md sections 782 to 784")


def faster_open(b):
    y = b.section(
        "faster_open",
        TOPIC + "02",
        "Twofold with the book open",
        "Six early stops lost the right chapter. Three gained it. One switched between wrong answers. The reader used 41.12% of the words, saving more than half the time of the full order model.",
        0,
    )
    y = b.heading(y, "Locating chapters across 15 books")
    rows = [["Reader", "Words", "Correct", "By book", "Time, ms"]]
    for method, name in (
        ("prior", "Previous index"),
        ("full", "Full order model"),
        ("adaptive", "Stop on all terms"),
        ("order_p95", "Omit very frequent terms"),
        ("order_both", "Smaller vocabulary first"),
    ):
        r = row("glint_live_clock", method=method)
        rows.append(
            [
                name,
                f"{int(r['words']):,}",
                r["correct"],
                f"{float(r['top']):.2%}",
                f"{float(r['seconds']) * 1000:.2f}",
            ]
        )
    y = b.table(y, [166, 83, 70, 80, U - 399], rows, height=24, emph=(5,))
    y = b.note(
        y + 17,
        "949 requests. Count each answer once, then separately weight books equally, chapters equally inside books and descriptions equally inside chapters. Medians of seven shuffled rounds, one CPU thread. Only individual spellings could be cached.",
    )
    y = b.heading(y + 10, "The comparison makes a difference")
    y += 5
    for i, (name, speed) in enumerate(
        (
            ("vs. full, book open", 2.16),
            ("vs. full, include setup", 1.69),
            ("vs. fastest eligible", 1.15),
        )
    ):
        x = L + 153
        x1 = x + (U - 205) * speed / 2.5
        b.label(L, y + 13 + i * 24, name, 9.3, BOLD, MID)
        b.box(x, y + 3 + i * 24, U - 205, 12, MIST)
        b.box(x, y + 3 + i * 24, x1 - x, 12, TEAL if i == 0 else RUST)
        b.label(R, y + 13 + i * 24, f"{speed:.2f}×", 9.7, MONO, MID, "right")
    y = b.par(
        y + 94,
        "The accuracy difference against the full reader was -0.06 points [-0.59, +0.46]. It passed both tolerances. The old index was faster but failed the accuracy test. At equal input the best fixed mixture scored 90.08%. Choosing when to stop gained 4.05 points [+0.38, +7.82].",
    )
    y = b.par(
        y + 6,
        "The new method made 1,585 checks and visited 27.29% of the full reader’s matches. That explains why it beat the older adaptive reader despite reading more words. All 33,215 live choices matched the earlier calculations.",
    )
    y = b.callout(
        y + 7,
        "The limit of this result",
        "The 95% interval by book for the 2.16× ratio runs from 1.85 to 2.83. Setup here starts with prepared indexes. Even the slower full reader already answered all 949 requests in 61 ms. This test measures finding a chapter.",
    )
    b.stop(y)
    b.foot(
        "glint_live_clock.csv   /   glint_test_summary.csv   /   Warm service with a shared spelling dictionary"
    )


def short_tail(b):
    y = b.section(
        "short_tail",
        TOPIC + "03",
        "A different ending after reuse",
        "When several views share a long prefix, a model can continue from its saved state. Changing where the next batch begins can change a generated answer even when every input token stays the same.",
        1,
    )
    y = b.heading(y, "The last six tokens of a prompt")
    y = b.par(
        y,
        "Consider a prompt with 1,542 tokens. A fresh reader divides it into three groups of 512 and a last group of six. Reuse 1,292 saved positions and the remaining group has 250. On this model, groups below ten rows can use different arithmetic.",
    )
    y += 12
    x = L + 91
    unit = (U - 112) / 1542
    for i, (tag, parts) in enumerate(
        (
            ("Fresh", (512, 512, 512, 6)),
            ("Ordinary", (-1292, 250)),
            ("Protected", (-1292, 244, 6)),
        )
    ):
        b.label(L, y + 14 + i * 28, tag, 9.5, BOLD, MID)
        pos = x
        for n in parts:
            width = abs(n) * unit
            b.box(pos, y + i * 28, width - 0.8, 19, MIST if n < 0 else RUST if n == 6 else TEAL)
            if n == 6:
                b.label(R, y + i * 28 + 14, "6", 9.6, BOLD, RUST, "right")
            else:
                b.label(
                    pos + width / 2,
                    y + i * 28 + 13.5,
                    "1,292 reused" if n < 0 else str(n),
                    9.2,
                    MONO,
                    MID if n < 0 else "#FFFFFF",
                    "center",
                )
            pos += width
    y = b.note(
        y + 90,
        "A token can be a word or part of one. Preserving the short block costs one extra model call and no extra rows here. All three versions see the same allowed prefix at every position.",
    )
    y = b.heading(y + 10, "Find every case with this change in arithmetic")
    y = b.par(
        y,
        "From 684 four-view sessions we identified 39 at risk before running the model. Each had one affected prompt. We ran all four views in order, shuffling services within sessions. The earlier 72-request timing study contained no such prompts.",
    )
    y = b.table(
        y + 8,
        [148, 66, 79, 80, U - 373],
        [
            ["Reuse method", "Calls", "Positions", "Seconds", "Changed texts"],
            ["From scratch", "458", "194,246", "863.22", "0"],
            ["Whole blocks", "341", "134,342", "654.33", "0"],
            ["Ordinary", "234", "89,934", "494.09", "10"],
            ["Protect the short end", "273", "89,934", "491.40", "0"],
        ],
        height=23,
        emph=(4,),
    )
    y = b.par(
        y + 20,
        "Ordinary reuse changed the first scores on all 39 affected prompts. Ten changed the text, nine beyond the original example. The protection reproduced all 14.32 billion key and value entries across 156 requests. We found no clear timing difference from ordinary reuse.",
    )
    y = b.note(
        y + 6,
        "Selected cases with Qwen3 4B on an M1 Pro. Includes generation. Excludes model loading, tokenization and auditing. This cannot estimate error rates on typical traffic or tell us which text was better.",
    )
    b.stop(y)
    b.foot("stable_risk_summary.csv   /   stable_risk_counts.csv   /   STABLE-RISK.md")


def moving(b):
    y = b.section(
        "moving_statistics",
        TOPIC + "04",
        "A small model suggests the words",
        "Before a costly read, a small model proposes a quotation. A second calculation estimates how uncertain its boundaries are. Both have to be fast enough to justify the extra work.",
        2,
    )
    y = b.heading(y, "Which quotations compete?")
    y = b.par(
        y,
        "A phrase can start anywhere in the passage and end up to 29 tokens later. The model adds the two endpoint scores. Exponentiating converts the sum into a product. For any one start, multiply its weight by a moving sum of the next 30 possible endings. The same calculation in reverse gives the end weights.",
    )
    y = b.two(
        y + 15,
        (
            "What the sums give us",
            "We can compute the chance of starting at each word, the average length and the uncertainty of the entire distribution. There is no need to retain a table of all legal phrases.",
        ),
        (
            "Which pairs still matter",
            "We also want to know how much words overlap. A proposed phrase gets zero credit if it misses the winner altogether. Enumerate only those that can touch the winner.",
        ),
    )
    y = b.heading(y + 15, "Choosing the phrase and measuring uncertainty")
    y = b.table(
        y,
        [164, 100, 114, U - 378],
        [
            ["Readout", "Time, ms", "Changed values", "Changed prices"],
            ["Original arrays", "571.80", "0", "0"],
            ["Compiled pairs", "203.98", "0", "0"],
            ["Moving sums", "32.85", "7", "0"],
        ],
        height=25,
        emph=(3,),
    )
    y = b.note(
        y + 17,
        "3,072 design requests, using identical scores. Five shuffled trials after warmup. Each proposal has twelve measurements at each of two temperatures. The largest of seven differences in 73,728 numbers was below 0.00000048.",
    )
    y = b.heading(y + 12, "How much work disappeared?")
    y = b.par(
        y,
        "For L positions and maximum width W, the number of operations grows as L plus the square of W, compared with L times W. With W fixed, both scale linearly in L. The measured gain was 6.21× over compiled enumeration and 17.41× over the arrays.",
    )
    y = b.callout(
        y + 7,
        "The longer calculation",
        "The original neural reader took another 4.67 seconds just to score the tokens. Even a free readout would leave almost all that work. We next changed how the equation behind those scores is solved.",
        warm=True,
    )
    b.stop(y)
    b.foot("fast_quote_source.csv   /   fast_quote_statistics.csv   /   THEORY.md section 738")


def halve_path(b):
    y = b.section(
        "halve_path",
        TOPIC + "05",
        "Solve every other word together",
        "A model draws numerical links from a question to a passage and between adjacent passage words. Once the question has sent its signal, we can solve the passage equation in parallel.",
        2,
    )
    y = b.heading(y, "Keep the signal, shorten the path")
    y = b.par(
        y,
        "Each word’s equation combines its own input with the values of its two neighbors. Every second equation can be substituted into its neighbors at once. The result is a shorter path with positive masses and nonnegative links. Repeat to a single word, then recover the eliminated values in reverse.",
    )
    y += 13
    for i in range(4):
        b.label(L, y + i * 22 + 9, ("Original", "Half", "Quarter", "Last")[i], 9.5, BOLD, MID)
        step = 2**i
        x0 = L + 90
        gap = (U - 106) / 7
        b.line(x0, y + 6 + i * 22, x0 + (8 - step) * gap, y + 6 + i * 22, MID, 1.1)
        for j in range(0, 8, step):
            b.dot(x0 + gap * j, y + 6 + i * 22, 4.6, RUST if j % (step * 2) else TEAL)
    y = b.note(
        y + 92,
        "An eight-word illustration. Orange positions can be eliminated together. Each stage halves the remaining path. Work grows linearly with its length and dependency depth grows logarithmically. The device still pays for synchronization.",
    )
    y = b.heading(y + 10, "The full proposal on 3,072 requests")
    y = b.table(
        y,
        [166, 69, 99, 77, U - 411],
        [
            ["Implementation", "Time, s", "Score changes", "Spans", "Purchases"],
            ["PyTorch, CPU", "4.250", "0", "0", "0"],
            ["MLX, host solve", "0.651", "585", "0", "0"],
            ["MLX, GPU solve", "0.492", "591", "0", "0"],
            ["Half, host solve", "0.549", "465,706", "4", "4"],
            ["Half, GPU solve", "0.382", "465,735", "4", "4"],
        ],
        height=23,
        pt=9.35,
        emph=(3,),
    )
    y = b.note(
        y + 16,
        "Three shuffles of the 193,134-parameter model and readout. Count changed token scores among 1,429,596. MLX runs on the GPU with the path solved as indicated. The path always uses 32-bit arithmetic. The CPU reference uses one thread.",
    )
    y = b.par(
        y + 9,
        "Solving on the GPU improved full-precision MLX by 1.32×. The 8.64× ratio against the earlier CPU program includes both hardware and implementation. One price changed. Every purchase and chosen source stayed the same. Half precision changed three final choices.",
    )
    y = b.note(
        y + 7,
        "On 20 lengths from one to 512 the maximum state error was below 0.000001 against a double-precision solve. The timing excludes preparation, retrieval, full reading and formatting. No service speed follows from these ratios.",
    )
    b.stop(y)
    b.foot("fast_quote_gpu_impact.csv   /   fast_quote_gpu_solves.csv   /   THEORY.md section 739")


def new_collection(b):
    y = b.section(
        "foreign_articles",
        TOPIC + "06",
        "The one-read test travels",
        "Give the same reader four new collections of paragraphs and 36,419 new questions. On Wikipedia and news it kept the required quality. On Reddit and product reviews it lost important answers.",
        3,
    )
    y = b.heading(y, "Find the paragraph, then give a quotation")
    y = b.par(
        y,
        "In the published SQuADShifts task the reader already has the paragraph. Here it has to search the entire collection without a title or a source hint. We kept each question once and ran a separate queue for each domain. No ranking or price model was fitted to these new questions.",
    )
    y = b.table(
        y + 7,
        [131, 74, 72, 76, 71, U - 424],
        [
            ["Source", "Requests", "In eight", "Eight F1", "Fixed F1", "Queue F1"],
            ["Wikipedia", "7,730", "96.92%", "82.62", "83.19", "83.62"],
            ["New York Times", "9,777", "92.66%", "78.83", "79.08", "79.34"],
            ["Reddit", "9,574", "69.16%", "49.68", "50.06", "49.31"],
            ["Amazon reviews", "9,338", "56.30%", "39.72", "39.14", "38.31"],
            ["All four", "36,419", "78.06%", "61.94", "62.06", "61.83"],
        ],
        height=23,
        emph=(5,),
    )
    y = b.note(
        y + 15,
        "In eight measures whether the annotated paragraph made the candidate list. Eight F1 uses every paid response. The fixed competitor chooses its strongest mixture at an average of one full read. The queue also buys a small proposal for every request.",
    )
    y = b.heading(y + 10, "What we learned about transferring the advantage")
    y = b.par(
        y,
        "On the earlier 30,000 questions the queue beat the best fixed choice by 0.84 F1 points. On the new questions it lost 0.23. The 95% interval was -0.46 to -0.008. The 99% interval includes zero. The losses on Reddit and reviews were individually clearer.",
    )
    y = b.two(
        y + 15,
        (
            "How the test worked",
            "Reallocate each queue and reselect the best fixed competitor within the new allowance on every resample. Use 10,000 paired draws. The same 6,346 fixed choices were available throughout.",
        ),
        (
            "One important limitation",
            "Resample by article inside each collection. Reddit places every paragraph in one article, so we used 2,033 paragraphs. Dependence between them could make the uncertainty look smaller.",
        ),
    )
    y = b.note(
        y + 12,
        "Miller, Krauth, Recht and Schmidt, ICML 2020. SQuADShifts v1.0, CC BY 4.0, with our retrieval and deduplication changes. Model exposure during pretraining is unknown.",
    )
    b.stop(y)
    b.foot("SQUADSHIFTS.md   /   squadshifts_summary.csv   /   squadshifts_envelope.csv")


def new_failures(b):
    y = b.section(
        "foreign_fail",
        TOPIC + "07",
        "Why the average looked reassuring",
        "A loss of just 0.11 F1 points relative to reading every candidate hid a much larger problem with requests that were difficult to locate.",
        3,
    )
    y = b.heading(y, "Changes from exhaustive reading, percentage points")
    y = b.table(
        y,
        [124, 59, 76, 86, 80, U - 425],
        [
            ["Collection", "All F1", "Source", "Retrieval", "Locator", "Fixed cost"],
            ["Wikipedia", "+1.00", "+1.94", "+5.09", "+9.06", "0.981"],
            ["News", "+0.51", "+1.91", "+5.95", "+11.33", "0.971"],
            ["Reddit", "-0.37", "+1.56", "-4.37", "-6.97", "1.516"],
            ["Reviews", "-1.41", "+0.40", "-4.08", "-5.77", "1.464"],
            ["All four", "-0.11", "+1.44", "-1.36", "-1.71", "1.262"],
        ],
        height=22,
        pt=9.35,
        emph=(5,),
    )
    y = b.note(
        y + 15,
        "Source is the change in correct paragraph rate. The next columns measure F1 on requests with the correct source ranked fourth or worse by retrieval or the word locator, among the eight. Every change must be at least -1. Fixed cost is the fewest reads meeting all four observed limits within the menu.",
    )
    y = b.heading(y + 12, "Follow the missing paragraph")
    y = b.par(
        y,
        "In 7,990 requests the annotated paragraph was absent from the eight. In another 3,388 it was available but passed over. With it present, the queue averaged 78.04 against 78.02 for the exhaustive vote. Paying to consult the right source in the difficult cases proved much harder.",
    )
    y = b.table(
        y + 9,
        [151, 79, 77, 82, U - 389],
        [
            ["Low locator group", "Requests", "Bought", "Kept", "Right source"],
            ["Wikipedia and news", "325", "237", "168", "168"],
            ["Reddit and reviews", "865", "285", "212", "213"],
            ["All low locator", "1,190", "522", "380", "381"],
        ],
        height=23,
        emph=(3,),
    )
    y = b.par(
        y + 21,
        "One correct address came from the initial proposal alone. If a reader knew the true paragraph in this group before paying, it would score 72.59 F1. The actual score was 29.97. Even voting over all eight full replies gave just 31.68.",
    )
    y = b.callout(
        y + 5,
        "The next test",
        "Can the system tell in advance that a lower-ranked paragraph deserves a read? Buying more replies without changing how it chooses among them leaves much of the loss in place.",
        warm=True,
    )
    b.stop(y)
    b.foot("squadshifts_stages.csv   /   squadshifts_ceiling.csv   /   squadshifts_minimum.csv")


def serving(b):
    y = b.section(
        "service_queue",
        TOPIC + "08",
        "What does one read cost?",
        "Give the service three collections, each with 10,000 questions. It must build an index for each collection, find the relevant passages and deliver real quotations with source positions.",
        3,
    )
    y = b.heading(y, "One read on average")
    y = b.par(
        y,
        "An inexpensive proposal can settle an easy question. The reader can spend the unused full read on someone else. The whole queue is available at once. Each collection has exactly 10,000 full reads to spend. The neural proposals, ranking and group decisions also take time.",
    )
    y = b.heading(y + 12, "Three ways to spend the same budget")
    y = b.table(
        y,
        [119, U - 119],
        [
            ["Reader", "When it can release a request for a full read"],
            ["Cautious", "The remaining chain lengths rule out displacement."],
            ["Upper bound", "Even the highest possible future bid cannot displace it."],
            ["Queue", "Release a larger batch, then check and pay for repairs."],
        ],
        height=26,
        left=(0, 1),
        pt=9.6,
        emph=(3,),
    )
    y = b.par(
        y + 21,
        "A valid schedule for a fixed set of model replies can give different results on a device. Shorter batches may change padding and numerical rounding. We compared the actual choices, words and costs. We repeated the queue, the upper bound and two independent readers in reverse relative order.",
    )
    y = b.two(
        y + 16,
        (
            "Quality",
            "Compare with reading all eight candidate passages. Allow one point of loss on overall F1, on correct paragraph rate and on F1 in each of two difficult groups.",
        ),
        (
            "Cost",
            "Find the fastest different reader meeting all four observed limits. Count setup, model calls, verification and formatting. The goal is to take at most half its time.",
        ),
    )
    y = b.note(
        y + 12,
        "Both difficult groups require the correct paragraph among the eight. One uses retrieval rank four or worse. The other uses a low rank from the locator. We know earlier scores on these collections. The previous two pages use separate questions.",
    )
    y = b.callout(
        y + 9,
        "What the trial counts",
        "Ten readers and four repeat runs made 420,000 deliveries. There were 30,000 distinct requests. A repeat tests the implementation but does not add a question to the quality sample.",
    )
    b.stop(y)
    b.foot(
        "QUEUE-LIVE.md   /   queue_live_run.py   /   queue_live_grade.py   /   queue_receipts.py"
    )


def full_time(b):
    y = b.section(
        "service_clock",
        TOPIC + "09",
        "A tie against the fastest reader",
        "The queue needed 166.98 seconds to index the collections and answer 30,000 questions. It was 4.61 times as fast as checking all eight candidates. A selective reader finished in 166.80 seconds.",
        3,
    )
    y = b.heading(y, "Performance with every step included")
    y = b.table(
        y,
        [135, 51, 55, 61, 62, 54, U - 418],
        [
            ["Reader", "Reads", "F1", "Source", "Late", "Hard", "Time, s"],
            ["Fixed one", "1.000", "84.08", "89.71", "53.60", "23.23", "156.43"],
            ["Selective proposal", "1.042", "84.82", "91.36", "70.87", "58.87", "166.80"],
            ["Shared queue", "1.000", "84.90", "91.44", "69.22", "58.85", "166.98"],
            ["Independent", "1.076", "84.94", "91.36", "70.95", "59.08", "167.20"],
            ["Earlier vote", "1.089", "84.73", "91.57", "70.47", "56.79", "168.27"],
            ["Fixed mixture", "2.218", "84.37", "90.04", "64.03", "52.97", "262.50"],
            ["Earlier reader", "1.874", "85.24", "90.85", "67.01", "55.35", "264.91"],
            ["All passages", "8.000", "85.48", "91.17", "65.32", "55.45", "769.87"],
        ],
        height=22,
        pt=9.1,
        emph=(3,),
    )
    y = b.note(
        y + 14,
        "Reads count full calls per question. Time includes the smaller proposals. Late and Hard give F1 on the 1,244 low retrieval and 480 low locator cases. Both fixed controls missed at least one of the four observed floors. The earlier mixture had been chosen from expected scores.",
    )
    y = b.heading(y + 10, "Did the quality hold?")
    y = b.par(
        y,
        "Against all eight, the queue lost 0.57 F1 points and gained 0.27 on correct paragraph rate, 3.89 on late sources and 3.40 on difficult placements. All four passed the one-point limit. The pooled lower 95% endpoints passed too. Some individual collections had wider uncertainty.",
    )
    y = b.two(
        y + 15,
        (
            "Against fixed reading",
            "Changing who received a full read gained 0.83 F1 points over one fixed call. The 95% interval was +0.57 to +1.10. The price was 10.55 more seconds.",
        ),
        (
            "Against selective reading",
            "The gain was just 0.08 F1 points, with an interval of -0.05 to +0.21. Timing ratios from opposite repeat extremes ranged from 0.996 to 1.002.",
        ),
    )
    y = b.note(
        y + 10,
        "Quality intervals use paired article draws within collections and the actual answers. The earlier simulation changed the allocation with the sample. Here the deliveries are fixed.",
    )
    b.stop(y)
    b.foot("queue_timed_summary.csv   /   queue_timed_contrast.csv   /   queue_timed_choice.csv")


def new_limit(b):
    y = b.section(
        "service_limit",
        TOPIC + "10",
        "Which cost has to change?",
        "The goal was 83.40 seconds. Every part except full reading already takes 75.97. A faster way to draw the small field cannot close this gap by itself.",
        3,
    )
    y = b.heading(y, "Time spent on the shared queue")
    costs = [
        ("Full reads", 91.010),
        ("Index setup", 21.910),
        ("Retrieve candidates", 19.121),
        ("Locate words", 14.262),
        ("Neighborhood features", 13.663),
        ("Propose quotations", 4.749),
        ("All other work", 2.262),
    ]
    for i, (tag, value) in enumerate(costs):
        b.label(L, y + 10, tag, 9.7, BOLD, MID)
        b.box(L + 153, y + 1, U - 235, 10, MIST)
        b.box(L + 153, y + 1, (U - 235) * value / 91.01, 10, RUST if not i else TEAL)
        b.label(R, y + 10, f"{value:6.2f} s", 9.7, MONO, MID, "right")
        y += 22
    y = b.heading(y + 13, "Why fewer full calls tied on time")
    y = b.par(
        y,
        "The queue let 8,424 questions skip a full read and gave 3,930 more than one. It spent 30,000 full calls. The selective reader bought 1,256 more, but it needed 10,448 fewer small proposals. We saved 1.72 seconds on full reading and paid 1.95 extra on proposals.",
    )
    y = b.callout(
        y + 11,
        "If we changed just one stage",
        "Leaving all other costs unchanged would give the full reader only 7.43 seconds for 91.01 seconds of work. It would have to become 12.24 times as fast. Even eliminating every other expense would leave full reading over budget.",
        warm=True,
    )
    y = b.two(
        y + 16,
        (
            "What scheduling saved",
            "The faster schedule took 54 rounds with no repairs. The guaranteed rule took 112 rounds and 171.31 seconds. The older schedule took 154 rounds and 173.76 seconds.",
        ),
        (
            "Which words changed",
            "The repeats agreed on every answer. A change to the guaranteed schedule altered two final coordinates. The older schedule changed four. Different batches can change numerical scores.",
        ),
    )
    y = b.note(
        y + 10,
        "One service at a time ran on the device. Some separate, low-priority preparation ran on the host. A reader still needs to preserve quality after a joint change to retrieval and inference.",
    )
    b.stop(y)
    b.foot("queue_timed_limit.csv   /   queue_timed_paired.csv   /   THEORY.md section 740")
