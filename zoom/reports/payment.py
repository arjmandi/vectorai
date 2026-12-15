"""What one more read can change, and two different attainable lower bounds."""

from .layout import (
    BOLD,
    DARK,
    GRAY,
    INK,
    MID,
    MONO,
    RUST,
    SKY,
    TEAL,
    L,
    R,
    U,
    row,
)


def recovery(b):
    y = b.section(
        "recovery",
        "I   /   The cost of the next answer      01",
        "When to read a passage twice",
        "Start with a short quotation. Another read can check a rival passage or return to the same place with a wider view. We charged the full price of reading it again.",
        2,
    )
    y = b.heading(y, "Which exact answers survive?")
    y = b.par(
        y,
        "An ordinary question came from SQuAD. A harder transfer test used AdversarialQA. Both had eight proposed passages. For this diagnostic, success means choosing exactly what the eight reads returned, including the character boundaries.",
    )
    y = b.table(
        y + 3,
        [U - 185, 90, 95],
        [
            ["What the reader could see", "Ordinary", "Adversarial"],
            ["All requests", "10,570", "3,000"],
            ["Full answer present after the first read", "8,709", "1,520"],
            ["Acquired in the next wave", "1,009", "273"],
            ["Available for the final choice", "9,718", "1,793"],
            ["Actually delivered", "9,606", "1,760"],
            ["Missing from all paid replies", "852", "1,207"],
            ["Available but lost during ranking", "112", "33"],
        ],
        emph=(5, 6),
        height=23.5,
    )
    y = b.two(
        y + 23,
        (
            "What another look bought",
            "On ordinary questions we returned to the first passage 627 times. This supplied 184 missing replies. At the same total allowance, allowing a return lifted answer F1 by 0.34 points [0.17, 0.54].",
        ),
        (
            "A limit on better ranking",
            "Of 964 disagreements on ordinary questions, even a perfect final selector could fix only 112. On the other 852 the right reply never reached the selector. The transfer loss was more severe.",
        ),
    )
    y = b.callout(
        y + 7,
        "The human score tells a different story",
        "1.72 paid calls per ordinary request scored 83.39 F1 versus 83.44 for eight. Exactly 311 answers improved and 311 worsened. On hard adversarial requests, F1 fell from 16.12 to 12.18. We measured the actual time on new requests next.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "evidence/RECOVERY.md   /   recovery_test.csv   /   recovery_adv.csv   /   recovery_paired_test.csv"
    )


def new_requests(b):
    y = b.section(
        "new_requests",
        "I   /   The cost of the next answer      02",
        "30,000 fresh requests",
        "We ran 33 systems on three additional collections. Each received the same 10,000 distinct questions per collection. A cheap opening cut time, but the savings came with a loss on difficult requests.",
        1,
    )
    y = b.heading(y, "Total service time and the answers it bought")
    data = [["Policy", "Seconds", "Calls", "F1", "Source", "Late", "Hard"]]
    for k, n in [
        ("fixed8", "Eight complete reads"),
        ("fixed2", "First two only"),
        ("open_reference_entry", "Earlier adaptive two"),
        ("open_faithful_3", "Earlier adaptive three"),
        ("single_128", "128 tokens on average"),
        ("need_core_protected", "Selected, 256 tokens"),
        ("need_core_protected_use_once", "No return to the first"),
        ("need_core_protected_use_direct", "Greedy, 256 tokens"),
        ("need_direct_protected", "Greedy, 320 tokens"),
    ]:
        r = row("recovery_live_combined", method=k)
        data.append(
            [n, f"{float(r['seconds']):.2f}", f"{float(r['reads']):.2f}"]
            + [f"{float(r[v]) * 100:.2f}" for v in ("f1", "hit", "late", "hard")]
        )
    y = b.table(y + 2, [U - 337, 65, 49, 53, 60, 55, 55], data, emph=(6, 9), height=22.5)
    y = b.note(
        y + 14,
        "Late and hard show answer F1 when the correct passage ranks fourth to eighth in retrieval (1,244 cases) or in the locator (480). The groups overlap. Service includes building all three indexes.",
    )
    y = b.heading(y + 12, "Where 216.39 seconds went")
    costs = [(21.43, SKY), (20.87, DARK), (16.60, RUST), (155.90, TEAL), (1.59, GRAY)]
    x = L
    for v, color in costs:
        width = U * v / 216.39
        b.box(x, y - 5, width, 17, color)
        x += width
    b.label(
        L,
        y + 29,
        "Build 21.43     Search 20.87     Locate 16.60     Read 155.90     Other 1.59",
        8.7,
        MONO,
        MID,
        limit=U,
    )
    y = b.callout(
        y + 43,
        "3.80 times as fast as eight checks, with two missed targets",
        "The 256-token reader lost 1.12 F1 points overall and 2.00 on the hard group. Allowing a second look gained 0.41 versus forbidding it. The fastest rival meeting all four one-point limits on the observed means took 270.75 seconds.",
        warm=True,
    )
    y = b.note(
        y + 17,
        "The controller had never seen these 154 training articles. The published underlying reader may have. Shared Apple GPU, one method at a time. Training, grading and generic model startup are separate.",
    )
    b.stop(y)
    b.foot(
        "RECOVERY-LIVE.md   /   recovery_live_combined.csv   /   recovery_live_combined_diff.csv"
    )


def frontier(b):
    y = b.section(
        "frontier",
        "I   /   The cost of the next answer      03",
        "Could a perfect router do it?",
        "Give an imaginary router every answer, its grade and the recorded time in advance. It can pick any of the 33 readers for each group of 128 requests. Even with this advantage the target is out of reach.",
        2,
    )
    y = b.heading(y, "Lowest possible seconds on the recorded blocks")
    bars = [
        ("One mix for the workload", 233.07, SKY),
        ("One mix per collection", 222.36, SKY),
        ("Different mix per block", 151.96, TEAL),
        ("Remove all allocation time", 151.11, TEAL),
        ("Ignore difficult locator cases", 141.16, RUST),
        ("Halve the reading time", 103.60, RUST),
    ]
    x = L + 173
    w = U - 232
    goal = x + w * 147.91 / 240
    for i, (name, seconds, color) in enumerate(bars):
        line = y + 18 + 23.5 * i
        b.label(L, line, name, 9.4, color=INK, limit=165)
        b.box(x, line - 9, w, 10, GRAY)
        b.box(x, line - 9, w * seconds / 240, 10, color)
        b.label(R, line, f"{seconds:.2f}", 9.5, MONO, color, "right")
    b.line(goal, y + 2, goal, y + 143, DARK, 1.3, [2.8, 2.4])
    b.label(goal, y + 158, "147.91 second target", 9, BOLD, DARK, "center")
    y = b.note(
        y + 180,
        "The first three rows preserve four averages within one point. The last three change one assumption, using separate choices by block. The final row is a hypothetical improvement in the reader.",
    )
    y = b.two(
        y + 16,
        (
            "Why this is a lower bound",
            "Charge a price for losing quality. In each block take the smallest time plus the cost of those losses. Subtract the most we can be charged under the rules. Any feasible service has to cost at least this much.",
        ),
        (
            "Why the bound is sharp",
            "The archive includes a choice of probabilities achieving that price. An independent checker used exact fractions to confirm agreement between the lower and upper limits for all 433 problems.",
        ),
    )
    y = b.callout(
        y + 8,
        "What this rules out",
        "The 147.91 seconds are half the older two-read cost. Half of the fastest qualifying rival is only 135.38. The proof covers these measured batches and permits free switching and perfect timing foresight. A new reader or finer grouping changes the problem.",
    )
    b.stop(y)
    b.foot(
        "evidence/FRONTIER.md   /   menu_frontier.csv   /   output/reader-frontier.json.gz   /   Theory 359 to 361"
    )


def invoice(b):
    y = b.section(
        "invoice",
        "I   /   The cost of the next answer      04",
        "A choice for every question",
        "Keep all 33 recorded replies and their individual charges. Now let a chooser with the answer key pick one for every question. The information available before choosing has a startling effect on the bill.",
        2,
    )
    y = b.heading(y, "Minimum verifier tokens per request")
    data = [
        ["What can distinguish requests?", "Groups", "Within 1 point", "No loss"],
        ["One rule for the whole queue", "1", "273.95", "1,471.19"],
        ["Rank of the favorite passage", "8", "252.34", "324.78"],
        ["Ranks of the first two", "56", "213.82", "276.12"],
        ["Ranks of the first three", "289", "160.74", "200.47"],
        ["Random groups of matching size", "289", "199.39", "242.28"],
        ["Individual requests", "30,000", "30.09", "32.70"],
    ]
    y = b.table(y + 2, [U - 235, 65, 95, 75], data, emph=(4, 6), height=25)
    y = b.note(
        y + 15,
        "The three-rank partition records where the locator's first three choices stood in retrieval. For each group we pick a distribution after grading. Both columns constrain all four averages.",
    )
    y = b.heading(y + 16, "What an individual guarantee costs")
    y = b.table(
        y + 2,
        [U - 161, 80, 81],
        [
            ["Required result for every request", "Tokens", "Calls"],
            ["Return the same source as eight reads", "38.26", "0.251"],
            ["Preserve both human grades on each question", "51.41", "0.432"],
            ["Reproduce the exact source and boundaries", "82.74", "0.650"],
        ],
        emph=(2,),
        height=24,
    )
    y = b.callout(
        y + 18,
        "The final 1% required 299,855 additional tokens",
        "For each question, find the cheapest reply matching the full reader. Sort those prices and buy the cheapest first. Matching 99% cost 72.75 tokens per request. Reaching 100% took 82.74. Protecting a particular reader can cost more than preserving its quality.",
    )
    y = b.note(
        y + 16,
        "All 96 aggregate problems have verified certificates. These are lower bounds on recorded verifier work. Indexing and the cost of finding the right reply are extra. Regrouping can change the replies themselves.",
    )
    b.stop(y)
    b.foot(
        "evidence/INVOICE.md   /   output/individual-readers.json.gz   /   invoice_limits.csv   /   Theory 362 to 364"
    )


def radius(b):
    y = b.section(
        "radius",
        "I   /   The cost of the next answer      05",
        "Found, then lost",
        "A rival passage could receive 64, 96 or 128 tokens, or a full read. With a fixed total of 160 tokens per question on average, variable lengths brought more exact answers into view. Fewer reached the reader.",
        2,
    )
    y = b.heading(y, "Following 10,570 ordinary questions")
    y = b.table(
        y + 2,
        [U - 260, 68, 66, 61, 65],
        [
            ["Second observation", "Calls", "Found", "Sent", "Hard F1"],
            ["Fixed width, own opening", "1.22", "9,587", "9,403", "18.06"],
            ["Full, with the matched opening", "1.16", "9,682", "9,443", "19.46"],
            ["Variable, greedy price", "1.51", "9,642", "9,206", "22.80"],
            ["Variable, rounded", "1.42", "9,717", "9,350", "23.89"],
            ["Variable, integer optimum", "1.42", "9,714", "9,349", "23.89"],
            ["Eight full checks", "8.00", "10,570", "10,570", "42.26"],
        ],
        emph=(1, 5),
        height=24,
    )
    y = b.note(
        y + 14,
        "Found means the eight-read choice was available, including both passage and word boundaries. Sent means the same choice was delivered. Hard F1 compares actual words with the human answer on 153 cases.",
    )
    y = b.heading(y + 17, "Would a better final ranking help?")
    y = b.par(
        y,
        "We kept every observation unchanged and solved a model of how unread passages might compete. This recovered 161 exact matches on net. The simple rule that took the highest latest score recovered 160. Against human answers the model helped 140 questions and hurt 192.",
    )
    y = b.two(
        y + 10,
        (
            "The issue persisted in transfer",
            "On 3,000 adversarial questions, variable widths acquired 1,786 winners against 1,774 for fixed width. They delivered 1,642 against 1,706.",
        ),
        (
            "The arithmetic was close",
            "The integer optimum beat a rounded decision on a fitted objective. In delivered matches, rounding won by one. A perfect optimizer still needs the right value for a wider view.",
        ),
    )
    y = b.callout(
        y + 7,
        "The next question",
        "A passage can look good alone and yet push a stronger reply out of first place. What if we estimate the harm as well as the benefit of one more read?",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "evidence/RADIUS.md   /   evidence/RIVALS.md   /   radius_paired_test.csv   /   radius_paired_adv.csv"
    )


def displacement(b):
    y = b.section(
        "displacement",
        "I   /   The cost of the next answer      06",
        "When another read hurts",
        "Imagine buying each other passage independently with probability t. Measure how much one more purchase changes the final answer. Integrate the change as t rises from zero to one. The result can be negative.",
        2,
    )
    y = b.heading(y, "Four measurements are sufficient")
    y = b.par(
        y,
        "With eight candidates, changing one leaves seven independent switches. The expected change is a polynomial of degree at most seven. Four Gauss points integrate it exactly in real arithmetic. We used the result as a training target.",
    )
    y = b.table(
        y + 2,
        [U - 279, 135, 144],
        [
            ["Integration points", "Largest price error", "Largest error in sum"],
            ["1", "0.137500", "0.937500"],
            ["2", "0.030093", "0.240741"],
            ["3", "0.001250", "0.010000"],
            ["4", "Reference", "Below 0.000000000001"],
            ["8", "Below 0.000000000001", "Below 0.000000000001"],
        ],
        emph=(4,),
        height=23,
        pt=9.0,
    )
    y = b.heading(y + 23, "Before the result is known")
    y = b.par(
        y,
        "A model must forecast these effects before buying any extra replies. In replay on ordinary questions, an average allowance of 224 tokens paid for 1.55 checks. We measured the actual calls and the quality of the final answers.",
    )
    y = b.table(
        y + 2,
        [U - 196, 63, 66, 67],
        [
            ["Policy", "F1", "Late F1", "Hard F1"],
            ["Eight full checks", "83.44", "58.47", "42.26"],
            ["Predict beneficial and harmful changes", "83.53", "61.17", "41.11"],
            ["Ignore harmful changes", "83.33", "60.99", "43.47"],
            ["Use the change at zero only", "83.55", "61.26", "39.31"],
        ],
        emph=(2,),
        height=22,
    )
    y = b.callout(
        y + 14,
        "The obstacle moved to predicting the effect",
        "The signed rule gained 0.73 F1 points [0.17, 1.10] over the best fixed mixture at the same token bill. It lost 1.15 on difficult requests against eight checks. The mean error in predicting the total change was 0.1204 on a scale of zero to one.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "DISPLACEMENT.md   /   displacement_precision.csv   /   displacement_test_pairs.csv   /   Theory 365 to 367"
    )
