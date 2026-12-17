"""Reading with a purpose and preserving what an earlier view has shown."""

from .layout import BOLD, RUST, SLATE, TEAL, WHITE, L, U

TOPIC = "AM   /   Finding a chapter      "


def purpose(b):
    y = b.section(
        "chapter_purpose",
        TOPIC + "01",
        "Find the chapter or tell its story?",
        "A name can point to the chapter in which it first appears. A passage describing a decision can tell us more about what happened. Which do we want to see in the first 64 words?",
        0,
    )
    y = b.two(
        y,
        (
            "Recognize the event",
            "A reader has a human description. Compare its MiniLM vector with every chapter's displayed text from the same book. Credit the correct chapter, splitting ties.",
        ),
        (
            "Cover the account",
            "How many of the description's words occur in the same order in the display? ROUGE-L combines that count with the two lengths. Neither test measures how well a person understood the chapter.",
        ),
    )
    y = b.heading(y + 17, "How likely are two chapters to be confused?")
    y = b.par(
        y,
        "Predict which words a person might mention. For each rival chapter, let the remaining overlap shrink exponentially with each new clue. Favor a passage if it helps separate rivals whose descriptions are still similar.",
    )
    y = b.table(
        y + 6,
        [172, 65, 65, 65, 66, U - 433],
        [
            ["Identification, %", "64", "144", "256", "Mean", "ROUGE-L"],
            ["Earlier specialist", "37.57", "44.91", "57.29", "46.59", "14.03"],
            ["Freeze first scores", "34.39", "44.09", "51.26", "43.25", "11.83"],
            ["One use per clue", "43.78", "46.05", "52.03", "47.29", "11.90"],
            ["Keep 35% each time", "46.75", "52.71", "55.18", "51.55", "12.13"],
            ["Whole chapter", "63.49", "63.49", "63.49", "63.49", "9.81"],
        ],
        emph=(4,),
        height=22,
    )
    y = b.note(
        y + 16,
        "The three budgets count words. The uncapped chapter averaged 2,679 words. An independent process scored all 949 accounts after we recorded the displays for 467 chapters of 15 familiar test books. Each book carries equal weight.",
    )
    y = b.callout(
        y + 10,
        "An important secondary result",
        "Keeping some credit for repeated clues helped identification. It still lost on ordered overlap at every width. The primary one-use rule gained 0.70 identification points against the best earlier method with a wide interval of [-5.90, 7.43].",
    )
    b.stop(y)
    b.foot("PORTRAIT.md   /   BookSum chapter descriptions   /   THEORY section 711")


def retain(b):
    y = b.section(
        "chapter_retain",
        TOPIC + "02",
        "What survives when we zoom in?",
        "Start with an earlier specialist's selection. Preserve at least half of its lexical occurrences at each width. Spend the remaining space on useful clues. Make every selected passage stay visible at all larger widths.",
        0,
    )
    y = b.heading(y, "Two kinds of preservation")
    y = b.par(
        y,
        "Keeping half of another writer's choices is a promise about what a view contains. Keeping every word from one's own earlier view is a promise about how it changes. Both refer to original positions, so a repeated name elsewhere cannot replace a missing quotation.",
    )
    y = b.table(
        y + 6,
        [90, 90, 99, 101, U - 380],
        [
            ["Words", "Kept, %", "Specialist", "New reader", "Overlap change"],
            ["64", "82.36", "37.57", "42.44", "-0.18"],
            ["144", "87.15", "44.91", "47.23", "-0.04"],
            ["256", "91.83", "57.29", "57.57", "-0.04"],
        ],
        emph=(1,),
    )
    y = b.note(
        y + 15,
        "Kept is the aggregate share of the specialist's lexical occurrences on display. The central columns give the percentage of accounts assigned to the right chapter. The final column measures change in ordered overlap points.",
    )
    y = b.heading(y + 19, "Which chapters became easier to identify from 64 to 256 words?")
    x = L
    for name, n, color in [("Improved", 155, TEAL), ("Tied", 262, SLATE), ("Declined", 50, RUST)]:
        w = U * n / 467
        b.box(x, y, w, 26, color)
        b.label(x + w / 2, y + 17, f"{n}", 10.1, BOLD, WHITE, "center")
        b.label(x + w / 2, y + 43, name, 9.0, BOLD, color, "center")
        x += w
    y = b.par(
        y + 69,
        "Across books, identification rose 15.13 points [7.48, 22.50] with width. Despite preserving every earlier word, 50 chapters became harder to identify. Ordered overlap declined on 88. Adding text can distract a reader or help the wrong rival.",
    )
    y = b.callout(
        y + 10,
        "The joint goal still failed",
        "Against the specialist the mean change in identification was +2.49 points [-1.22, 7.32]. We asked for four. The mean change in ordered overlap was -0.09 points, within the permitted loss of half a point.",
        warm=True,
    )
    b.stop(y)
    b.foot("EMPHASIS.md   /   Paired resampling of 15 books   /   THEORY sections 714 and 715")


def context(b):
    y = b.section(
        "chapter_context",
        TOPIC + "03",
        "What does this passage add?",
        "A passage about a wedding could add little if an earlier excerpt already described it. During training we can ask what would happen if just this passage were inserted or removed, keeping all other words in order.",
        0,
    )
    y = b.heading(y, "A match can get longer and a score can still fall")
    y = b.par(
        y,
        "Imagine a ten-word account. A ten-word excerpt matches six words in order. Adding ten more words gives one new match. The score falls from 2 × 6 / 20 to 2 × 7 / 30. The new match did not pay for the added length.",
    )
    y = b.table(
        y + 7,
        [135, 117, 129, U - 381],
        [
            ["Training width", "Mean length", "New matches", "Negative effects"],
            ["64", "63.87", "58.67%", "10.47%"],
            ["144", "143.51", "41.44%", "22.26%"],
            ["256", "254.06", "30.81%", "39.63%"],
        ],
        emph=(3,),
        height=25,
    )
    y = b.note(
        y + 16,
        "New matches are relative to the units scored alone. The final column counts units whose mean effect on ordered F1 was negative. We compared 27,783,567 additions or removals across 3,177 fitting chapters in 128 books.",
    )
    y = b.heading(y + 16, "Reuse both halves of a match")
    y = b.par(
        y,
        "Keep a table of optimal matches to every prefix of the description. Build the analogous table in reverse for suffixes. At each change, combine them at the best split of the description. The unaffected suffix then needs no replay.",
    )
    y = b.table(
        y + 5,
        [227, 140, U - 367],
        [
            ["57,950 changes in 24 chapters", "Starting with words", "With codes"],
            ["Two integer tables", "421.79 ms", "413.29 ms"],
            ["Bits with replay", "33.25 ms", "26.59 ms"],
            ["Bits on both sides", "15.12 ms", "8.17 ms"],
        ],
        emph=(3,),
        height=21,
    )
    y = b.note(
        y + 14,
        "All answers agreed. Matched medians over five rounds. The 2.20× speed advantage covers one step in preparing training labels. On sparse examples replay could still win.",
    )
    b.stop(y)
    b.foot("DISTINCTION.md   /   SPLICE.md   /   THEORY sections 741 and 742")


def competition(b):
    y = b.section(
        "chapter_rivals",
        TOPIC + "04",
        "What if the wrong chapter wins?",
        "An excerpt about one wedding could attract a reader looking for another. We estimated how much each passage helps its own chapter and how much it interferes with every other one.",
        0,
    )
    y = b.heading(
        y,
        "A result that reversed on test books",
        "Using the exact change in competition gained 6.79 identification points over the specialist on 19 validation books. We kept that rule. Its average change on 15 test books was -0.43 points [-3.49, 3.17]. The automatic reader and the writer's predictions disagreed.",
    )
    y = b.table(
        y + 7,
        [92, 130, 130, U - 352],
        [
            ["Words", "Identification", "Ordered overlap", "BM25 identification"],
            ["64", "+4.85", "+0.30", "+3.35"],
            ["144", "-0.56", "+0.39", "+6.43"],
            ["256", "-5.58", "+0.27", "+6.76"],
            ["Mean", "-0.43", "+0.32", "+5.51"],
        ],
        emph=(3,),
        accent=RUST,
        height=22,
    )
    y = b.note(
        y + 15,
        "Changes from the earlier specialist, in points. MiniLM uses learned sentence vectors. BM25 uses word matches. The apparent benefit depends strongly on who is looking.",
    )
    y = b.heading(y + 17, "What happened with the same predicted account?")
    y = b.table(
        y - 5,
        [218, 136, U - 354],
        [
            ["How to value a passage", "Identification", "Ordered overlap"],
            ["Match its own chapter only", "49.28", "14.49"],
            ["First derivative of competition", "48.75", "14.35"],
            ["Exact change in competition", "46.16", "14.35"],
            ["Restart at each width", "48.06", "14.38"],
        ],
        emph=(1,),
        height=22,
    )
    y = b.callout(
        y + 13,
        "What the restart cost",
        "Starting again gained 1.90 points of identification [0.29, 3.73]. It dropped 2,290 previously visible words at the middle level and 2,081 more at the last. Can we plan the longer account first and keep all those promises?",
    )
    b.stop(y)
    b.foot("DISTINCTION.md   /   THEORY section 743   /   Secondary comparisons are exploratory")


def own(b):
    y = b.section(
        "chapter_voice",
        TOPIC + "05",
        "The shortest view gained the most",
        "What if the writer predicts what readers will remember about each chapter, then picks the passages that best express that account? We tried this on 15 books, keeping every earlier passage as the view grew.",
        0,
    )
    y = b.heading(
        y,
        "Can a separate reader recognize the chapter?",
        "A model learned from 7,623 descriptions in 128 training books. It chose up to 256 original words per chapter, then made shorter views from that selection. Another model saw each test description and the excerpts. It had to identify the matching chapter within the book.",
    )
    y = b.table(
        y + 6,
        [72, 94, 83, 75, U - 324],
        [
            ["Words", "Specialist", "Balanced", "Direct", "Direct gain, 95% interval"],
            ["64", "37.57", "42.01", "48.08", "+10.51   [5.69, 15.28]"],
            ["144", "44.91", "46.23", "54.78", "+9.87   [1.08, 20.11]"],
            ["256", "57.29", "48.07", "58.29", "+1.00   [-6.41, 7.03]"],
            ["Mean", "46.59", "45.44", "53.71", "+7.13   [4.11, 9.39]"],
        ],
        height=23,
        emph=(4,),
    )
    y = b.note(
        y + 14,
        "Identification points on 949 descriptions of 467 chapters. Chapters weighted equally within a book, then books equally. The final column compares the direct writer with the earlier specialist.",
    )
    y = b.two(
        y + 17,
        (
            "The primary comparison",
            "The balanced writer also tried to avoid attracting readers of a rival chapter. Its selected version started with the smallest view. It missed both targets.",
        ),
        (
            "The stronger alternative",
            "The direct writer considered only the intended chapter. It gained in 14 of 15 books. Ordered word overlap changed by -0.16 points [-0.39, 0.09].",
        ),
    )
    y = b.callout(
        y + 9,
        "A useful result with one qualification",
        "The lower limits needed to reach +4 for identification and -0.5 for overlap. Both cleared those marks. We chose the direct writer on validation and compared it with the specialist after seeing the primary outcome. The intervals do not account for trying several methods.",
        warm=True,
    )
    y = b.par(
        y + 26,
        "Increasing the allowance from 64 to 256 improved identification in 148 chapters, left 257 unchanged and hurt 62. One display had 41 separate excerpts. Recognizing the chapter leaves open whether the display makes a coherent account.",
    )
    b.stop(y)
    b.foot(
        "VOICE.md   /   voice_secondary.csv   /   voice_test_changes.csv   /   10,000 paired book resamples"
    )


def curve(b):
    y = b.section(
        "chapter_curve",
        TOPIC + "06",
        "What does the equation remember?",
        "A writer reads the book once. It uses a small neural network to assign an importance score to each passage. Afterward, the reader can adjust how strongly the scores affect the answer.",
        0,
    )
    y = b.heading(y, "One adjustable quantity per request")
    b.box(L, y, U, 70, "#E4F0EC")
    b.label(
        L + 15,
        y + 25,
        "f(t)  =  sum of   word count  ×  exp(t × score)  ×  passage vector",
        11.15,
        BOLD,
        TEAL,
        limit=U - 30,
    )
    b.label(
        L + 15,
        y + 47,
        "Compare the direction of f(t) with the direction of a new description.",
        9.7,
        BOLD,
        SLATE,
        limit=U - 30,
    )
    y = b.par(
        y + 93,
        "Each passage has a 384-component vector. At zero its weight depends only on length. At one the model's fitted weights apply. Raising the setting concentrates attention on passages the model already considers important.",
    )
    y = b.heading(
        y + 12,
        "How to keep the curve after discarding the vectors",
        "Rescale the log weights to [-1, 1] and move the origin to the middle of the range. Vector moments then obey V'0 = V1 and V'k = (V(k-1) + V(k+1)) / 2 for k above zero. The initial values describe this chapter. The writer projects 24 moments onto six directions. A bound on the omitted part lets us rule out a chapter whose best score falls below a rival's worst.",
    )
    y = b.table(
        y + 5,
        [96, 76, 76, 76, 76, U - 400],
        [
            ["Attention", "0", "0.25", "1", "2", "4"],
            ["Identified", "50.87%", "52.10%", "54.04%", "40.87%", "29.55%"],
            ["Changed", "0", "186", "444", "582", "698"],
        ],
        height=22,
    )
    y = b.note(
        y + 13,
        "At five fixed settings. The last row counts changes from the zero setting among 949 requests. The best setting shown here cannot be assumed optimal on a new book.",
    )
    y = b.callout(
        y + 15,
        "Two different ways to be correct",
        "With six stored directions per chapter, all 949 answers at individually assigned settings matched the full equation. Bounds proved 937 winners. The full equation itself identified the intended chapter on only 45.18% under this test's weighting.",
        warm=True,
    )
    y = b.par(
        y + 24,
        "The record reproduces a particular response to attention. It does not reconstruct the individual passage vectors, and it needs the original edition to show a quotation.",
    )
    b.stop(y)
    b.foot("ORIENT.md   /   orient_test_records.csv   /   THEORY sections 749 to 752")


def switches(b):
    y = b.section(
        "chapter_switches",
        TOPIC + "07",
        "Where did the winner change?",
        "In 75 of 949 requests, one chapter won at both ends of the attention range, while another chapter won inside it. Consider an account of chapter 5. A reader checking only the endpoints would choose chapter 9 twice.",
        0,
    )
    y = b.heading(y, "Which chapter matches the same account?")
    z = y + 4
    for a, c, name, col in [
        (0, 9183, "Chapter 9", SLATE),
        (9186, 21932, "Chapter 5", TEAL),
        (21957, 32768, "Chapter 9", SLATE),
    ]:
        left = L + U * a / 32768
        span = U * (c - a) / 32768
        b.box(left, z, span, 31, col)
        b.label(left + span / 2, z + 20, name, 10.05, BOLD, WHITE, "center", limit=span - 6)
    for k in range(5):
        x = L + U * k / 4
        b.line(x, z + 34, x, z + 39, SLATE)
        b.label(x, z + 52, str(k), 9.2, BOLD, SLATE, "center")
    y = b.note(
        z + 72,
        "Attention setting, from zero to four. The two unresolved bands near 1.12 and 2.68 are narrower than one printed point. Book 23042, chapter 5, description 1. The other parts of this path certify a unique winner.",
    )
    y = b.heading(
        y + 17,
        "Refine only the settings still in doubt",
        "For each interval, compare the best and worst scores each chapter can reach. If one must win, store the result. Otherwise keep the possible winners and divide the interval. After twelve divisions leave any unresolved portion visible.",
    )
    y = b.table(
        y + 5,
        [116, 117, 131, U - 364],
        [
            ["Divisions", "Intervals tried", "Bounds checked", "Range settled"],
            ["0", "7,592", "404,640", "58.944%"],
            ["4, uniform", "121,472", "6,474,240", "96.840%"],
            ["4, adaptive", "35,214", "471,528", "96.840%"],
            ["8, adaptive", "67,620", "537,076", "99.742%"],
            ["12, adaptive", "137,562", "677,002", "99.918%"],
        ],
        height=21,
        emph=(3, 5),
    )
    y = b.note(
        y + 14,
        "Totals across 949 descriptions. At four divisions the adaptive computation took 0.105 seconds versus 1.359 seconds for uniform subdivision. All 47,211 checks at midpoints of accepted intervals agreed with the original equation.",
    )
    y = b.callout(
        y + 12,
        "What else might lie between the points?",
        "The proof establishes at least 1,819 changes of winner across 773 requests. It permits more inside the narrow regions still unresolved. Even 65 exact samples missed some proved changes for 21 descriptions.",
    )
    b.stop(y)
    b.foot(
        "BEND.md   /   bend_test_leaves.csv.gz   /   bend_test_uniform_summary.csv   /   THEORY section 755"
    )


def costs(b):
    y = b.section(
        "chapter_cost",
        TOPIC + "08",
        "Which part of a request took the time?",
        "We kept eight directions and local polynomials for each chapter. The reader can open one direction first, discard chapters that cannot win, then ask for another direction only where necessary.",
        0,
    )
    y = b.table(
        y,
        [163, 86, 84, 86, U - 419],
        [
            ["Chapter record", "Bytes", "Matched", "Proved", "Time, ms"],
            ["Six directions, earlier", "21,992", "949", "937", "22.32"],
            ["Eight, always read all", "16,896", "949", "949", "55.25"],
            ["Eight, read as needed", "16,896", "949", "949", "19.65"],
            ["Eleven, matrix product", "16,896", "947", "None", "1.75"],
        ],
        height=23,
        emph=(3,),
    )
    y = b.note(
        y + 15,
        "Bytes per chapter. Agreement and proof counts across 949 requests at their assigned settings. Five-round CPU medians with requests grouped by book. Proved refers to the bounds with a numerical allowance.",
    )
    y = b.heading(y + 16, "What was already paid for?")
    y += 13
    b.stat(L, y, "31.07%", "Of available projections used", 150)
    b.stat(L + 173, y, "0.718 s", "To build the compact record", 150)
    b.stat(L + 347, y, "49.79 s", "To encode 949 requests", 155, RUST)
    y = b.par(
        y + 59,
        "The matrix product was 11.22 times faster than the adaptive calculation and missed two winners. Most of the time on a new question went into encoding it. The comparison changes when someone keeps the question and adjusts the setting repeatedly.",
    )
    y = b.heading(y + 13, "What if the reader wants a whole curve?")
    y = b.table(
        y - 1,
        [116, 92, 98, 96, U - 402],
        [
            ["Points each", "Direct grid", "Build once", "Look up", "Wrong, min."],
            ["65", "79.84 ms", "131.51 ms", "0.63 ms", "0.809%"],
            ["257", "105.37 ms", "131.51 ms", "1.62 ms", "0.336%"],
            ["1,025", "207.81 ms", "131.51 ms", "5.39 ms", "0.250%"],
        ],
        height=21,
        emph=(3,),
    )
    y = b.note(
        y + 13,
        "Measured for all descriptions. The last column gives the minimum fraction of the attention range where the nearest stored grid point returned a different winner from the proved answer.",
    )
    y = b.par(
        y + 22,
        "At 65 points the grid won on time. At 1,025 points building and using the interval path was 1.52 times faster. Reopening either saved record is cheap. A new description needs its own path.",
    )
    b.stop(y)
    b.foot(
        "BEND.md   /   bend_test_clock.csv   /   bend_test_raster_summary.csv   /   bend_test_repeat.csv"
    )


def verify_point(b):
    y = b.section(
        "chapter_certify",
        TOPIC + "09",
        "An exact choice in two passes",
        "Start by ruling out as many chapters as a single matrix product can safely dismiss. For each of the survivors, pay for a more accurate calculation only when more than one can still win.",
        0,
    )
    y = b.heading(
        y,
        "Why the first pass works",
        "The writer fits a polynomial to each chapter's direction and bounds its error. If a chapter's best possible score falls below a rival's lowest possible score, the chapter cannot win.",
    )
    y = b.table(
        y + 7,
        [171, 90, 80, 81, U - 422],
        [
            ["Reader", "Projections", "Matches", "Proofs", "Time, ms"],
            ["Eleven, matrix", "556,380", "947", "0", "1.413"],
            ["Eleven, compiled finish", "556,380", "947", "0", "0.913"],
            ["Earlier adaptive", "125,729", "949", "949", "18.946"],
            ["First four, then eight", "223,080", "949", "949", "3.577"],
            ["First six, then eight", "304,488", "949", "949", "1.140"],
        ],
        emph=(5,),
        height=21,
    )
    y = b.note(
        y + 14,
        "Projections include repeats. We timed all 949 requests with vectors ready, 11 shuffled rounds and one CPU thread. Each new record costs 15,392 bytes per chapter.",
    )
    y = b.heading(
        y + 17,
        "The least arithmetic took the most time",
        "Opening six directions at once made the second pass necessary just 62 times. The reader used 2.42 times as many projections as the older method but ran 16.61 times faster. The fastest unchecked method still won every round and disagreed twice.",
    )
    y = b.heading(y + 14, "Deliberately near the boundary")
    y = b.table(
        y - 1,
        [211, 92, 96, U - 399],
        [
            ["New settings", "Proved", "Unresolved", "Wrong proofs"],
            ["Two random per request", "1,898", "0", "0"],
            ["Earlier unresolved midpoints", "1,458", "23,908", "0"],
        ],
        height=22,
        emph=(2,),
    )
    y = b.par(
        y + 20,
        "At those difficult midpoints, the unchecked matrix agreed only 61.50% of the time. The verified model was usually unable to choose. It returned that uncertainty explicitly.",
    )
    y = b.callout(
        y + 8,
        "What the guarantee covers",
        "The verified reader reproduced a numerical decision. The intended chapter won on 379 requests. A plain word index located it on 822 of the same long descriptions.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "CONE.md   /   cone_test_summary.csv   /   cone_test_checks.csv   /   portable_test_score.csv"
    )
