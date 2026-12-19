"""Retrieval geometry, the marginal value of a display and measured evidence."""

from .layout import BOLD, LINE, MIST, RUST, SLATE, TEAL, L, U

TOPIC = "AO   /   Finding the evidence      "


def peak(b):
    y = b.section(
        "local_clues",
        TOPIC + "01",
        "What would the field actually draw?",
        "Take a question that mentions two people and a place. A single name occurs many times. We want an address where several different clues come together. Each matching word sends a signal in both directions.",
        0,
    )
    y = b.heading(
        y,
        "An equation for strength with distance",
        "Start at one. As distance d increases, the strength u changes at rate -2u / (t + d). The solution is the square of t / (t + d). Use 35% at 18 words and 65% at 72 words, keeping the strongest arrival of each clue.",
    )
    y = b.par(
        y + 5,
        "Add the three strengths and the three products of different strengths. A pair contributes most when both clues are nearby. The example uses equal weights.",
    )
    z = y + 24

    def score(i):
        d = (min(abs(i - 12), abs(i - 83)), abs(i - 38), abs(i - 48))
        a, c, e = [0.35 * (18 / (18 + r)) ** 2 + 0.65 * (72 / (72 + r)) ** 2 for r in d]
        return a + c + e + a * c + a * e + c * e

    def at(i):
        return L + 23 + (U - 34) * i / 95

    def value(s):
        return z + 128 - 36 * s

    assert max(range(96), key=score) == 38
    assert max(list(range(0, 96, 16)) + [95], key=score) == 48
    for level in range(4):
        b.line(at(0), value(level), at(95), value(level), LINE)
        b.label(L + 10, value(level) + 3, str(level), 8.6, BOLD, SLATE, "right")
    for addr, name in [(12, "A"), (38, "B"), (48, "C"), (83, "A")]:
        x = at(addr)
        b.line(x, z + 3, x, value(score(addr)), SLATE, 0.55, [2, 2])
        b.label(x, z - 3, name, 9.3, BOLD, TEAL, "center")
    pts = [(at(k / 4), value(score(k / 4))) for k in range(381)]
    b.polyline(pts, TEAL, 1.9)
    for addr in [0, 12, 38, 48, 83, 95]:
        b.dot(at(addr), value(score(addr)), 3.45, RUST if addr == 38 else TEAL)
        b.label(at(addr), value(0) + 15, str(addr), 8.7, BOLD, SLATE, "center")
    y = b.note(
        z + 164,
        "Horizontal axis gives word positions, starting at zero. Height is the score. A appears twice. A uniform grid every 16 words checks 48 and misses the peak at 38. The six marked positions suffice for the exact maximum.",
    )
    y = b.heading(y + 17, "Why six checks work")
    y = b.par(
        y,
        "Between consecutive hits, distance to a term is the smaller of two straight lines. On this interval each strength has a convex logarithm. Positive products and sums keep the score convex. An interior value therefore cannot beat both ends.",
    )
    y = b.callout(
        y + 9,
        "Where this reasoning stops",
        "An unrestricted neural correction can put a peak between the words. Here we can skip intermediate samples because we know the equation. It can still favor the wrong meeting.",
        warm=True,
    )
    b.stop(y)
    b.foot("GUTEN-FIELD.md   /   Constructed example   /   THEORY sections 760 to 762")


def count(b):
    y = b.section(
        "local_count",
        TOPIC + "02",
        "A field that skips 97% of the grid",
        "For each question, the reader gets one complete book. It looks for the strongest location in every part of up to 96 words. The numerical comparison asks whether it returned exactly the same score and position as a full scan.",
        2,
    )
    y += 18
    b.stat(L, y, "100", "Books with 30 questions each", 146)
    b.stat(L + 173, y, "12,083,122", "Words across all books", 159)
    b.stat(L + 349, y, "4,323,000", "Peak locations checked", 154)
    y = b.table(
        y + 57,
        [135, 102, 100, 86, U - 423],
        [
            ["Sampling", "Positions", "Moved peaks", "Top moves", "Seconds"],
            ["Both ends", "8,645,940", "1,314,382", "1,083", "0.215"],
            ["Every 16 words", "28,607,580", "1,242,187", "357", "0.526"],
            ["Every 4 words", "95,504,700", "993,476", "102", "1.495"],
            ["Ends and matches", "11,034,215", "0", "0", "0.255"],
            ["Every word", "362,493,660", "0", "0", "5.374"],
        ],
        height=23,
        emph=(4,),
    )
    y = b.note(
        y + 14,
        "All grids include both end words. Top moves count requests where a different original passage won. Search times are medians of the sums over 100 books in three rounds. Each method used one CPU thread.",
    )
    y = b.heading(y + 18, "How much of that gain reaches the reader?")
    y = b.table(
        y - 2,
        [225, 94, 93, U - 412],
        [
            ["What the clock covers", "Every word", "Sparse", "Ratio"],
            ["Find the peaks", "5.374 s", "0.255 s", "21.10×"],
            ["Include request preparation", "5.777 s", "0.657 s", "8.79×"],
            ["Include building the term lists", "22.228 s", "17.108 s", "1.30×"],
        ],
        height=22,
        emph=(3,),
    )
    y = b.par(
        y + 23,
        "It took 16.45 seconds to lay out the words and build the lists of their positions. The two BM25 rankings together took 1.85 seconds on the same index and answered a different scoring question. The sparse search and its grid control use identical scores.",
    )
    y = b.callout(
        y + 10,
        "The answer key stayed closed",
        "The comparison ends at the peak of the numerical score. It excludes sorting passages, running a language model and verifying that the reader could see a supporting phrase. Those costs and quality checks belong to separate comparisons.",
    )
    b.stop(y)
    b.foot(
        "GutenQA   /   guten_sampling.csv   /   guten_clock.csv   /   3,000 generated and curated questions"
    )


def windows(b):
    y = b.section(
        "local_windows",
        TOPIC + "03",
        "Choose three views together",
        "A model thinks a quotation lies in one of six places in a 480-word source. It assigns them probabilities. Each display earns credit only when the entire phrase is visible. Every wider display must retain the previous words.",
        0,
    )
    y = b.heading(y, "The best nested plan")
    marks = [
        (88, 120, 28),
        (160, 184, 24),
        (208, 232, 4),
        (272, 280, 4),
        (352, 384, 32),
        (440, 448, 8),
    ]

    def at(x):
        return L + 78 + x * (U - 136) / 480

    y += 17
    b.label(L, y + 9, "Possible", 8.6, BOLD, SLATE)
    b.label(L + U, y + 9, "Mass", 8.6, BOLD, SLATE, "right")
    for a, c, p in marks:
        b.box(at(a), y, at(c) - at(a), 11, RUST)
        b.label((at(a) + at(c)) / 2, y - 6, str(p) + "%", 8.9, BOLD, RUST, "center")
    for j, (start, w, gain) in enumerate([(72, 48, 28), (72, 112, 52), (56, 224, 60)]):
        assert sum(p for a, c, p in marks if a >= start and c <= start + w) == gain
        z = y + 24 + 24 * j
        b.box(at(0), z, at(480) - at(0), 14, MIST)
        b.box(at(start), z, at(start + w) - at(start), 14, TEAL)
        b.label(L, z + 10, f"{w} words", 8.9, BOLD, SLATE)
        b.label(L + U, z + 10, f"{gain}%", 9.1, BOLD, TEAL, "right")
    for x in range(0, 481, 80):
        b.label(at(x), y + 103, x, 8.5, BOLD, SLATE, "center")
    y = b.note(
        y + 124,
        "The three bars start at word positions 72, 72 and 56. The shortest view contains the first phrase. The wider ones also include the second phrase, and then the third and fourth. This example uses invented probabilities.",
    )
    y = b.table(
        y + 8,
        [215, 64, 69, 69, U - 417],
        [
            ["Choice", "48", "112", "224", "Mean"],
            ["Start with the shortest", "32%", "40%", "44%", "38.67%"],
            ["Start with the longest", "32%", "36%", "64%", "44.00%"],
            ["Plan all three", "28%", "52%", "60%", "46.67%"],
            ["Allow earlier words to vanish", "32%", "52%", "64%", "49.33%"],
        ],
        height=21,
        emph=(3,),
    )
    y = b.heading(
        y + 26,
        "Why we can solve it by checking boundaries",
        "Slide a view one word. Its score rises when a complete phrase comes in and falls when one starts to leave. Include the best smaller display inside it. That maximum can rise only at a new right edge and fall only at a departing left edge. The possible changes stay at phrase boundaries through all three levels.",
    )
    y = b.callout(
        y + 9,
        "A test of planning",
        "The calculation maximizes what the model expects a reader to see. Learning where the real quotation lies is a separate problem. A forecast can be wrong even if we plan perfectly.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "GUTEN-WINDOWS.md   /   Constructed example, earliest start breaks ties   /   THEORY sections 763 to 766"
    )


def promises(b):
    y = b.section(
        "story_promise",
        TOPIC + "04",
        "One passage may need another",
        "A character promises to help a friend. Many pages later, she walks away. A reader asks how she broke her word. The first passage can establish the promise and still leave the question unanswered.",
        0,
    )
    y = b.heading(
        y,
        "A small example of the information we want to store",
        "Imagine two different predictions of what evidence is necessary. A, B and C stand for sections in the story. In each model two possible paths have equal probability.",
    )
    y = b.table(
        y + 7,
        [180, 128, 92, U - 400],
        [
            ["Possible required sets", "Chance of A", "Of B", "Of C"],
            ["A with C, or B alone", "50%", "50%", "50%"],
            ["B with C, or A alone", "50%", "50%", "50%"],
        ],
        height=25,
        emph=(),
    )
    y = b.par(
        y + 22,
        "The three individual scores are identical. In the first model showing A alone never completes the evidence. In the second it does so half the time. Any reader that receives just the three scores must make the same choice for both.",
    )
    y = b.heading(
        y + 15,
        "From text to a differential equation",
        "Given a question, predict the first required section and the chance of needing each later one. These choices describe a path in source order. The mass still moving is p. The mass that has seen every required section is c. A closed section blocks its path.",
    )
    y = b.callout(
        y + 8,
        "One possible flow",
        "Let D select the displayed sections, B contain transition probabilities, and e be the chance of stopping at each section. Start with first-section probabilities times D. Then p changes at rate p(BD - I), and c grows at rate p e.",
    )
    y = b.heading(
        y + 23,
        "Where the gradient enters",
        "Every path moves forward. Two short passes through the sections give the change in predicted completion from showing each section. Integrating these changes as the sections become visible splits each path's credit equally among its members.",
    )
    y = b.par(
        y + 8,
        "Any group of displayed sections can claim at most the sum of its credits. The reader uses this bound to discard groups of displays. It never needs a picture or a grid of all possible visibility settings.",
    )
    b.stop(y)
    b.foot(
        "FABLE.md   /   THEORY sections 756 to 759   /   Constructed example with two equally likely paths"
    )


def marks(b):
    y = b.section(
        "story_marks",
        TOPIC + "05",
        "How much evidence fits?",
        "Education experts marked the sections needed for each question in FairytaleQA. We selected the reading method on 23 stories and fixed the locations before grading 1,007 questions from 23 other stories.",
        0,
    )
    y = b.heading(
        y,
        "Every earlier passage stays visible",
        "The reader can show at most one, two or four whole sections within the word cap. We count success only if every section marked by the editors appears.",
    )
    y = b.table(
        y + 8,
        [113, 95, 96, 98, U - 402],
        [
            ["Word cap", "Mean shown", "All found", "Could fit", "Missed but fit"],
            ["200", "123", "502", "662", "160"],
            ["400", "289", "798", "982", "184"],
            ["800", "581", "914", "1,006", "92"],
        ],
        height=23,
        emph=(3,),
    )
    y = b.note(
        y + 14,
        "Counts pool all questions. The ceiling uses the true locations and enforces both caps. When opening a wider view, the reader kept all earlier text in source order.",
    )
    y = b.heading(y + 13, "An important failure on the 87 questions with several marks")
    x = L + 123
    w = U - 163
    y += 2
    for j, (label, n, color) in enumerate(
        [("Could fit all", 86, SLATE), ("Found at least one", 81, TEAL), ("Found all", 48, RUST)]
    ):
        h = y + 27 * j
        b.label(L, h + 11, label, 9, BOLD, SLATE)
        b.box(x, h, w, 15, MIST)
        b.box(x, h, w * n / 87.0, 15, color)
        b.label(L + U, h + 11, n, 10, BOLD, color, "right")
    y = b.par(
        y + 96,
        "Even with 800 words, showing some of the evidence left out at least one other marked passage in 33 cases. Only one request was impossible at this limit. A better estimate of where to look could make a larger difference than a bigger screen.",
    )
    y = b.heading(
        y + 14,
        "Give every story equal weight",
        "With 200 words, complete recovery was 52.02%. With 400 it rose to 82.42%, then reached 92.20% at 800. Counting each story equally prevents the longest questionnaire from deciding the result.",
    )
    y = b.callout(
        y + 8,
        "What this score means",
        "A correct location can still require interpretation. We measured which sections appeared on screen. We did not grade the wording of a model's answer.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "FairytaleQA   /   fable_test_summary.csv   /   8,548 training questions, 1,025 validation, 1,007 test"
    )


def capped(b):
    y = b.section(
        "story_price",
        TOPIC + "06",
        "A faster plan and a close contest",
        "The flow model estimates which sections matter together. A simpler reader gives credit to each section on its own. Both can plan three views together. Which one helps a reader find every mark?",
        0,
    )
    y = b.table(
        y,
        [224, 69, 69, 69, U - 431],
        [
            ["Complete recovery", "200", "400", "800", "Mean"],
            ["Selected direct optimizer", "51.95%", "81.84%", "92.32%", "75.37%"],
            ["Flow and exact planning", "52.02%", "82.42%", "92.20%", "75.55%"],
        ],
        height=25,
        emph=(2,),
    )
    y = b.note(
        y + 15,
        "Each story and width has equal weight. The mean paired difference was +0.18 points with a 95% interval from -0.26 to +0.67. Both the positive lower limit and a gain at every width were required. Neither passed.",
    )
    y = b.heading(
        y + 17,
        "What explains the gain over ranked passages?",
        "Ordering sections by the raw joint model gave 69.60%. Learning where the first mark lies gave 73.24%. Using those same first-mark predictions to plan all three displays gave 75.37%. Optimizing what fits explained much of the advantage.",
    )
    y = b.heading(y + 14, "How the gradient saved work")
    y = b.table(
        y + 1,
        [212, 147, U - 359],
        [
            ["Compiled calculation", "Displays evaluated", "Time for 1,007"],
            ["Check every feasible set", "42,961,153", "429.11 ms"],
            ["Eliminate using the gradient", "311,711", "8.88 ms"],
        ],
        height=24,
        emph=(2,),
    )
    y = b.par(
        y + 21,
        "All scores and locations agreed. The planner made 15,169 bound checks and cut away 4,029 groups. It ran 48.34 times faster on the same input probabilities. Times are medians of seven shuffled rounds after warmup.",
    )
    y = b.heading(
        y + 14,
        "What the clock leaves out",
        "Producing the expensive joint scores took 316.80 seconds for 20,364 question and section pairs. Optimizing an additive score from separate encodings already gave 74.99%. Adding the joint model and flow gained 0.56 points, with an interval spanning zero.",
    )
    y = b.callout(
        y + 8,
        "Which work is reusable?",
        "Once we store a question's three sets of addresses, the reader can open them without running the neural model again. A new question needs its own predictions.",
    )
    b.stop(y)
    b.foot(
        "FABLE-TEST.md   /   fable_test_contrasts.csv   /   fable_test_work.csv   /   fable_test_clock.csv"
    )


def signed(b):
    y = b.section(
        "clue_order",
        TOPIC + "07",
        "Read the clues in order",
        "A reader describes a garden and then a letter. In two chapters the same words are equally frequent. One chapter puts the garden first. How could a short equation tell them apart?",
        0,
    )
    y = b.heading(
        y,
        "Turn location into a movement",
        "Move a point around the upper half of a circle as the story progresses. Give each word its average position on this arc. For this example the garden appears a quarter of the way through and the letter at three quarters. Both movements have unit length.",
    )
    y += 9
    for i, (name, side, c, first, second, sign) in enumerate(
        (
            ("Garden first", 1, TEAL, "Garden", "Letter", "+1"),
            ("Letter first", -1, RUST, "Letter", "Garden", "-1"),
        )
    ):
        x = L + U * 0.5 * i
        h = x + U * 0.25
        b.label(h, y + 10, name, 10.05, BOLD, SLATE, "center")
        a = (h, y + 134)
        p = (h + side * 47, y + 87)
        q = (h, y + 40)
        b.line(*a, *q, SLATE, 0.8, [3, 3])
        b.arrow(*a, *p, c, 2, 6)
        b.arrow(*p, *q, c, 2, 6)
        b.dot(*a, 2.4, SLATE)
        b.label(h + side * 64, y + 118, first, 8.9, BOLD, c, "center")
        b.label(h + side * 64, y + 61, second, 8.9, BOLD, c, "center")
        b.label(h - side * 32, y + 92, sign, 14.1, BOLD, c, "center")
        b.label(h, y + 151, "Start", 8.6, color=SLATE, align="center")
    b.line(L + U * 0.5, y + 5, L + U * 0.5, y + 149)
    y = b.note(
        y + 175,
        "The arrows are the same in both drawings. Their sum is the same. The signed area changes direction. The numbers are twice the area of each triangle, counting a counterclockwise turn as positive.",
    )
    y = b.heading(
        y + 18,
        "The quantity that remembers order",
        "Start at position X = (0, 0) with signed total A = 0. For a first mention, move for one time unit at velocity v. The change in A per unit time is the first coordinate of X times the second of v, minus the second of X times the first of v.",
    )
    y = b.par(
        y + 6,
        "During this movement the rate stays constant. A single update counts the new clue's interaction with every earlier clue. The model learns how much to trust four such measurements alongside word counts and position statistics.",
    )
    y = b.callout(
        y + 7,
        "What a finer drawing would change",
        "More points on the same straight movements give exactly the same total. Saving more word locations, changing the frequencies or reading a new clue can change what we know.",
    )
    b.stop(y)
    b.foot(
        "GLIMPSE.md   /   THEORY sections 770 to 773   /   Two constructed clues on a semicircle"
    )


def locate_early(b):
    y = b.section(
        "clue_position",
        TOPIC + "08",
        "Which clues tell us the chapter?",
        "Given a title and 24 words of a synopsis, locate one chapter. Knowing where the clues appeared helped more than knowing which clue came first.",
        0,
    )
    y = b.table(
        y,
        [114, 97, 96, 98, U - 405],
        [
            ["Words read", "Prior index", "Counts", "Positions", "Plus order"],
            ["24", "53.35%", "55.55%", "67.57%", "68.05%"],
            ["48", "65.56%", "69.76%", "77.87%", "77.41%"],
            ["96", "80.12%", "82.43%", "87.77%", "88.99%"],
            ["192", "91.46%", "90.74%", "91.03%", "92.56%"],
            ["All", "92.86%", "92.25%", "93.00%", "94.18%"],
        ],
        height=23,
        emph=(1, 5),
    )
    y = b.note(
        y + 15,
        "BookSum. Fit on 128 titles, choose on 19, test on 15 familiar books. Average descriptions per chapter, chapters per book, then titles equally. Earlier pages also report a simpler source index with 822 correct.",
    )
    y = b.heading(
        y + 18,
        "An important distinction",
        "Reversing the order of the first mentions, without touching any position or count statistic, lowered the full score from 94.18% to 59.98%. The model clearly relied on order. Could another model do almost as well without it?",
    )
    y = b.par(
        y + 5,
        "Yes. Averaging the shortest and full conditions, the order reader gained 0.83 points over positions alone. The 95% interval runs from -0.00041 to +1.74 points. The lower limit missed zero by very little. Our test required it to be strictly positive.",
    )
    y = b.heading(y + 12, "What the equation saved")
    y = b.table(
        y,
        [245, 146, U - 391],
        [
            ["Same model and matched inputs", "Interactions", "Time"],
            ["List every matching pair", "135,858,836", "354.29 ms"],
            ["Accumulate movements", "One pass", "44.89 ms"],
        ],
        height=22,
        emph=(2,),
    )
    y = b.par(
        y + 20,
        "All 949 chapter choices agreed between the two calculations. This 7.89x comparison starts after turning words into index entries. It excludes the cost of processing the text.",
    )
    y = b.callout(
        y + 6,
        "Keep the stronger comparison",
        "The order model recovered 861 addresses, the prior index 833 and the earlier attention equation 379. We had already certified every numerical choice of that equation.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "GLIMPSE-FIT.md   /   glimpse_test_fixed.csv   /   glimpse_test_contrasts.csv   /   glimpse_live_numeric.csv"
    )


def arrived(b):
    y = b.section(
        "clue_arrival",
        TOPIC + "09",
        "When the description has ended",
        "Suppose the reader asks for more after 48 words. Only five more words arrive. Should it apply a model trained on the first 96 words, or the one trained on complete descriptions?",
        2,
    )
    y = b.heading(
        y,
        "One observation the original design ignored",
        "The final signal tells the reader that it has all the words. It can use the full model immediately. This preserves every voluntary stop. Any remaining disagreement with full reading must come from a decision to stop early.",
    )
    y = b.table(
        y + 6,
        [179, 97, 76, 76, U - 428],
        [
            ["Decision rule", "Words", "Lost", "Gained", "Correct"],
            ["Read everything", "243,064", "0", "0", "861"],
            ["Original", "127,783", "25", "10", "846"],
            ["Use the end signal", "127,783", "4", "2", "859"],
            ["Also change thresholds", "86,899", "10", "5", "856"],
        ],
        height=24,
        emph=(3,),
    )
    y = b.note(
        y + 16,
        "Nine hundred and forty-nine descriptions. Lost and gained count changes relative to the complete model. Fixing the terminal rule alone removed 21 losses and eight gains.",
    )
    y = b.heading(y + 17, "How confident should the reader be?")
    y = b.table(
        y,
        [116, 117, 90, 85, U - 408],
        [
            ["Words so far", "Required gap", "Stops", "Lost", "Gained"],
            ["24", "4.0", "199", "2", "2"],
            ["48", "3.0", "216", "2", "2"],
            ["96", "2.5", "190", "5", "0"],
            ["192", "1.0", "98", "1", "1"],
        ],
        height=21,
        emph=(),
    )
    y = b.par(
        y + 22,
        "Stop when the leading chapter is ahead of the second by the required amount. Carry all earlier clues forward. The reader stopped early on 703 descriptions and used the full predictor for 246.",
    )
    y = b.heading(
        y + 14,
        "One request can test many schedules",
        "On validation, a stop at 48 means the required gap at 24 was too high and the one at 48 was low enough. Every schedule in that rectangle receives the same result. Adding entire rectangles let us compare 20,736 settings for each of eight readers.",
    )
    y = b.note(
        y + 7,
        "This follow-up changed the design after we had seen the earlier test results. Only the validation books were used to select the new thresholds. No model was refitted.",
    )
    b.stop(y)
    b.foot(
        "GLIDE.md   /   glide_test_stages.csv   /   glide_test_summary.csv   /   THEORY sections 774 to 776"
    )


def bill(b):
    y = b.section(
        "clue_bill",
        TOPIC + "10",
        "Do fewer words make it twice as fast?",
        "The reader used just over one third of the description. At that price it often identified the chapter more accurately than a rule that chose how much to read in advance.",
        1,
    )
    y += 8
    b.stat(L, y, "35.75%", "Of all words consumed", 150)
    b.stat(L + 173, y, "94.70%", "Book-weighted accuracy", 158)
    b.stat(L + 347, y, "1.69x", "Time ratio against full", 150, RUST)
    y = b.heading(y + 67, "Choose how much to read")
    y = b.table(
        y,
        [213, 92, 91, U - 396],
        [
            ["Service for 949 requests", "Words, %", "Accuracy", "Time, ms"],
            ["Earlier index, all words", "100.00", "92.86%", "84.54"],
            ["Order model, all words", "100.00", "94.18%", "126.23"],
            ["One gap threshold", "38.70", "93.82%", "76.12"],
            ["Threshold varies with length", "35.75", "94.70%", "74.60"],
        ],
        height=23,
        emph=(4,),
    )
    y = b.note(
        y + 15,
        "Median of seven shuffled rounds with the index and tokenizer ready. Time includes turning a new description into a choice on one CPU thread. Every tested answer and input charge matched the offline calculation.",
    )
    y = b.heading(
        y + 15,
        "Two different quality tests",
        "Against the full reader the book-weighted change was +0.52 points, with an interval of -0.53 to +2.08. This clears both quality tolerances. Full reading still identified five more individual requests because some books had many more descriptions.",
    )
    y = b.par(
        y + 5,
        "At equal word cost, the best fixed mixture in hindsight achieved 89.21%. Choosing when to stop gained 5.48 points, with a paired interval of +2.51 to +10.13. In each resample the fixed mixture could switch both model and length.",
    )
    y = b.heading(
        y + 13,
        "What the word count leaves out",
        "The new rule used 41% of the word-to-chapter matches but scored the set of chapters 2,499 times, compared with 949 times for full reading. Every such check involves normalization and a decision. Fixing the amount of input does not fix that cost.",
    )
    y = b.callout(
        y + 8,
        "What the clock settled",
        "The measured saving was 40.91%. The twofold requirement would need at least 50%. That last part needs an implementation or decision change.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "GLIDE.md   /   glide_live_clock.csv   /   glide_test_paired.csv   /   10,000 paired book resamples"
    )
