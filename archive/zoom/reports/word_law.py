"""What queries an equation can preserve about a distribution on words."""

from .layout import BOLD, INK, RUST, TEAL, L, U

TOPIC = "BJ   /   What the equation can remember     "


def apple(b):
    y = b.section(
        "joint_apple",
        TOPIC + "01",
        "Which apple was red?",
        "Two possible records give exactly the same probability to every word. One says the apple is red. The other says it is green. This distinction tells us which questions the field can answer.",
    )
    y = b.heading(y, "In each record, either phrase is equally likely")
    x = L + 14
    for i, swapped in enumerate((False, True)):
        a = x + 261 * i
        b.label(a, y + 17, "Record " + ("B" if i else "A"), 10, BOLD, INK)
        for j, word in enumerate(("red", "green")):
            b.label(a, y + 57 + 48 * j, word, 13, BOLD, RUST if j == 0 else TEAL)
        for j, item in enumerate(("apple", "pear")):
            b.label(a + 153, y + 57 + 48 * j, item, 13, BOLD, INK)
            b.line(
                a + 51,
                y + 52 + 48 * (1 - j if swapped else j),
                a + 143,
                y + 52 + 48 * j,
                TEAL if j != swapped else RUST,
                1.65,
            )
    data = [
        ["Question", "Record A", "Record B"],
        ["Does the phrase include red?", "1/2", "1/2"],
        ["Does it include apple?", "1/2", "1/2"],
        ["Mean word F1 against red apple", "1/2", "1/2"],
        ["Mean intersection over union", "1/2", "1/3"],
        ["If there is an apple, is it red?", "Always", "Never"],
    ]
    y = b.table(y + 132, [U - 170, 85, 85], data, height=25, emph=(5,))
    y = b.par(
        y + 22,
        "In record B, red apple shares one word with either possible phrase. That gives half of the words by F1, but only one of the three different words in the union. Record A gives a perfect match or no match. Both records have the same mean F1.",
    )
    y = b.callout(
        y + 12,
        "What would a finer field add?",
        "If the writer kept only each word's probability and the length, the two records are indistinguishable forever. A single additional measurement about whether red and apple occur together resolves this example.",
    )
    b.stop(y)
    b.foot(
        "WALNUT.md   /   The records are illustrative probability distributions over two-word answers"
    )


def equation(b):
    y = b.section(
        "joint_law",
        TOPIC + "02",
        "A field that answers every F1 query",
        "Suppose a reader gives a probability to each possible answer. We can replace the full list by a smaller set of starting conditions and still score every proposed combination of words.",
    )
    y = b.heading(y, "1    Give each occurrence its own coordinate")
    y = b.par(
        y,
        "Choose a length b, a word and an occurrence number. Record the probability that the answer has that length and contains at least that many copies of the word. For two copies of red we count separate coordinates for the first and second red.",
    )
    y = b.heading(y + 10, "2    Let the stored and proposed words decay")
    y = b.par(
        y,
        "Start a stored coordinate at that probability. Multiply its current value by minus b to get its velocity. A query of length a starts each of its own occurrences at one and decays at rate a. The field is the negative gradient of a quadratic energy.",
    )
    b.label(L + 8, y + 18, "Stored     H(t) = H(0) exp(-bt)", 11.15, BOLD, TEAL)
    b.label(L + 8, y + 42, "Query      Q(t) = Q(0) exp(-at)", 11.15, BOLD, INK)
    y = b.heading(y + 70, "3    Read the shared occurrences")
    y = b.par(
        y,
        "Integrate twice the product of matching coordinates over positive time. This gives 2 H(0) Q(0) / (a + b). Summing those terms over every length and requested occurrence gives the exact expected word F1, with repetitions included.",
    )
    y = b.par(
        y + 5,
        "The same score can be computed immediately from the fraction. A neural model may predict the initial probabilities. The identity still holds when those probabilities describe a poor predictor of the human answer.",
    )
    y = b.callout(
        y + 11,
        "What this represents",
        "It is an equation for a distribution over possible answers to one question. It deliberately omits word order. It cannot recover arbitrary text or turn a wrong initial prediction into evidence from the source.",
        warm=True,
    )
    b.stop(y)
    b.foot("THEORY §§885 to 887   /   4,611 exact expectations in 33 small complete vocabularies")


def precision(b):
    y = b.section(
        "joint_pairs",
        TOPIC + "03",
        "What is a finer relation worth?",
        "Expected word F1 needs only single-word occurrences grouped by length. To score intersection over union exactly on arbitrary distributions, even a small weight on that score can require the full distribution.",
    )
    y = b.heading(y, "Maximum error in expected intersection over union")
    data = [
        ["Relations stored", "Error", "If weighted 1%", "Dense entries"],
        ["Answer length", "50.00000", "n/a", "30"],
        ["Single words", "8.57864", "0.08579", "46,530"],
        ["Pairs", "1.47183", "0.01472", "22,296,780"],
        ["Triples", "0.25253", "0.00253", "5,110,187,280"],
        ["Groups of four", "0.04315", "0.00043", "671,369,448,255"],
        ["Groups of five", "0.00739", "0.000074", "56,104,139,961,375"],
    ]
    y = b.table(y, [U - 337, 69, 105, 163], data, height=24, pt=9.35, emph=(2, 4))
    y = b.note(
        y + 13,
        "Scores use 100 points and a maximum length of 30 words. The lower bound needs a vocabulary of at least 60. The last column counts one dense scheme with 100 words. It includes redundant entries.",
    )
    y = b.heading(y + 13, "How do we know this is the best possible error?")
    y = b.two(
        y + 5,
        (
            "A decoder achieves it",
            "The number of common occurrences is an integer. A polynomial of degree three can be averaged from measurements of up to three words. Choose the best uniform fit on the possible integers.",
        ),
        (
            "Two records force it",
            "Construct two distributions agreeing on every stored measurement. Their scores differ by twice the listed error. Even a nonlinear reader sees the same input and must give up at least that much on one.",
        ),
    )
    y = b.callout(
        y + 14,
        "More data and more pixels are different operations",
        "Storing pairs and triples adds measurements of co-occurrence. Sampling the same single-word field more densely adds none. The extra measurements can be costly even when we tolerate a small error.",
    )
    b.stop(y)
    b.foot(
        "THEORY §§888 to 889   /   305 equal-length and 1,206 unequal-length cases   /   Exact arithmetic"
    )


def support(b):
    y = b.section(
        "joint_support",
        TOPIC + "04",
        "How much does a real passage save?",
        "Actual answers are usually confined to phrases present in a source. The set of possible combinations shrinks. That can remove much of the apparent storage advantage of the equation.",
    )
    y = b.heading(y, "Free coordinates across 2,020 passages")
    data = [
        ["Max pieces", "All phrases", "Word bags", "Word F1", "Bag / F1"],
        ["1", "237,130", "167,138", "167,138", "1.00"],
        ["4", "1,127,661", "699,568", "623,004", "1.12"],
        ["8", "2,298,121", "1,422,408", "1,191,545", "1.19"],
        ["16", "4,542,160", "2,807,048", "2,304,906", "1.22"],
        ["30", "8,158,156", "5,036,219", "4,212,074", "1.20"],
    ]
    y = b.table(y, [86, 105, 106, 108, U - 405], data, height=25, emph=(5,))
    y = b.note(
        y + 13,
        "Count one arbitrary distribution over normalized nonempty answers per passage. A bag ignores order and retains multiplicities. Each column removes one degree of freedom per probability sum.",
    )
    y = b.heading(y + 13, "Why the final factor is only 1.20")
    y = b.par(
        y,
        "Of the 8,233,356 intervals at the largest width, 73,180 had no normalized words. More than three million others repeated the same ordered words. Only 41,733 more differed in order alone. The field removed another 824,145 independent coordinates.",
    )
    y = b.par(
        y + 6,
        "The result uses exact rank for a memory that is affine in the distribution. In only one passage was the ratio of free bag probabilities to F1 coordinates at least two. Rank controls the number of independent scalars under these assumptions.",
    )
    y = b.callout(
        y + 11,
        "A smaller model already restricts the possibilities",
        "Two endpoint scores at each source position take 607,470 scalars. That model cannot represent every distribution. Its restrictions are precisely what makes the count so much smaller. Neither count measures total service storage.",
    )
    b.stop(y)
    b.foot("ACORN.md   /   THEORY §890   /   acorn_summary.csv   /   Independent modular checks")


def utility(b):
    y = b.section(
        "joint_decision",
        TOPIC + "05",
        "Does the better score help the answer?",
        "The model may attach probability to many answers. Choose the phrase with the highest expected word F1 and ask whether it also scores better against the actual human references.",
    )
    y = b.heading(y, "Human F1 on 2,048 questions, one fixed paragraph each")
    data = [
        ["Source of scores", "Peak", "Bag", "Position", "Word"],
        ["Small forecast", "69.62", "69.67", "69.79", "69.77"],
        ["Original reader", "85.50", "85.57", "85.48", "85.48"],
        ["Adapted reader", "85.22", "84.95", "85.22", "85.31"],
        ["Quarter, influence", "81.72", "81.93", "81.82", "81.94"],
        ["Quarter, attention", "79.51", "79.51", "79.44", "79.46"],
    ]
    y = b.table(y, [U - 304, 70, 69, 93, 72], data, height=25, emph=(4,))
    y = b.note(
        y + 13,
        "Peak maximizes endpoint sum. Bag pools identical normalized bags. Position and Word maximize expected overlap by position and word, respectively. All four use the same paragraph per question.",
    )
    y = b.heading(y + 14, "The uncertain part is the model's distribution")
    y = b.par(
        y,
        "For the quarter reader with influence, 40 addresses moved. The word rule improved 21 human scores and hurt twelve. Its mean gain before rounding was 0.21 points, with an interval of -0.05 to +0.45. Exact match fell from 70.36% to 70.17%.",
    )
    y = b.par(
        y + 6,
        "We selected a probability temperature for each scoring rule on an earlier group. The chosen paragraph was the annotated source for 91.75% of this second group. If the required evidence is elsewhere no amount of extra numerical precision can add it.",
    )
    y = b.callout(
        y + 10,
        "What happened at higher resolution?",
        "Changing from 64 to 33,554,432 units of probability changed eighteen quotations out of 10,240. Starting at 4,096 units every word-overlap choice was already the same as the finest one.",
    )
    b.stop(y)
    b.foot(
        "PLUM.md   /   plum_choice.csv   /   Fixed scores and legal quotations of at most 30 wordpieces"
    )
