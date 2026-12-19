"""Test one of the hardest questions for a reusable field. Is the answer present?"""

from .layout import BOLD, DARK, LINE, MONO, RUST, SLATE, TEAL, L, R, U


def silence(b):
    y = b.section(
        "silence",
        "L   /   Reading unfamiliar questions      01",
        "The empty answer matters",
        "A model that always points at a word will supply a plausible answer even when a sentence never mentions the fact. Can an equation include the possibility of saying nothing?",
        0,
    )
    y = b.heading(y, "Two numbers track all possible sets of quotations")
    y = b.par(
        y,
        "Begin with one empty answer and no unfinished quotation. Each word has two positive rates, a for opening a quotation and b for closing one. A neural reader predicts these rates. Advance through the word in two steps, each lasting one time unit.",
    )
    y = b.table(
        y + 3,
        [165, 165, U - 330],
        [
            ["Step", "Field", "Exact update"],
            ["Open", "g' = a f,  f' = 0", "g becomes g + a f"],
            ["Close", "f' = b g,  g' = 0", "f becomes f + b g"],
        ],
        emph=(2,),
        height=25,
    )
    y = b.par(
        y + 19,
        "The first step adds every possible new opening to the unfinished mass g. The second uses this updated g, so a single word can be a whole quotation. It adds completed answers to f. A later word can open another quotation. At the end f is the sum of all allowed answer weights. The empty answer still has weight one. Its probability is 1/f.",
    )
    y = b.two(
        y + 12,
        (
            "A one-word check",
            "With a = 2 and b = 3, g becomes 2 and f becomes 7. The word gets probability 6/7. The empty answer gets 1/7. Splitting either calculation into more steps changes neither.",
        ),
        (
            "Recovering the words",
            "To identify the single most likely answer, keep the strongest path to each state and trace it back. The source supplies the letters. An empty path returns no words.",
        ),
    )
    y = b.heading(y + 16, "What happened on 25 familiar properties?")
    y = b.table(
        y,
        [U - 214, 64, 150],
        [
            ["Reader", "F1", "False returns out of 5,479"],
            ["Earlier writer", "51.93", "5,473"],
            ["Earlier writer, calibrated refusal", "64.53", "1,645"],
            ["Set training, local model", "79.39", "661"],
            ["Set training, recurrent model", "82.16", "507"],
            ["Independent endpoints, recurrent model", "82.56", "511"],
        ],
        emph=(4,),
        height=21.5,
    )
    y = b.note(
        y + 16,
        "11,390 requests. Learning from negative cases helps. Several designs worked. The new readers saw examples of the same properties with different subjects and sentences. The earlier writer had a different task.",
    )
    b.stop(y)
    b.foot(
        "evidence/ABSENCE.md   /   absence_closed_macro.csv   /   Theory 328 and 329   /   Levy et al. 2017"
    )


def unfamiliar(b):
    y = b.section(
        "unfamiliar",
        "L   /   Reading unfamiliar questions      02",
        "Can the question wait?",
        "We fit ten readers. In each trial all 24 test relationships were withheld during fitting and calibration. The input is a question, its subject and one sentence. Half of the requests have no listed answer.",
        0,
    )
    y = b.heading(y, "When does the model first see the question?")
    y = b.table(
        y + 2,
        [U - 186, 57, 64, 65],
        [
            ["Strategy", "F1", "Recall", "Refuse"],
            ["Reusable local article features", "36.92", "38.34", "62.96"],
            ["Reusable field through the article", "38.50", "37.91", "70.20"],
            ["Include question coefficients when writing", "40.31", "40.57", "68.60"],
            ["Read together, frozen MiniLM", "58.90", "63.84", "69.68"],
            ["Read together, frozen RoBERTa", "60.87", "62.68", "77.24"],
            ["Tuned MiniLM, independent endpoints", "66.05", "68.72", "80.69"],
            ["Tuned MiniLM, sets of answers", "66.06", "67.79", "80.65"],
            ["Same set reader, return a single phrase", "66.69", "68.44", "80.65"],
        ],
        emph=(2, 7),
        height=22,
    )
    y = b.note(
        y + 15,
        "Percentages averaged over ten folds. Refuse is the fraction of negative cases rejected. A correct positive requires the whole normalized word set. F1 equals twice the number of correct positives divided by the sum of nonempty predictions and positive cases.",
    )
    y = b.two(
        y + 17,
        (
            "A difficult minority",
            "The primary reader answered 40,673 positives correctly. Returning just one phrase found another 389 on net. On 1,434 cases listing several values, this change cut F1 from 17.64 to 3.64.",
        ),
        (
            "A fair comparison",
            "Independent endpoints tied the main reader. The gap was 0.013 points [-0.72, +0.73]. The large difference from reusable features also changes the model and training.",
        ),
    )
    y = b.callout(
        y + 8,
        "How close is the published task?",
        "Najafi and Fyshe report 58.9 with supplied questions. Our main reader scored higher in every fold. We verified their ten reported scores and our official scoring. We cannot confirm that their exact test files matched ours. The ordinary endpoint model also exceeded 58.9.",
    )
    y = b.note(
        y + 16,
        "120,000 occurrences correspond to 52,009 distinct request strings. Excluding matches of subjects or sentences in fitting and selection leaves 97,629 occurrences and 67.84 F1. Intervals use common property weights across appearances.",
    )
    b.stop(y)
    b.foot(
        "evidence/ABSENCE.md   /   absence_open_macro.csv   /   absence_landmark.csv   /   EACL 2023, Table 6"
    )


def exits(b):
    y = b.section(
        "exits",
        "L   /   Reading unfamiliar questions      03",
        "What is another layer worth?",
        "Everyone pays for four transformer layers. The first decision buys a new answer at layer eight and a chance to decide whether reaching layer twelve is worthwhile. Each batch has a hard limit.",
        2,
    )
    y = b.heading(y, "Price the option before seeing the later answer")
    y = b.par(
        y,
        "Learn the expected change in twice the number of correct positives, less the reference F1 times the change in answers returned. Reserve funds for the second choice. At layer eight, spend only the balance. Each upgrade costs four times the actual number of input tokens.",
    )
    y = b.table(
        y + 2,
        [U - 325, 81, 77, 89, 78],
        [
            ["Work limit", "Work used", "F1", "Best fixed", "Gain"],
            ["40%", "39.976%", "53.46", "48.59", "+4.87"],
            ["50%", "49.987%", "59.61", "53.36", "+6.25"],
            ["62.5%", "62.486%", "62.94", "59.29", "+3.65"],
            ["75%", "74.989%", "64.10", "62.56", "+1.54"],
            ["87.5%", "87.486%", "64.71", "64.45", "+0.26"],
            ["Always twelve", "100%", "66.06", "66.30", "-0.24"],
        ],
        emph=(2,),
        height=23,
    )
    y = b.note(
        y + 14,
        "The fixed alternative may choose a different mixture of six strategies with the test scores in each fold. It cannot change the mixture for individual questions. Work counts unpadded transformer token-layers.",
    )
    y = b.heading(y + 16, "Where 120,000 requests stopped at half work")
    stops = [("4 layers", 66778, TEAL), ("8 layers", 42242, DARK), ("12 layers", 10980, RUST)]
    x = L
    for _, count, color in stops:
        w = U * (count / 120000)
        b.box(x, y - 2, w - 1, 15, color)
        x += w
    for k, (name, count, color) in enumerate(stops):
        x = L + k * (U + 12) / 3
        b.label(x, y + 34, name, 10, BOLD, color)
        b.label(x + 78, y + 34, f"{count:,}", 10, MONO, SLATE)
    b.line(L, y + 48, R, y + 48, LINE)
    y = b.two(
        y + 70,
        (
            "The useful part",
            "The 6.25-point gain at half work had an adjusted range of 5.09 to 7.06. The same allocation beat confidence by 3.18 points. Reserving a constant share came within 0.04.",
        ),
        (
            "The limit",
            "The reader still lost 6.45 points against full depth. Even the 87.5% setting missed the one-point quality floor. The accounting so far excludes padding, readouts and scheduling.",
        ),
    )
    b.stop(y)
    b.foot(
        "evidence/EXITS.md   /   absence_cap.csv   /   absence_cap_effects.csv   /   Theory 331 to 335"
    )


def choices(b):
    y = b.section(
        "choices",
        "L   /   Reading unfamiliar questions      04",
        "A good answer in the list",
        "What if the reader remembers all of its earlier proposals? At each stopping point it can use one phrase, several phrases, an earlier response or no answer at all.",
        2,
    )
    y = b.heading(y, "The same half allowance, different choices")
    y = b.table(
        y + 2,
        [U - 193, 55, 62, 76],
        [
            ["Selection rule", "F1", "Refuse", "Several"],
            ["Original schedule and set answer", "59.61", "84.67", "11.64"],
            ["Original schedule and one quotation", "59.87", "84.68", "2.44"],
            ["Original schedule and new chooser", "59.40", "86.62", "4.68"],
            ["New schedule and set answer", "58.86", "82.15", "16.89"],
            ["New schedule and latest choices", "59.83", "87.40", "3.94"],
            ["New schedule and full history", "59.46", "87.33", "3.27"],
        ],
        emph=(1, 6),
        height=23,
    )
    y = b.note(
        y + 14,
        "Refuse measures correct rejection of negative requests. Several reports F1 on the 1,434 cases with multiple marked values. The new rule learned to estimate the chance that the entire response was correct.",
    )
    y = b.two(
        y + 18,
        (
            "What the chooser overlooked",
            "The new rule used 8,280 earlier responses. On the multi-value cases it chose a set that differed from the best single phrase only 22 times. Of those choices, 21 were correct.",
        ),
        (
            "How it compared",
            "Using the new history and schedule gained 4.61 points over the best fixed mix of 21 plans. It changed F1 by -0.15 points [-0.76, +0.33] versus the earlier adaptive method.",
        ),
    )
    y = b.heading(y + 16, "If the answer key could select the reply")
    y = b.table(
        y,
        [U - 174, 87, 87],
        [
            ["Permissions at half work", "F1", "Usable?"],
            ["New chooser with history", "59.46", "Yes"],
            ["Perfect choice, latest responses", "80.16", "No"],
            ["Perfect choice, all paid responses", "82.43", "No"],
            ["Perfect choice and schedule", "90.06", "No"],
        ],
        emph=(3,),
        height=21,
    )
    y = b.note(
        y + 14,
        "For the last row, pay the least extra work needed to find each correct answer, take those purchases in ascending cost within each batch and withhold everywhere else. Every success is worth one, so this gives an exact upper bound. Real readers must identify correct answers unaided.",
    )
    b.stop(y)
    b.foot(
        "evidence/RECALL.md   /   recall_macro.csv   /   recall_oracle.csv   /   Theory 368 to 370"
    )


def cost_unseen(b):
    y = b.section(
        "cost_unseen",
        "L   /   Reading unfamiliar questions      05",
        "The cost of a new relationship",
        "Here the model has 10,000 different requests. The correct sentence accompanies each one. The service must return actual words and positions or decline. We timed 30 alternatives twice.",
        1,
    )
    y = b.heading(y, "Faster readings with different answers")
    y = b.table(
        y + 2,
        [U - 257, 67, 55, 72, 63],
        [
            ["Reader", "Seconds", "F1", "Correct", "Speed"],
            ["Full, set of quotations", "52.22", "69.83", "76.35", "1.00x"],
            ["Full, independent endpoints", "52.33", "69.37", "76.03", "1.00x"],
            ["Public RoBERTa", "150.94", "67.19", "74.63", "0.35x"],
            ["Small stored article field", "2.11", "38.43", "52.28", "24.70x"],
            ["Include the question in that field", "2.24", "41.29", "54.46", "23.30x"],
            ["Forecast half the work", "29.03", "66.25", "73.99", "1.80x"],
            ["Enforce half the work", "28.99", "64.97", "73.11", "1.80x"],
            ["Enforce seven eighths", "49.21", "68.82", "75.60", "1.06x"],
        ],
        emph=(1, 4, 7),
        height=22.5,
    )
    y = b.note(
        y + 14,
        "Correct includes correct refusals. Here we use distinct requests from the first fold with 5,407 positive and 4,593 negative labels. Results for all ten folds are on page 110. Both clocks include loading the weights.",
    )
    y = b.heading(y + 18, "How quickly does the first investment pay off?")
    y = b.table(
        y,
        [U - 254, 56, 62, 68, 68],
        [
            ["Cumulative seconds", "1", "100", "1,024", "10,000"],
            ["Full set model", "0.236", "1.207", "6.281", "52.217"],
            ["Half limit", "0.419", "0.903", "3.729", "28.993"],
            ["Stored field", "0.339", "0.473", "0.827", "2.114"],
        ],
        emph=(2,),
        height=22,
    )
    y = b.two(
        y + 22,
        (
            "Quality sets the limit",
            "The seven-eighths rule missed the one-point F1 floor by 0.0104 points. The forecast used 54.07% of the available increments. Enforcing the cap cut quality further.",
        ),
        (
            "What reuse alone bought",
            "The small model took 2.35 seconds when it recomputed its source features every time. Saving them cost about 96 MB for scores alone. A smaller model accounts for most of the apparent speedup.",
        ),
    )
    b.stop(y)
    b.foot(
        "evidence/ABSENCE-COST.md   /   absence_open_test_times.csv   /   Two CPU threads on M1 Pro"
    )


def cost_known(b):
    y = b.section(
        "cost_known",
        "L   /   Reading unfamiliar questions      06",
        "A record for 25 questions",
        "When every supported property has a name, one writer can decide all of them before knowing what someone will ask. We tested a compact record against the writer at every address.",
        1,
    )
    y = b.heading(y, "9,812 sentences, 245,300 distinct decisions")
    y = b.par(
        y,
        "A bit marks a property for which the writer gave an answer. Further numbers specify the gaps and lengths of every quotation. We stored the original text so that the reader could return the words. Both record readers reproduced every decision, including refusals.",
    )
    y = b.table(
        y + 3,
        [U - 220, 108, 112],
        [
            ["Portable archive, same file", "Compact rows", "Expand on load"],
            ["Load writer, encode and serialize", "1.489 s", "1.489 s"],
            ["Reload and validate", "75.77 ms", "83.22 ms"],
            ["Answer 10,000 distinct requests", "27.71 ms", "8.21 ms"],
            ["Total from an empty service", "1.592 s", "1.580 s"],
        ],
        emph=(3,),
        height=23,
    )
    y = b.note(
        y + 15,
        "The compressed text took 743,003 bytes. Decisions added 112,353. Of 56,578 nonempty records, 2,575 contained more than one span. The expanded representation uses additional memory.",
    )
    y = b.heading(y + 18, "Compare services on the labeled requests")
    y = b.table(
        y,
        [U - 215, 67, 66, 82],
        [
            ["Method", "Seconds", "F1", "Changed"],
            ["Set model on request", "1.677", "82.24", "0"],
            ["Build compact rows as needed", "1.564", "82.24", "0"],
            ["Build expanded rows as needed", "1.589", "82.24", "0"],
            ["Single phrase on request", "1.643", "83.23", "930"],
            ["Independent endpoints", "1.644", "82.71", "1,029"],
        ],
        emph=(2, 4),
        height=21.5,
    )
    y = b.note(
        y + 14,
        "These services start with no cached answers and produce literal addresses. Changed counts different responses versus the first row. The compact version saved a factor of 1.05 over the cheapest comparable direct method.",
    )
    y = b.callout(
        y + 9,
        "Why milliseconds became seconds",
        "The clients asked for just 4.08% of all possible decisions. A lookup is cheap, but nearly every request here needed a new source. Only the original 10,000 requests have answer grades in this timing sample.",
    )
    b.stop(y)
    b.foot(
        "evidence/ABSENCE-COST.md   /   absence_test_books.csv   /   absence_closed_test_times.csv"
    )
