"""What a reusable writer can answer on original and changed requests."""

from .layout import (
    U,
)


def locate(b):
    y = b.section(
        "locate",
        "K   /   Querying a stored fact      01",
        "Locate the actual words",
        "The 34-property article writer can mark starts and ends of a quotation before a reader asks a question. Does the differential equation carry useful information beyond the immediate neighborhood of a word?",
        0,
    )
    y = b.heading(y, "Same article choices, no prior quotation")
    y = b.table(
        y + 2,
        [U - 260, 69, 62, 70, 59],
        [
            ["Writer", "Position", "Answer", "Support", "Joint"],
            ["Local, 64 units", "67.26", "80.03", "86.70", "69.88"],
            ["Flow, 64 units", "68.98", "81.61", "88.24", "71.88"],
            ["Local, 128 units", "69.50", "82.12", "88.33", "72.45"],
            ["Flow, 128 units", "70.88", "82.90", "89.43", "73.91"],
            ["Attention, sentence supervision", "13.41", "43.34", "90.58", "13.34"],
            ["Attention, phrase supervision", "73.76", "84.59", "90.10", "76.47"],
        ],
        emph=(2, 6),
        height=24,
    )
    y = b.note(
        y + 14,
        "12,576 public April 2Wiki questions. All columns are exact percentages. Position requires the right sources and an aligned phrase for each role. Joint requires the right answer, support and claims.",
    )
    y = b.two(
        y + 15,
        (
            "The value of carrying state",
            "At width 64, the flow improved position accuracy by 1.72 points [0.51, 2.75]. At width 128 it gained 1.38 [0.50, 2.70]. Matched local models used the same learned maps with limited reach.",
        ),
        (
            "The value of precise labels",
            "A six-layer attention reader found the correct sentences on 90.58% after training on sentence labels. It still missed most exact phrases. Training directly on phrases put it ahead of both flows.",
        ),
    )
    y = b.callout(
        y + 8,
        "What the experiment isolates",
        "The 64-unit comparison supports the use of state that travels beyond a small neighborhood. Its direct sigmoid update is the exact solution of the same equation. This result cannot separate the equation from its equivalent recurrent computation.",
    )
    y = b.note(
        y + 16,
        "The question grammar and article graph use training data throughout. The following comparisons use nine planned tests and 5,000 resamples of 7,079 connected title groups, one with 2,834 questions.",
    )
    b.stop(y)
    b.foot(
        "evidence/PREDICATES.md   /   fact_apr_dev_final.csv   /   FLOWS-CONTRASTS.md   /   See pages 59 and 60"
    )


def multivalue(b):
    y = b.section(
        "multivalue",
        "K   /   Querying a stored fact      02",
        "Two ways to increase detail",
        "One can solve the same equation more accurately. One can also change the output from a single value to a collection of values. Only the second change gives a question access to several names or dates.",
        0,
    )
    y = b.heading(y, "First hold the writer fixed")
    y = b.table(
        y + 1,
        [U - 271, 87, 99, 85],
        [
            ["Steps per wordpiece", "RMS error", "Quote changed", "Joint exact"],
            ["1", "0.4240", "8.56%", "70.52%"],
            ["4", "0.1239", "2.56%", "71.75%"],
            ["16", "0.0322", "0.72%", "71.91%"],
            ["32", "0.0162", "0.34%", "71.94%"],
            ["256", "0.00204", "0.048%", "71.88%"],
            ["1,024", "0.000510", "0%", "71.88%"],
            ["4,096", "0.000128", "0%", "71.88%"],
            ["Direct solution", "0", "0%", "71.88%"],
        ],
        emph=(4, 8),
        height=21.5,
    )
    y = b.note(
        y + 14,
        "3,588,371 paired start and end outputs. The root mean square score error shrank against the direct update. The joint result peaked at 32 in the rows shown. We evaluated repeated subdivided steps by a formula.",
    )
    y = b.heading(y + 16, "Then allow several values and matching prior evidence")
    y = b.table(
        y + 1,
        [U - 259, 61, 73, 61, 64],
        [
            ["Output rule", "Answer", "Support", "Claims", "Joint"],
            ["First value", "87.65", "90.90", "81.97", "80.22"],
            ["Rerank and choose one", "88.18", "91.46", "84.66", "82.82"],
            ["Return multiple quoted values", "88.73", "91.54", "85.49", "83.65"],
            ["Choose support separately", "88.73", "91.67", "85.49", "82.94"],
        ],
        emph=(3,),
        height=21,
    )
    y = b.callout(
        y + 13,
        "More accurate computation can still preserve a mistake",
        "With the same access to prior observations, multiple values added 0.83 joint points [0.30, 1.33] over one reranked value. Independent support omitted a sentence behind a claim in 3.55% of questions. We kept each quote inside the evidence.",
    )
    b.stop(y)
    b.foot(
        "PREDICATES-SETS.md   /   fact_apr_dev_curve_flow64_4.csv   /   fact_apr_dev_sets.csv   /   Theory 322"
    )


def prior(b):
    y = b.section(
        "prior",
        "K   /   Querying a stored fact      03",
        "What the reader already knew",
        "The combined exact score was 83.65%. The same reader can be close to perfect or almost helpless depending on whether a quotation has appeared before and whether its target exists at a usable address.",
        2,
    )
    y = b.heading(y, "Which information was available?")
    y = b.table(
        y + 2,
        [U - 170, 84, 86],
        [
            ["Overlapping groups", "Questions", "Joint exact"],
            ["All aligned roles seen in training", "3,266", "99.63%"],
            ["No aligned role with a prior match", "4,804", "78.29%"],
            ["No reference source seen by the writer", "3,835", "76.19%"],
            ["A later sentence is required", "6,715", "74.68%"],
            ["An article lacks an unambiguous phrase", "351", "7.41%"],
        ],
        emph=(3,),
        height=24,
    )
    y = b.note(
        y + 14,
        "The 34 relations are known. Prior coverage refers to an observation for that source and property. The multi-value flow beat its matched local competitor by 0.80 joint points [0.23, 1.68].",
    )
    y = b.heading(y + 15, "Can we ask the larger model only when needed?")
    y = b.par(
        y,
        "In a separate experiment the output is fixed to one phrase per field. Replacing an article's initial prediction with a six-layer attention result costs tokens. The first read, its index and the decision still have to be paid for.",
    )
    y = b.table(
        y + 1,
        [U - 237, 85, 71, 81],
        [
            ["Which articles get another read?", "Upgrades", "Tokens", "Joint exact"],
            ["None", "0", "0%", "79.29%"],
            ["Lowest confidence", "1,208", "11.74%", "80.42%"],
            ["Current error risk", "2,084", "9.56%", "80.76%"],
            ["Chance of fixing the joint result", "1,638", "10.59%", "81.06%"],
            ["All eligible articles", "14,565", "100%", "81.63%"],
        ],
        emph=(4,),
        height=21.5,
    )
    y = b.callout(
        y + 12,
        "What changed at equal additional work",
        "The joint decision gained 1.50 points [0.87, 2.33] over the best mixture of 64 fixed masks. Its loss against all upgrades was 0.57 points [0.09, 1.28]. The interval still allows more than one point of loss.",
    )
    b.stop(y)
    b.foot(
        "evidence/PREDICATES.md   /   fact_apr_dev_frontier.csv   /   fact_apr_dev_complete_effects.csv"
    )


def revision(b):
    y = b.section(
        "revision",
        "K   /   Querying a stored fact      04",
        "The words survived the edit",
        "A previously quoted sentence can move when new lines are inserted above it. A reader can also choose the wrong fact after the insertion. We measured the two errors separately.",
        0,
    )
    y = b.heading(y, "Same reader, different source or question")
    y = b.table(
        y + 1,
        [U - 238, 70, 61, 107],
        [
            ["Intervention", "Exact", "F1", "Change in exact"],
            ["Original", "86.55", "90.06", "Reference"],
            ["New question, same articles", "36.49", "39.34", "-50.06"],
            ["One unrelated sentence", "79.59", "84.63", "-6.97"],
            ["One related sentence", "79.62", "84.75", "-6.94"],
            ["Both sentences", "79.33", "84.38", "-7.22"],
            ["Reverse their order", "79.27", "84.31", "-7.28"],
        ],
        emph=(2,),
        height=23,
    )
    y = b.note(
        y + 14,
        "Ho and colleagues' 12,576 examples. Each text intervention has five versions. These are normalized literal answers with no alias credit. All text here is newly processed, with the original reader's rules fixed.",
    )
    y = b.heading(y + 15, "Audit the address")
    y = b.par(
        y,
        "Check that every old article is still the exact final sequence of lines of its new version. Add the number of inserted lines to each sentence index and recheck the original character interval. Of 621,600 previously quoted intervals, 579,040 moved. All 621,600 survived.",
    )
    y = b.two(
        y + 12,
        (
            "How the grade changed",
            "On 250,120 comparable pairs, holding the new reader's choices fixed, exact support rose from 75.40% to 88.58% when measured at the mapped original sentences.",
        ),
        (
            "What did not change",
            "The reader still answered 79.45% correctly across all 251,520 pairs. The mapping is a supplementary check of whether the old source was found. It leaves official grades unchanged.",
        ),
    )
    y = b.callout(
        y + 6,
        "Why a surviving quote can be unsafe to reuse",
        "Suppose the first line corrects the editor's name and the earlier attribution remains in the article. Its words and address can be verified perfectly. Answering a question about the current editor still requires considering the correction.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "evidence/ALTER.md   /   redline_totals.csv   /   alter_effects.csv   /   Ho et al. 2023   /   Theory 374 and 375"
    )


def lead(b):
    y = b.section(
        "lead",
        "K   /   Querying a stored fact      05",
        "A familiar opening",
        "Can the reader withstand new introductions without the old evaluation article? It knows its training articles. If their wording survives in a suffix, it can find the old start. Otherwise it can estimate which line fits the title.",
        0,
    )
    y = b.heading(y, "20 versions of the same 12,576 questions")
    y = b.table(
        y + 1,
        [U - 157, 77, 80],
        [
            ["How to start the article", "Exact", "Token F1"],
            ["Read from the top", "79.45", "84.52"],
            ["Find the title near the start of a line", "80.55", "85.40"],
            ["Recognize introductions", "84.18", "88.24"],
            ["Look for matching training text", "86.31", "89.85"],
            ["Use both signals with the local writer", "85.68", "89.29"],
            ["Use both signals with the flow writer", "86.45", "89.98"],
        ],
        emph=(4, 6),
        height=23,
    )
    y = b.note(
        y + 13,
        "An exploratory follow-up. At most three lines can be skipped. All reported quotations are checked against the current source. Each question contributes its average over 20 versions.",
    )
    y = b.two(
        y + 18,
        (
            "Recognizing old text",
            "The combined reader recovered 7.00 points [6.09, 8.00]. Only 0.14 [0.005, 0.345] came on top of the exact match rule. Clean inputs lost eight correct answers.",
        ),
        (
            "When the sources are new",
            "On 3,307 requests without a single supporting title in the training registry, exact answers rose from 81.26% to 81.57%. The interval on the gain spanned -0.13 to +0.77 points.",
        ),
    )
    y = b.heading(y + 15, "What still gets skipped")
    y = b.par(
        y,
        "A matching suffix recovered 43% of displaced starts. The combination recovered 75% and also skipped lines on 4,820 unshifted articles. A new line could say that Kai is now the sole editor, despite a credit below. The old text still names Ren. Our check can pass and leave the reader with only Ren.",
    )
    y = b.callout(
        y + 1,
        "Why the result is narrow",
        "The benchmark inserts distractions. A reader of genuine revisions needs to decide which claims are current and flag conflicts. A text match alone cannot do that.",
        warm=True,
    )
    b.stop(y)
    b.foot("evidence/LEAD.md   /   lead_means.csv   /   lead_effects.csv   /   tests/test_lead.py")


def intent(b):
    y = b.section(
        "intent",
        "K   /   Querying a stored fact      06",
        "Reuse a fact, change the answer",
        "First ask where a film's director was born. Then ask who directed the film. The old answer names a place. A record of the two facts also names the person. The second answer is already in that record.",
        0,
    )
    y = b.heading(y, "Read the request before choosing what to reuse")
    y = b.par(
        y,
        "The old grammar expected two steps even when a question requested just one. We inspected a diagnostic tenth of the changed questions with article names masked, revised the grammar and tested it on the remainder. The earlier aggregate results were known.",
    )
    y = b.table(
        y + 1,
        [U - 164, 82, 82],
        [
            ["11,277 requests outside the diagnostic set", "Exact", "Token F1"],
            ["Repeat the old answer", "5.38", "8.67"],
            ["First extension, read again", "54.06", "56.92"],
            ["New grammar, read again", "90.40", "93.56"],
            ["Use an exact question cache", "90.39", "93.55"],
            ["Reuse single-property claims", "92.57", "94.81"],
            ["Reuse claims and comparisons", "92.58", "94.82"],
            ["Same permissions, local writer", "92.34", "94.53"],
        ],
        emph=(3, 6),
        height=23.5,
    )
    y = b.two(
        y + 22,
        (
            "How much did reuse help?",
            "The new grammar could reuse a proof on 10,793 requests. Against reading again this gained 2.18 points [1.22, 3.29]. It led local reuse by 0.24 points [-0.08, +0.70].",
        ),
        (
            "Where it broke",
            "The 484 misses scored 33.47% exact. On 2,024 questions with patterns missing from diagnostics, reuse reached 82.81%. On the originals the new grammar cost 0.69 points.",
        ),
    )
    y = b.callout(
        y + 7,
        "The measurement that permits comparison with the paper",
        "On all 12,576 edits the authors' scorer confirmed 90.35% exact with a fresh read. Ho and colleagues reported 37.09% for their strongest system. We specialized to this public task after studying it. The 92.55% result with prior evidence uses additional inputs.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "evidence/INTENT.md   /   intent_verified.csv   /   intent_effects.csv   /   Ho et al. 2023, Table 4"
    )
