"""From forecasts of attention derivatives to a shortened question answering model."""

from .layout import BOLD, GRAY, INK, MID, SANS, TEAL, L, U, row

TOPIC = "BH   /   Predicting which words matter     "


def forecast(b):
    y = b.section(
        "prior_words",
        TOPIC + "01",
        "Can we predict which context matters?",
        "Measuring the effect of every word with the original model costs a full read. A smaller network learned to predict these effects before the passage and question enter the main reader together.",
    )
    y = b.heading(y, "What can the selector see?")
    y = b.two(
        y + 5,
        (
            "At training time",
            "The full model reads a question and two passages. For each passage it predicts start and end scores. Working backwards from a smooth answer score gives the effect of changing the weight of each word.",
        ),
        (
            "At question time",
            "A small network sees the question representation, stored word vectors, token identities and positions. It predicts five distributions over the words. It cannot inspect the full reader's choice.",
        ),
    )
    y = b.heading(y + 16, "Five signals from one network")
    data = [
        ["Signal", "What a high value means"],
        ["Start", "The answer may begin at this position."],
        ["End", "The answer may finish here."],
        ["Context influence", "Changing this word's weight can change the answer score."],
        ["Late influence", "The final six layers are sensitive to this word."],
        ["Attention", "The model directs a large share of attention here."],
    ]
    y = b.table(y, [135, U - 135], data, emph=(3,), left=(0, 1), height=24, pt=9.4)
    y = b.par(
        y + 20,
        "Training on 74,546 pairs took 176 seconds for six passes after preparing the teaching data. The selected model has 190,152 parameters and occupies 762,413 bytes. The passage index and the question encoder are separate costs.",
    )
    y = b.callout(
        y + 12,
        "What can we do in 0.279 seconds?",
        "With the inputs ready, the model forecast all five signals on 320,927 positions across 2,048 passages. It still had to choose positions, read the surviving words and return a quotation.",
    )
    b.stop(y)
    b.foot("MAPLE.md   /   maple_fit.csv   /   maple_offers.csv   /   One joint forecast")


def copies(b):
    y = b.section(
        "prior_copies",
        TOPIC + "02",
        "More of the same answers survived",
        "With half of each passage, the mixture using predicted influence kept the original answer 62 more times than the mixture using attention. We then looked at why the answers changed.",
    )
    y = b.heading(y, "Exact agreement on 2,048 question and passage pairs")
    data = [["How to choose words", "25%", "50%", "75%", "Lost", "Changed"]]
    for name, k in (
        ("Random", "teacher_random"),
        ("Endpoints", "answer"),
        ("Attention", "attention"),
        ("Influence", "effect"),
        ("Endpoints + attention", "plus_attention"),
        ("Endpoints + influence", "plus_effect"),
        ("Full model's own mixture", "teacher_plus_effect"),
        ("Known answer window", "teacher_window"),
    ):
        v = [row("maple_agreement", role="both", method=k, resolution=f) for f in (0.25, 0.5, 0.75)]
        data.append(
            [
                name,
                *[f"{int(a['same']):,}" for a in v],
                *[f"{int(v[1][r]):,}" for r in ("lost", "context")],
            ]
        )
    y = b.table(y, [U - 323, 61, 61, 61, 60, 80], data, height=22, emph=(6,))
    y = b.note(
        y + 13,
        "At 50%, Lost counts pairs without one or both original endpoints. Changed counts pairs where both survived but the answer moved. The final two rows use a complete read to make the choice first.",
    )
    y = b.heading(y + 13, "Why the mixture helped")
    y = b.par(
        y,
        "Compared with the attention mixture, the influence mixture lost at least one endpoint on seven more pairs but avoided 69 changes with both endpoints still available. Its net gain was 3.03 points, with a paired interval of 1.44 to 4.76 across 48 articles.",
    )
    y = b.callout(
        y + 11,
        "What this score leaves open",
        "Influence alone matched 1,557 earlier decisions. Its advantage over the mixture remained uncertain. Every such match reproduces the earlier decision, including any error in it. The next test uses human answers.",
    )
    b.stop(y)
    b.foot("maple_agreement.csv   /   maple_differences.csv   /   1,024 sources and 1,024 rivals")


def allocate(b):
    y = b.section(
        "prior_depth",
        TOPIC + "03",
        "Which words can leave at layer six?",
        "One word can help disambiguate a date while another is a possible answer. We give each word zero, six or twelve updates and retain its original position throughout.",
    )
    y = b.heading(y, "An illustrative passage of eight positions")
    words = ["Draft", "in", "May.", "Then", "adopted", "in", "June", "2019."]
    states = [1, 0, 2, 0, 1, 0, 2, 2]
    x = L + 98
    for j, w in enumerate(words):
        b.label(
            x + (j + 0.5) * 50,
            y + 11,
            w,
            8.35,
            BOLD if states[j] else SANS,
            INK if states[j] else MID,
            "center",
        )
    for r, label in enumerate(("Layers 1 to 6", "Layers 7 to 12")):
        b.label(L, y + 37 + 30 * r, label, 9.25, BOLD, INK)
        for j, s in enumerate(states):
            b.box(x + 50 * j + 2, y + 22 + 30 * r, 46, 22, TEAL if s > r else GRAY, r=2)
    y = b.note(
        y + 94,
        "Teal positions receive an update. This example spends eight blocks out of sixteen. Each block contains six layers. Only the positions in the bottom row can begin or end an answer.",
    )
    y = b.heading(y + 16, "How to divide a fixed budget")
    y = b.par(
        y,
        "Reserve the strongest endpoint for both blocks. For the other words, give 55% of the final score to the endpoint probability and 45% to context influence. Score the first block alone from the context signal, discounting the influence of the last six layers. Optimize the resulting integer allocation.",
    )
    y = b.par(
        y + 5,
        "To give neighbors a share of the context priority, take four heat equation steps on the line of passage positions. No mass crosses either end. Average the new and old signals. Keep the endpoint probabilities unchanged.",
    )
    y = b.callout(
        y + 12,
        "How to train when the correct word is gone",
        "Keep the full model's remaining probability mass when teaching the shorter network. If almost all its mass went to a missing answer, the remaining words get little weight. Two training passes on 74,546 pairs took 810 seconds.",
    )
    b.stop(y)
    b.foot("PINE.md   /   THEORY §§871 to 873   /   Input embeddings and forecasts frozen")


def answers(b):
    y = b.section(
        "prior_answers",
        TOPIC + "04",
        "Did the reader find the right words?",
        "Each question comes with a known source and a highly ranked alternative. Choose one paragraph and return words from it. Human answer F1 measures the overlap with accepted answers.",
    )
    y = b.heading(y, "Same 1,024 questions at four sizes")
    data = [["Reader", "F1", "Source", "Given", "Updates", "Padded"]]
    for f, word in ((1.0, "full"), (0.125, "1/8"), (0.25, "1/4"), (0.5, "1/2")):
        for reader in ("original", "adapted"):
            r = row("pine_summary", reader=reader, rate=f, method="full" if f == 1.0 else "heat")
            data.append(
                [
                    reader.capitalize() + "   " + word,
                    *[
                        f"{100 * float(r[k]):.2f}"
                        for k in ("f1", "source", "given", "work", "padded")
                    ],
                ]
            )
    y = b.table(y, [U - 351, 55, 67, 65, 84, 80], data, height=23, emph=(6, 8))
    y = b.note(
        y + 13,
        "Source is the percentage choosing the right paragraph. Given measures answer F1 if given that paragraph. Updates and Padded show percentages of full position updates before and after rounding up to batch widths.",
    )
    y = b.heading(y + 13, "Why a quarter costs more than a quarter")
    y = b.par(
        y,
        "The question and special symbols stay active throughout the read. The shorter reader used 1,363,500 updates against 4,242,156 for the full input. Bringing every row to its batch width raised its share of work to 42.26%. Forecasts and retrieval would add time on top.",
    )
    y = b.callout(
        y + 10,
        "The trade at half the passage",
        "The adapted reader gave up 0.53 answer points. Its 95% interval ran from a loss of 1.86 to a gain of 0.92. Even before padding, that reader needed 54.76% of the original position updates.",
        warm=True,
    )
    b.stop(y)
    b.foot("pine_summary.csv   /   pine_differences.csv   /   Article resampling with 10,000 draws")


def isolate(b):
    y = b.section(
        "prior_isolate",
        TOPIC + "05",
        "Where the 85.52 score came from",
        "Forecasting the effect of context mattered. Letting that forecast spread to neighboring positions had a much smaller measured effect. We can separate the two by switching one part at a time.",
    )
    y = b.heading(y, "The quarter reader against nine alternatives")
    data = [["Alternative", "Other F1", "Change", "95% interval"]]
    for title, who, k in (
        ("Endpoints only", "adapted", "endpoint"),
        ("Contiguous window", "adapted", "window"),
        ("Attention, equal layer counts", "adapted", "matched"),
        ("Attention sets the counts", "adapted", "attention"),
        ("One ranking for both blocks", "adapted", "uniform"),
        ("No heat diffusion", "adapted", "raw"),
        ("No integer repair", "adapted", "nested"),
        ("No adaptation", "original", "heat"),
        ("Original full reader", "original", "full"),
    ):
        c = row(
            "pine_differences",
            reader="adapted",
            other=who,
            control=k,
            metric="f1",
            model="heat",
            rate=0.25,
        )
        a = row("pine_summary", reader=who, method=k, rate=1.0 if k == "full" else 0.25)
        data.append(
            [
                title,
                f"{100 * float(a['f1']):.2f}",
                f"{float(c['change']):+.2f}",
                f"{float(c['low']):+.2f} to {float(c['high']):+.2f}",
            ]
        )
    y = b.table(y, [U - 268, 72, 76, 120], data, height=22, emph=(2, 3, 6))
    y = b.note(
        y + 13,
        "Change is 85.52 minus the alternative before rounding. Primary controls were matched attention, the window and full reading. The other comparisons help diagnose which choices mattered.",
    )
    y = b.heading(y + 14, "What remains uncertain")
    y = b.par(
        y,
        "We fitted one shared network and used development articles that pretrained readers may have seen before. The test isolates changes in how a fixed forecast is used. It cannot establish that the specific derivative targets are necessary for the improvement.",
    )
    y = b.callout(
        y + 10,
        "The test outside a supplied pair",
        "A live service has to find the passages, compute the forecasts and decide whether to read more. A change to one reply can also change the next purchase.",
    )
    b.stop(y)
    b.foot("pine_articles.csv   /   Same candidates, reference words, forecast and scoring rule")
