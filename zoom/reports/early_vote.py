"""Independent transfer, answer agreement and the cost of the article writer."""

from .layout import BOLD, GRAY, MID, MONO, SLATE, TEAL, L, R, U, row

TOPIC = "AT   /   An earlier answer     "


def accuracy(b):
    y = b.section(
        "vote_transfer",
        TOPIC + "01",
        "Can fewer layers answer better?",
        "On a second collection, a vote taken at layer 28 answered 15 more questions correctly than the model at layer 36. We chose the depth and the vote on earlier stories, then carried them over unchanged.",
        0,
    )
    y = b.heading(y, "One choice among four letters")
    y = b.par(
        y,
        "There were 534 questions about 29 articles. Each question had its own four options. Seven forecasts used the current representation, its recent changes or the history of the four answer scores. An earlier fit to human answers fixed how to combine their votes.",
    )
    y += 18
    for j, (label, correct, color) in enumerate(
        [("Full model", 431, SLATE), ("Raw at 28", 431, SLATE), ("Vote at 28", 446, TEAL)]
    ):
        a = L + 96
        width = U - 192
        top = y + j * 27
        b.label(L, top + 9, label, 9.7, BOLD, color)
        b.box(a, top, width, 11, GRAY)
        b.box(a, top, width * correct / 534, 11, color)
        b.label(R, top + 9, f"{correct}   /   {correct / 534:.2%}", 9.8, BOLD, color, "right")
    y = b.note(
        y + 87,
        "Each bar starts at zero and shows the share of the 534 questions answered correctly.",
    )
    y = b.heading(y + 18, "Where the gain came from")
    data = [["Article source", "Articles", "Questions", "Full", "Vote", "Gain"]]
    for k, title in [
        ("Slate", "Slate"),
        ("misc-longshort", "Short and long stories"),
        ("misc-openaccess", "Open access"),
        ("misc-freesouls", "Free Souls"),
    ]:
        n = row("vantage_summary", mode="serial", method="native", source=k)
        v = row("vantage_summary", mode="serial", method="vote28", source=k)
        data.append(
            [
                title,
                n["articles"],
                n["n"],
                n["correct"],
                v["correct"],
                f"{int(v['correct']) - int(n['correct']):+}",
            ]
        )
    y = b.table(y, [U - 292, 59, 76, 53, 53, 51], data, height=22)
    y = b.two(
        y + 25,
        (
            "Which answers changed?",
            "The vote repaired 31 mistakes. It also spoiled 16 correct answers. Ten more disagreements exchanged one wrong letter for another. Twelve articles improved, four declined and 13 tied.",
        ),
        (
            "Difficult questions",
            "On 192 difficult requests, the full model got 140 right and the vote got 147. The difference of 3.65 points has a 95% interval from -0.46 to +8.14. A gain in this subgroup is less certain.",
        ),
    )
    y = b.callout(
        y + 4,
        "A gain on new articles",
        "Overall accuracy rose by 2.81 points [0.56, 5.09]. The interval resamples articles, keeping both sets of questions together. The public development release could have appeared in model pretraining.",
    )
    b.stop(y)
    b.foot(
        "VANTAGE.md   /   vantage_summary.csv and vantage_effects.csv   /   10,000 paired article resamples"
    )


def timing(b):
    y = b.section(
        "vote_clock",
        TOPIC + "02",
        "Who pays for the last eight layers?",
        "A model that can stop at depth 28 for every request can stop preparing the article there, too. When even one answer might need all 36 layers, a conventional cache must be ready for it.",
    )
    y = b.heading(y, "Elapsed time in seconds, including the writer")
    items = [["Individual requests", "Right", "Same", "Write", "Read", "Total"]]
    for k, label in [
        ("native", "Full model"),
        ("raw28", "Raw at 28"),
        ("change28", "Single change at 28"),
        ("vote28", "Vote at 28"),
        ("path_teacher", "Adaptive flow"),
        ("level_teacher", "Flow without changes"),
        ("local_teacher", "Current votes"),
        ("raw", "Stop on raw score"),
    ]:
        v = row("vantage_summary", source="all", mode="serial", method=k)
        items.append(
            [
                label,
                v["correct"],
                v["same"],
                *[f"{float(v[t]):.2f}" for t in ("writer", "reader", "total")],
            ]
        )
    y = b.table(y, [U - 311, 52, 55, 65, 66, 73], items, height=21.5, emph=(4, 5))
    y = b.note(
        y + 14,
        "Right counts human answers. Same counts agreement with the full model. Each reader pays once for preparing each of the 29 articles. Model loading and input tokenization are separate.",
    )
    y = b.heading(y + 16, "Two different objectives")
    y = b.par(
        y,
        "The vote gave the most correct answers. Its smaller cache held exactly the same entries as the first 28 layers of the larger one. Across the articles, storage fell from 12.52 to 9.74 GiB. Reading and writing together ran 1.289× as fast as the full model. The raw forecast took about the same time.",
    )
    y = b.par(
        y + 8,
        "The adaptive rule preserved 533 of 534 original decisions. It stopped at layer 24 or 28 on 468 requests, and went to the end 33 times. It ran 1.300× as fast after the memory was ready, falling to 1.105× including preparation. Dropping the change terms cost three more disagreements and saved 2.54 seconds.",
    )
    y = b.callout(
        y + 9,
        "A test for any amount of reuse",
        "The vote spent more than half the time on writing and more than half the time on reading. Even an unlimited number of requests with this cost profile cannot double the speed. The adaptive rule has the same limitation.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "vantage_books.csv   /   vantage_crossover.csv   /   One timing per method and request on one device"
    )


def packing(b):
    y = b.section(
        "vote_queue",
        TOPIC + "03",
        "One article, eight separate questions",
        "When requests arrive together, the model can read the article memory once per group. We must preserve the positions within each question and prevent one question from seeing another.",
    )
    y = b.heading(y, "Which keys may each token see?")
    y += 7
    a = L + 128
    width = (U - 144) / 14
    for i, tag in enumerate(["Question A", "Question B"]):
        b.label(L, y + 29 + 48 * i, tag, 9.6, BOLD, MID)
        for t in range(3):
            for j in range(14):
                show = j < 8 or 8 + 3 * i <= j <= 8 + 3 * i + t
                color = (SLATE if j < 8 else TEAL) if show else GRAY
                b.box(a + j * width, y + 9 + i * 48 + t * 14, width - 2, 11, color)
    for x, label in [(4, "Article"), (9.5, "A"), (12.5, "B")]:
        b.label(a + x * width, y - 2, label, 8.6, MONO, SLATE, "center")
    y = b.note(
        y + 114,
        "Each row is one token. Dark cells are article keys. Green cells belong to the same question. Light cells are hidden. The first token of both questions has the same position just after the article.",
    )
    y = b.par(
        y + 10,
        "Each row sees the same terms in its attention potential as it would alone. The values and their gradients are therefore equal in exact arithmetic. Changing neighboring words at fixed shapes left the full model's tested letter scores identical in all 79 groups with neighbors.",
    )
    items = [["Packed calls", "Right", "Changed", "Helped", "Hurt", "Total, s"]]
    for k, label in [
        ("tile", "Full projection tile"),
        ("change28", "Change at 28"),
        ("vote28", "Vote at 28"),
    ]:
        d = row("vantage_summary", source="all", mode="queue", method=k)
        items.append(
            [label, d["correct"], d["moved"], d["helped"], d["hurt"], f"{float(d['total']):.2f}"]
        )
    y = b.table(y + 3, [U - 320, 52, 74, 60, 55, 79], items, height=23, emph=(3,))
    y = b.note(
        y + 14,
        "Changes are relative to the same calculation on separate questions. Total includes writing. All 534 questions were served in 86 groups. Time waiting for a group to fill is excluded.",
    )
    y = b.par(
        y + 12,
        "Changing the batch shape changed 12 votes, helping four and hurting eight. The grouped vote still beat the full model by 11 correct answers. It took 0.48 seconds more than the simpler change forecast.",
    )
    y = b.callout(
        y + 8,
        "What survived the test",
        "Sharing a prefix preserved the mathematical information available to each request. The number of correct answers depended on floating-point computation as well as that information.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "THEORY.md section 797   /   vantage_deliveries.csv   /   vantage_summary.csv   /   One letter per request"
    )
