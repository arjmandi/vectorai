"""Two local transitions, their marginal contribution and a training control."""

from .layout import BOLD, MID, MONO, RUST, TEAL, L, U, row

TOPIC = "BM   /   One final message     "
RATES = (
    ("1/8", 0.125),
    ("1/4", 0.25),
    ("5/16", 0.3125),
    ("3/8", 0.375),
    ("7/16", 0.4375),
    ("1/2", 0.5),
)


def scores(k, mode="both", reader="adapted", src="poplar", selector="heat"):
    return row(src + "_summary", stage="check", reader=reader, rate=k, mode=mode, selector=selector)


def start(b):
    y = b.section(
        "once_more",
        TOPIC + "01",
        "Let a word speak once more",
        "A word can help the next layer without receiving a new state of its own. This is worth testing when the alternative is to store a large cache of messages that have never seen the question.",
    )
    y = b.heading(y, "What happens to four words at a cut?")
    x = L + 83
    for j, title in enumerate(("Before", "Send", "Update", "Next layer")):
        b.label(x + j * 111, y + 4, title, 9, MONO, MID, "center")
    for i, word in enumerate(("Which", "street", "was", "closed")):
        yy = y + 32 + 25 * i
        color = RUST if i == 2 else TEAL
        b.label(L, yy + 3, word, 10.5, BOLD, color)
        for t in range(2 if i == 2 else 4):
            b.dot(x + t * 111, yy, 4.0, color)
            if t == 0 or (t and t < 3 and i != 2):
                b.arrow(x + t * 111 + 7, yy, x + (t + 1) * 111 - 7, yy, color, 1.05, 4)
        if i == 2:
            b.arrow(x + 118, yy - 2, x + 214, yy - 23, color, 1.0, 4)
            b.arrow(x + 118, yy + 2, x + 214, yy + 23, color, 1.0, 4)
            b.label(x + 222, yy + 3, "Stops", 9.25, BOLD, RUST, "center")
    y = b.note(
        y + 131,
        "Illustration only. Arrows show a subset of the messages. The orange word still provides a key and a value, but it no longer needs a query, an output projection or a feedforward update.",
    )
    y = b.heading(y + 12, "What survives exactly?")
    y = b.par(
        y,
        "At the boundary every remaining query sees the very same incoming keys and values. It gets the same answer as a full layer followed by removal of the discarded outputs. This identity holds for that one layer in exact arithmetic. The next layer has less context.",
    )
    y = b.heading(y + 10, "Why try it twice?")
    y = b.par(
        y,
        "At the first layer a departing word can transmit its original embedding and position. At layer seven it can transmit what the question and passage have already taught it. The earlier crop used the same local identity. Now a forecast chooses individual words, including separated ones.",
    )
    y = b.callout(
        y + 12,
        "The charge is explicit",
        "A departing word still needs two linear projections. Only the surviving positions receive an update. Nothing has to be written out for the next question.",
    )
    b.stop(y)
    b.foot("POPLAR.md   /   THEORY §§160, 906 to 907   /   Both cuts use original source positions")


def effect(b):
    y = b.section(
        "once_effect",
        TOPIC + "02",
        "A larger benefit at smaller budgets",
        "At a quarter of passage work both messages together raised answer F1 from 85.52 to 86.91. That improvement cost an extra 3.73% of the shorter model's arithmetic.",
    )
    y = b.heading(y, "Same weights and positions, different messages")
    data = [["Budget", "Neither", "First", "Seventh", "Both", "Gain and 95% interval"]]
    for label, f in RATES:
        vals = [100 * float(scores(f, m)["f1"]) for m in ("omit", "first", "seventh", "both")]
        r = row(
            "poplar_paired",
            stage="check",
            reader="adapted",
            selector="heat",
            rate=f,
            mode="both",
            other="adapted",
            control="heat",
            level=f,
            against="omit",
        )
        a, c, d = (float(r[k]) * 100 for k in ("f1", "lo_f1", "hi_f1"))
        data.append([label, *[f"{v:.2f}" for v in vals], f"{a:+.2f}  [{c:+.2f}, {d:+.2f}]"])
    y = b.table(y, [U - 422, 66, 61, 73, 60, 162], data, emph=(2, 5), height=25)
    y = b.note(
        y + 12,
        "Gain compares both transmissions with neither. Intervals use 10,000 paired resamples of the 48 articles. All six budgets use 1,024 development questions with a supplied source and rival.",
    )
    y = b.heading(y + 12, "How much arithmetic remained?")
    table = [["Budget", "Without padding", "With padding", "Correct source"]]
    for label, f in RATES:
        r = scores(f)
        table.append(
            [label, *[f"{100 * float(r[k]):.2f}%" for k in ("fraction", "padded_share", "source")]]
        )
    y = b.table(y, [U - 372, 134, 116, 122], table, emph=(2, 5), height=19.5)
    y = b.callout(
        y + 13,
        "An important distinction",
        "Seven sixteenths reached 88.44 against 89.20 for the original full reader. The observed loss was under a point, but the paired interval still allowed a loss of 2.03 points.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "poplar_summary.csv   /   poplar_paired.csv   /   Both arithmetic ratios use a matching full reader"
    )


def selector(b):
    y = b.section(
        "once_selector",
        TOPIC + "03",
        "Did the field choose better words?",
        "The two transmissions do not decide which words have to leave. We kept both messages and the same adapted reader, then changed the rule that determines who stays.",
    )
    y = b.heading(y, "A quarter of the passage budget")
    data = [["Rule", "Answer F1", "Source", "Gap to proposed rule"]]
    for label, key in (
        ("Predicted attention", "matched"),
        ("One depth for all", "uniform"),
        ("Raw influence", "raw"),
        ("Diffused influence", "heat"),
    ):
        r = scores(0.25, selector=key)
        fields = [f"{100 * float(r['f1']):.2f}", f"{100 * float(r['source']):.2f}%"]
        if key == "heat":
            gap = "Reference"
        else:
            p = row(
                "poplar_paired",
                stage="check",
                reader="adapted",
                selector="heat",
                rate=0.25,
                mode="both",
                other="adapted",
                control=key,
                level=0.25,
                against="both",
            )
            a, c, d = (float(p[k]) * 100 for k in ("f1", "lo_f1", "hi_f1"))
            gap = f"{a:.2f}  [{c:.2f}, {d:.2f}]"
        data.append([label, *fields, gap])
    y = b.table(y, [U - 312, 80, 74, 158], data, emph=(4,), height=27)
    y = b.note(
        y + 14,
        "Attention uses the same layer counts as influence. The one-depth variant updates each chosen word for all twelve layers. The raw forecast uses the same five output channels before smoothing.",
    )
    y = b.heading(y + 13, "One intervention at a time")
    y = b.par(
        y,
        "The difference between 82.77 and 86.91 includes a different training target for the selector. To isolate heat diffusion, compare raw and smoothed influence instead. Both use the same predicted endpoint scores, the same messages and the same allocation algorithm.",
    )
    y = b.par(
        y + 10,
        "With the messages, the estimated effect of smoothing was +0.94 points. Without them the earlier comparison gained only 0.38 and included zero. These are secondary tests on the same articles. The results can depend on what the reader does with an omitted word.",
    )
    y = b.callout(
        y + 12,
        "Where the original source still enters",
        "The forecast needs question and passage codes. The reader needs the tokens. Filtering helps choose what to compute, while the source addresses still carry the exact wording.",
    )
    b.stop(y)
    b.foot(
        "POPLAR.md   /   PINE.md   /   The influence target comes from a full model during training"
    )


def training(b):
    y = b.section(
        "once_training",
        TOPIC + "04",
        "Would training on whole phrases help?",
        "Instead of scoring only starts and ends, teach the reader to recognize complete valid phrases. Reward partial overlap with the gold interval and let the reader choose no answer.",
    )
    y = b.heading(y, "One extra pass through the same 74,546 pairs")
    data = [["Fraction", "Start", "Continue", "Phrase loss", "Source"]]
    for label, f in (*RATES, ("Full", 1.0)):
        v = [
            scores(f, "omit" if f == 1 else "both", r, "laurel", "full" if f == 1 else "heat")
            for r in ("adapted", "further", "legal")
        ]
        data.append(
            [
                label,
                *[f"{100 * float(t['f1']):.2f}" for t in v],
                f"{100 * float(v[-1]['source']):.2f}%",
            ]
        )
    y = b.table(y, [U - 377, 80, 97, 111, 89], data, emph=(2, 7), height=23)
    y = b.note(
        y + 12,
        "The middle three columns are answer F1. The source column is for the phrase loss. Training and control used identical positions and 2,332 optimizer steps. They took 492 and 471 seconds.",
    )
    y = b.heading(y + 11, "Both quarter-budget comparisons missed")
    y = b.par(
        y,
        "Against the starting point the change was -0.35 points, with an interval of -1.13 to +0.48. Against an extra pass with the earlier objective it was +0.12, with an interval of -0.04 to +0.33. Neither rules out zero.",
    )
    y = b.par(
        y + 8,
        "The utility reward can give weight to an answer the teacher missed. A model that shares endpoint scores across phrases cannot assign every phrase an independent probability. Overlap in positions can also disagree with overlap in human words.",
    )
    y = b.callout(
        y + 11,
        "Keep the original adapted weights for timing",
        "The new objective did not establish a gain. At seven sixteenths it lost 1.64 points against its own full reader, a stronger comparison than the original 89.20 baseline.",
        warm=True,
    )
    b.stop(y)
    b.foot("laurel_summary.csv   /   laurel_paired.csv   /   THEORY §§908 to 909")
