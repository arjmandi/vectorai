"""What the exhaustive sixteen-view intervention revealed on 464 questions."""

from .layout import (
    BOLD,
    INK,
    LINE,
    MONO,
    PALE,
    RUST,
    SANS,
    SKY,
    SLATE,
    TEAL,
    L,
    R,
    U,
    row,
)
from .screens import TOPIC


def score(value):
    return f"{100 * float(value):.2f}"


def changes(b):
    y = b.section(
        "reversals",
        TOPIC + "04",
        "More evidence can hurt an answer",
        "We handed Qwen3 4B the correct source locations for 464 questions from 19 books. A fresh call on every subset of the four passages gave 7,424 answers. A new passage often helped. Sometimes the same passage had opposite effects on the same question.",
        0,
    )
    y = b.heading(y, "Average F1 rose at every step")
    x = L + 54
    w = U - 94
    for j in range(5):
        d = row("cube_test_levels", size=j)
        t = y + j * 32
        b.label(L, t + 11, f"{j} shown", 9.15, SANS, INK)
        for k, field in enumerate(("mean", "best")):
            v = float(d[field])
            color = TEAL if not k else SKY
            right = x + v * w / 0.43
            b.box(x, t + 12 * k, w, 8, PALE)
            b.box(x, t + 12 * k, right - x, 8, color)
            b.label(right + 5, t + 7 + 12 * k, score(v), 8.6, MONO, color)
    y += 169
    for i, (tag, c) in enumerate(
        (("Mean over all choices", TEAL), ("Best per question with the answer key", SKY))
    ):
        x = L + 180 * i
        b.box(x, y - 7, 12, 7, c)
        b.label(x + 19, y, tag, 9.0, BOLD, c)
    y = b.note(
        y + 22,
        "Scores use normalized word overlap with a reference, on a 0 to 100 scale. The best choice in each row uses all observed scores. Finding one good answer this way is much easier than predicting which passages to show.",
    )
    y = b.heading(y + 12, "What changed when we added one passage?")
    y = b.par(
        y,
        "Of 14,848 additions, 5,558 improved F1, 5,849 left it unchanged and 3,441 reduced it. On question 3500026, adding D to BC raised the score from 40 to 100. Adding that same D to ABC cut the score from 100 to 44.44.",
    )
    y = b.table(
        y + 6,
        [U - 107, 107],
        [
            ["Question about the order of presentation", "Out of 464"],
            ["No addition ever lowered the score", "56"],
            ["Every order from the empty prompt forced a decline", "156"],
            ["Every order after a freely chosen first passage forced a decline", "44"],
            ["All four passages scored higher than every smaller set", "24"],
        ],
        emph=(3,),
        height=24,
        pt=9.4,
    )
    y = b.callout(
        y + 12,
        "What to preserve when zooming",
        "Keep earlier evidence visible. Evaluate the revised answer separately. An expanding set of true sources can still cause the model to omit an important name or give a different response.",
    )
    b.stop(y)
    b.foot(
        "evidence/CUBE.md   /   cube_test_levels.csv   /   cube_test_changes.csv   /   cube_test_questions.csv"
    )


def selection(b):
    y = b.section(
        "edge_policy",
        TOPIC + "05",
        "Can the field choose what to read?",
        "For each book in turn we learned from the other 18. One model predicted the grades directly. Another predicted how each grade would change after adding a passage. The gradient made the changes agree across paths. Most errors survived.",
        2,
    )
    y = b.heading(y, "Buying prompts at 60% of the full token allowance")
    tab = [["Decision", "F1", "Calls", "Input tokens", "Seconds"]]
    for tag, label, q in (
        ("All four, uncapped", "mask15", 0),
        ("Predict scores directly", "direct", 60),
        ("Integrate predicted changes", "field", 60),
        ("Buy a reply, then reconsider", "answer", 60),
        ("Select with the answer key", "oracle", 60),
    ):
        d = row("cube_test_plans", label=label, pct=q)
        tab.append(
            [
                tag,
                score(d["f1"]),
                f"{int(float(d['purchases'])):,}",
                f"{int(float(d['total_tokens'])):,}",
                f"{float(d['total_seconds']):,.1f}",
            ]
        )
    y = b.table(y, [U - 274, 55, 49, 93, 77], tab, height=24, pt=9.35, emph=(2, 3))
    y = b.note(
        y + 14,
        "We shared a budget across requests for each book. Every call shown counts against that budget. Times sum the actual model calls only. The reader already knew the four correct addresses.",
    )
    y = b.heading(y + 12, "Differences in F1 points at that allowance")
    x = L + 181
    w = R - x - 50

    def at(a):
        return x + w * (a + 6) / 7

    y += 7
    for i in (-6, -4, -2, 0, 1):
        b.line(at(i), y - 6, at(i), y + 90, SLATE if i == 0 else LINE, 1)
        b.label(at(i), y + 104, f"{i:+d}" if i else "0", 8.65, MONO, SLATE, "center")
    for j, (tag, name) in enumerate(
        (
            ("Field vs. direct scores", "field_minus_direct"),
            ("Field vs. fixed mixture", "field_minus_fixed"),
            ("Field vs. all four", "field_minus_full"),
            ("Ask again vs. field", "answer_minus_field"),
        )
    ):
        d = row("cube_test_effects", name=name)
        lo, mid, hi = (100 * float(d[k]) for k in ("adjusted_lower", "observed", "adjusted_upper"))
        t = y + 5 + 23 * j
        c = RUST if hi < 0 else SKY
        b.label(L, t + 3, tag, 9.4, SANS, INK)
        b.line(at(lo), t, at(hi), t, c, 2)
        b.dot(at(mid), t, 3.8, c)
        b.label(R, t + 3, f"{mid:+.2f}", 9.5, MONO, c, "right")
    y = b.note(
        y + 125,
        "Negative values favor the second method. Simultaneous 95% limits for four planned comparisons use 20,000 resamples of the 19 works, with predictions fixed. The mixture knows average test costs and scores in hindsight.",
    )
    y = b.callout(
        y + 10,
        "A 1.56× speed ratio at a cost in answer quality",
        "The field scored 3.32 points below all four. It failed the test for staying within one point. Projection removed only 0.063% of squared prediction error. A consistent field can still have the wrong signs.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "evidence/CUBE.md   /   cube_test_plans.csv   /   cube_test_effects.csv   /   cube_test_bound.csv"
    )


def sampling(b):
    y = b.section(
        "probe_gains",
        TOPIC + "06",
        "Moving one measurement mattered",
        "What if the gradients were perfect? We calculated them from the observed answers. On each question we supplied the empty score and asked a solver to reconstruct all fifteen other scores from local changes.",
        1,
    )
    y = b.heading(y, "A finer grid can leave exactly the same blind spot")
    tab = [["Exact measurements", "All recovered", "Mean error", "Bad choice"]]
    for label, design in (
        ("Midpoint", "d1"),
        ("Both endpoints", "d2"),
        ("Endpoints and center", "d3"),
        ("Four at equal exposure", "d4"),
        ("65,537 at equal exposure", "d65537"),
        ("Three plus one off the line", "turn"),
    ):
        d = row("probes_test_summary", design=design, width=0, rule="ls")
        tab.append([label, d["exact"], score(d["mae"]), d["harmful"]])
    y = b.table(y, [U - 257, 97, 81, 79], tab, height=24, pt=9.3, emph=(5, 6))
    y = b.note(
        y + 13,
        "The first and last counts are questions out of 464. A bad choice loses score against the true best option at any size. Mean error is absolute F1 points. We used the exact polynomial basis for the largest grid.",
    )
    y = b.par(
        y + 10,
        "At eight bits per number the five corner probes used 160 bits, incurring a loss on 10 questions. Sending the fifteen scores directly took 120 bits and lost on two. The probes identify the information in a field. Creating their exact values already required the graded answers.",
    )
    y = b.heading(y + 13, "Can we stop sending bits once the choice is certain?")
    y = b.par(
        y,
        "Return to the predicted changes at a budget of 60%. We can send all 32 changes or solve once and send 14 score differences. Both describe the same forecast for the legal choices. Requesting more bits just where a rival plan might win reproduced every decision.",
    )
    tab = [["Message for all questions", "Full bits", "Uniform", "Adaptive"]]
    for tag, key in (("Predicted changes", "field"), ("Solved differences", "direct")):
        a = row("cube_test_transfer", kind=key, adaptive=0)
        v = row("cube_test_transfer", kind=key, adaptive=1)

        def fmt(x):
            return f"{int(x):,}"

        tab.append([tag, fmt(a["full"]), fmt(a["total"]), fmt(v["total"])])
    y = b.table(y + 8, [U - 249, 83, 83, 83], tab, height=24, pt=9.4, emph=(2,))
    y = b.note(
        y + 13,
        "Uniform uses a common precision per book. Adaptive includes return messages and saved 20.46% on solved differences. The check took longer. If only one final decision matters, sending four bits per question takes just 1,856 bits.",
    )
    b.stop(y)
    b.foot(
        "evidence/PROBES.md   /   probes_test_summary.csv   /   cube_test_transfer.csv   /   THEORY.md §§485 to 488"
    )
