"""What happened after the view was sent to an answer model?"""

from .layout import BOLD, DARK, MONO, RUST, TEAL, L, R, U, row

TOPIC = "R   /   The reader's answer      "


def expansion(b):
    y = b.section(
        "expansion",
        TOPIC + "02",
        "More evidence can also distract",
        "We kept 1,366 other questions on the same 19 books for a larger test. A local four-bit Qwen3 4B model answered from the passages it received. What happened when the view expanded from 256 to 1,536 words?",
        0,
    )
    y = b.heading(y, "Three groups we can identify after the answers arrive")
    tab = [["Source paragraphs", "Questions", "Short F1", "Long F1", "Gained", "Lost"]]
    groups = []
    for k, label in (
        ("already", "All present at 256"),
        ("recovered", "Last source appeared"),
        ("incomplete", "Still incomplete"),
        ("all", "All questions"),
    ):
        v = row("finish_test_all_groups", model="long", reference="short", group=k)
        groups.append((label, float(v["change"]) * 100))
        tab.append(
            [
                label,
                f"{int(v['n']):,}",
                *(f"{100 * float(v[j]):.2f}" for j in ("reference_f1", "model_f1")),
                v["raised"],
                v["lowered"],
            ]
        )
    y = b.table(y, [U - 330, 75, 68, 67, 65, 55], tab, height=25, emph=(2,))
    y = b.note(
        y + 14,
        "Gained and Lost count changes in normalized answer overlap. The answer key identifies the groups after grading. The model was never told whether the screen contained every marked source.",
    )
    y = b.heading(y + 18, "Change in answer F1, points")
    axis = L + 277
    b.line(axis, y - 2, axis, y + 102)
    for label, v in groups:
        color = RUST if v < 0 else TEAL
        b.label(L, y + 12, label, 9.1, limit=136)
        x = axis + v * 27
        b.box(min(x, axis), y + 1, abs(x - axis), 14, color)
        b.label(R, y + 12, f"{v:+.2f}", 9.8, MONO, color, "right")
        y += 26
    y = b.note(
        y + 12,
        "Differences use unrounded scores. Across all questions the adjusted interval is -1.55 to +2.93 points. The effect for a particular reader or topic can be different.",
    )
    y = b.callout(
        y + 13,
        "Even within the promising group, 52 answers deteriorated",
        "Finding the last passage is a useful target for deciding when to expand. It cannot certify what the generator will do with the extra context. A short answer can also score well without all the supporting paragraphs.",
        warm=True,
    )
    b.stop(y)
    b.foot("evidence/FINISH.md   /   finish_test_all_groups.csv   /   finish_test_all_primary.csv")


def compression(b):
    y = b.section(
        "screen_cost",
        TOPIC + "03",
        "What can we cut at 256 words?",
        "The field selects a contiguous range of sentences from each chosen paragraph. It gives credit to individual excerpts and to combinations of details. We also tried its exact optimum, a version with only additive credit and the published LEAN sentence filter.",
        1,
    )
    y = b.heading(y, "One answer model, ten ways to supply the evidence")
    tab = [["View", "Words", "Tokens", "F1", "Intact", "Touched", "Ready"]]
    for k, label in (
        ("short", "Short, intact"),
        ("middle", "Middle, intact"),
        ("long", "Long, intact"),
        ("lean", "LEAN-base"),
        ("rank", "LEAN by score"),
        ("linear", "Tuned additive"),
        ("field", "Field"),
        ("match", "Matched additive"),
        ("first", "Initial solution"),
        ("optimal", "Exact optimum"),
    ):
        v = row("finish_test_all_summary", method=k, group="all")
        tab.append(
            [
                label,
                *(f"{float(v[j]):,.0f}" for j in ("words", "tokens")),
                f"{100 * float(v['f1']):.2f}",
                *(f"{float(v[j]):.2%}" for j in ("complete", "any_all")),
                f"{float(v['warm']):.2f} s",
            ]
        )
    y = b.table(y, [U - 366, 53, 58, 50, 67, 72, 66], tab, emph=(7, 8), height=22, pt=9.15)
    y = b.note(
        y + 14,
        "Intact requires all marked paragraphs in full. Touched requires a word from each. Tokens include instructions and addresses. Ready is the sum of measured time components with the book prepared. The 13,660 scored combinations required 9,830 model calls. We reused identical inputs in the secondary comparisons.",
    )
    y = b.two(
        y + 18,
        (
            "The strongest matched comparison",
            "The field beat the released LEAN filter by 6.44 F1 points on these questions. Removing the field's nonlinear terms gave a change of only 0.02 in favor of the additive model. Its wording and retrieval inputs were otherwise matched.",
        ),
        (
            "The cost of intact support",
            "The field used about a quarter of the long view's ready time. It lost 16.76 points of intact evidence. No cheaper policy tested preserved both answer F1 and intact evidence to within one point of the long view.",
        ),
    )
    y = b.par(
        y + 12,
        "An integer check certified all 2,732 optimization problems. At 256 words, exact optimization changed 139 screens. F1 improved on 31 of those questions and fell on 35.",
    )
    b.stop(y)
    b.foot(
        "evidence/FINISH.md   /   finish_test_all_summary.csv   /   finish_proof_test.csv   /   FINISH-RATES.md"
    )


def last_source(b):
    y = b.section(
        "last_source",
        TOPIC + "04",
        "Who should see the longer view?",
        "Before generating an answer, estimate the chance that another passage supplies the last missing source. Give each block of requests enough tokens for all the middle views. Spend less on some questions and more on others.",
        2,
    )
    y = b.heading(y, "One call for each of 1,366 questions")
    bars = [("Short", 654, DARK), ("Middle", 545, TEAL), ("Long", 167, RUST)]
    x = L
    for _name, n, color in bars:
        width = U * n / 1366
        b.box(x, y, width - 1.5, 23, color)
        x += width
    for i, (name, n, color) in enumerate(bars):
        b.label(L + i * 172, y + 41, f"{name}     {n} calls", 9.6, BOLD, color, limit=148)
    y = b.note(
        y + 62,
        "The policy spent 1,138,088 of 1,142,977 available tokens. It obtained 104 of 211 newly possible completions. The uncertainty estimate placed 48 opportunities in its top quarter. The last-source forecast placed 102 there.",
    )
    y = b.heading(y + 16, "What an adaptive purchase gained at this cost")
    tab = [["Rule", "Mean tokens", "Complete", "F1"]]
    for key, label in (
        ("last", "Last missing source"),
        ("share", "Fraction gained"),
        ("uncertain", "Uncertainty"),
        ("native_joint_middle", "Five alternatives including excerpts"),
    ):
        v = row("finish_test_all_summary", method=key, group="all")
        tab.append(
            [
                label,
                f"{float(v['tokens']):.0f}",
                f"{float(v['complete']):.2%}",
                f"{float(v['f1']) * 100:.2f}",
            ]
        )
    mix = [
        row("finish_test_all_primary", model="last", reference="intact_mix", metric=key)
        for key in ("complete", "f1")
    ]
    tab.append(
        [
            "Best fixed mixture, intact only",
            f"{float(mix[0]['budget']):.0f}",
            f"{float(mix[0]['b']):.2%}",
            f"{float(mix[1]['b']) * 100:.2f}",
        ]
    )
    y = b.table(y, [U - 231, 87, 83, 61], tab, height=23, emph=(1, 5), pt=9.25)
    y = b.note(
        y + 14,
        "The last row mixes fixed sizes independently of the question. It gets hindsight for each metric at the first row's mean input cost. Each of 20,000 paired book resamples recomputes its best mixture.",
    )
    y = b.callout(
        y + 12,
        "A reliable gain in completion, an open question about answers",
        "Against fixed mixing the last-source policy gained 1.96 points of complete evidence. The adjusted interval was +0.63 to +3.42. Its answer gain of 0.73 points had an interval of -0.49 to +1.56. Choosing among five views did not clearly beat a stronger fixed alternative with access to the excerpts.",
    )
    b.label(
        L,
        y + 24,
        "The full protocol     >",
        9.2,
        BOLD,
        TEAL,
        link="https://github.com/arjmandi/vectorai/blob/main/zoom/FINISH-ISSUE.md",
    )
    b.label(
        L + 235,
        y + 24,
        "LEAN paper     >",
        9.2,
        BOLD,
        TEAL,
        link="https://arxiv.org/abs/2612.03679",
    )
    b.stop(y + 25)
    b.foot("evidence/FINISH.md   /   finish_test_all_choice.csv   /   finish_test_all_primary.csv")
