"""A short, standalone status report. Run from zoom with python -m reports.snapshot."""

from .layout import (
    BOLD,
    DARK,
    INK,
    MID,
    MONO,
    OUT,
    SANS,
    SER,
    SLATE,
    TEAL,
    Book,
    L,
    R,
    U,
    row,
    size,
)

TARGET = OUT.with_name("Vectorai-Checkpoint.pdf")


def start(b, key, title, lead):
    b.new(key, title, cover=True)
    b.label(L, 36, "VECTORAI", 10.1, BOLD, DARK, link="progress")
    b.label(L + 73, 36, "RESEARCH CHECKPOINT", 9.0, MONO, SLATE)
    if b.p > 2:
        b.label(R - 96, 36, "HOW IT WORKS", 9.0, MONO, TEAL, "right", link="design")
    b.label(R, 36, "18 DEC 2026", 9.0, MONO, TEAL, "right")
    b.line(L, 48, R, 48)
    b.label(L, 91, title, 26.0, SER, INK, limit=U)
    y = b.par(118, lead, pt=11.4, leading=16.7, color=MID)
    b.line(L, y + 3, R, y + 3)
    return y + 28


def end(b, sources, caption, dest):
    b.line(L, 778, R, 778)
    b.label(L, 795, "EVIDENCE", 8.25, MONO, SLATE)
    x = L + 55
    for name in sources:
        b.label(
            x,
            795,
            name,
            8.35,
            BOLD,
            TEAL,
            link=f"https://github.com/arjmandi/vectorai/blob/main/zoom/evidence/{name}.md",
        )
        x += size(name, BOLD, 8.35) + 18
    if b.p > 1:
        key, label = (
            ("progress", "Progress"),
            ("design", "The equation"),
            ("pages", "The first reader"),
            ("risk", "Resolution"),
            ("meaning", "Meaning"),
        )[b.p - 2]
        b.label(R - 58, 815, "Previous    /    " + label, 8.45, BOLD, TEAL, "right", link=key)
    b.label(L, 815, caption, 8.45, BOLD, TEAL, link=dest)
    b.label(R, 815, f"{b.p} / 6", 9.35, MONO, MID, "right")


def group(b, y, number, title, caption):
    b.label(L, y, number, 11.4, MONO, TEAL)
    b.label(L + 24, y, title, 13.3, BOLD, INK)
    b.label(R, y, caption, 8.45, MONO, SLATE, "right")
    return y + 23


def progress(b):
    y = start(
        b,
        "progress",
        "What changed in the latest tests?",
        "The reader found more answers on books and complete articles. A confidence ranking helped at equal work. Its twofold saving in expensive reads rarely survived changes in the questions. All three goals remain open.",
    )
    y = group(b, y, "01", "Semantic zoom", "60 BOOKS   /   1,800 QUESTIONS")
    y = b.par(
        y, "Each view keeps all earlier words. We score a highlighted answer by word overlap (F1)."
    )
    data = [["Word limit", "Full phrases", "Answer F1", "Best rival F1", "Exact answers"]]
    chosen = "transport_seven_balanced_dynamic_joint_nested"
    for width in (48, 112, 224):
        r = row("marigold_summary", name=chosen, width=width)
        t = row("marigold_paired", subject=chosen, metric="f1", against="combined", width=width)
        data.append(
            [
                str(width),
                f"{int(float(r['hit'])):,}",
                f"{float(t['mine']):.2f}",
                f"{float(t['rival']):.2f}",
                str(int(float(r["em"]))),
            ]
        )
    y = b.table(y - 5, [U - 405, 102, 91, 100, 112], data, height=21)
    y = b.par(
        y + 18,
        "Mean F1 rose from 25.57 to 33.56, up 7.99 [7.13, 8.53]. Direct controls reached 34.05, ahead by 0.49 [0.17, 1.02]. Repeating the question alone scored 37.87 with zero exact answers. Excluding question words left an uncertain gain of 1.16 [-0.06, +2.15] over the earlier options.",
        pt=10.05,
        leading=14.85,
    )
    y = group(b, y + 13, "02", "Cost of repeated inference", "3 COLLECTIONS   /   30,000 QUESTIONS")
    items = [["Reader", "Full reads each", "Total time", "Answer F1"]]
    for name, method in [
        ("All eight candidates", "eight"),
        ("Selective competitor", "selective"),
        ("Shared reading budget", "queue"),
    ]:
        d = row("queue_timed_summary", panel="pooled", method=method)
        items.append(
            [
                name,
                f"{float(d['reads']):.3f}",
                f"{float(d['total']):.2f} s",
                f"{100 * float(d['f1']):.2f}",
            ]
        )
    y = b.table(y - 6, [U - 285, 111, 88, 86], items, emph=(3,), height=21)
    y = b.par(
        y + 18,
        "The shared budget met all four one-point quality limits. To halve the fastest rival’s time, we have 83.40 seconds. After other work, 7.43 seconds buys 2,450 reads at the measured average price. Even perfect corrections need 4,558. We need better first answers or lower costs.",
        pt=10.05,
        leading=14.85,
    )
    y = group(b, y + 13, "03", "Adaptive computation", "2,048 QUESTIONS PER QUEUE")
    y = b.par(
        y,
        "At 1,535 calls on the second queue the selected rule scored 85.37 F1 against 81.67 for the best equal-work mixture. The primary scored 84.56 and missed the floor. Quality and twofold savings held together in only 80 of 10,000 resamples.",
        pt=10.05,
        leading=14.85,
    )
    y = b.callout(
        y + 6,
        "Why a later 1.67× result answers a different question",
        "That trial supplied two passages, including the correct one. The clock covered deciding which words to read and choosing the answer. Finding the passages and preparing their codes would add time.",
    )
    b.stop(y)
    end(
        b,
        ("MARIGOLD", "SALVIA", "QUEUE-LIVE", "RUE", "PANSY"),
        "Next page    /    The equation and the faster reader",
        "design",
    )


def design(b):
    y = start(
        b,
        "design",
        "What does the equation add?",
        "One field describes how a particular question reads a book. Another describes how information moves when we change the visibility of words. Exact quotations still require the source text and its addresses.",
    )
    y = group(b, y, "01", "From the book to a field", "REPRESENTATION")
    y = b.par(
        y,
        "A question gives a direction for reading the stored keys. Attention weights describe which words receive emphasis. Their values carry the content. Two passages can have identical weights and different values, so the weights alone cannot recover the words.",
    )
    y = b.par(
        y + 4,
        "On two novels, we compressed one simulated global layer of keys and values by 34.8× and 46.7×. The learned field had 2.89% and 2.38% relative response error. Both storage ratios exclude the text and the rest of the model.",
    )
    y = group(b, y + 10, "02", "What can finer resolution recover?", "GUARANTEE")
    y = b.par(
        y,
        "Fix the selected passage and the derivatives of a particular attention response. Suppose each head keeps at least 0.01% of its attention outside the passage. Then 17 well-placed samples suffice to estimate the response at every later visibility within one millionth of its allowed scale. Sixteen cannot guarantee this accuracy.",
    )
    y = b.par(
        y + 4,
        "For 1,532 of 1,800 questions, interpolation got the direction of at least one change in relevance wrong. Measuring more points changed complete phrase coverage by just -0.15 points [-0.41, +0.09]. A finer grid did little to improve the choice of evidence.",
    )
    y = group(b, y + 11, "03", "Can the reader spend less?", "1,024 SUPPLIED PAIRS")
    y = b.par(
        y,
        "At a quarter of passage work, forecasting word influence raised F1 from 81.82 to 85.52, a gain of 3.70 points [2.44, 5.09]. Letting each departing word send its current key and value once lifted F1 to 86.91, up 1.39 [0.51, 2.32]. Both intervals use paired article resampling. The timed trial below allowed more words.",
    )
    data = [["Timed implementation", "Time", "Answer F1", "Right passage"]]
    for name, k in (
        ("Original, full", "original"),
        ("Adapted, full", "adapted"),
        ("Filter and regroup twice", "sort"),
    ):
        v = row("hemlock_summary", mode=k, stage="check")
        data.append(
            [
                name,
                f"{float(v['seconds']):.2f} s",
                f"{100 * float(v['f1']):.2f}",
                f"{float(v['source']):.2%}",
            ]
        )
    y = b.table(y + 1, [U - 267, 77, 85, 105], data, emph=(3,), height=21)
    y = b.callout(
        y + 13,
        "Why the measured speedup stopped at 1.67×",
        "Reading alone took 3.76 seconds. The target for the entire step was 3.47. Regrouping changed one delivered answer. F1 was 0.77 points below the original and 1.42 below the adapted full reader using unrounded scores.",
        warm=True,
    )
    b.stop(y)
    end(
        b,
        ("JASMINE", "TULIP", "PINE", "POPLAR", "HEMLOCK"),
        "Next page    /    Human answers on complete articles",
        "pages",
    )


def pages(b):
    y = start(
        b,
        "pages",
        "Does more evidence help us answer?",
        "On 7,830 Natural Questions requests with full articles, the original reader revealed 508 more complete answers at the widest level. It identified just 22 more exact answer positions.",
    )
    y = group(b, y, "01", "What the reader could see", "3,340 LITERAL TARGETS")
    b.box(L, y - 2, 10, 9, TEAL)
    b.label(L + 16, y + 6, "Correctly identified", 9.25, SANS, MID)
    b.box(L + 142, y - 2, 10, 9, "#81B9AB")
    b.label(L + 158, y + 6, "Also visible, missed by the reader", 9.25, SANS, MID)
    b.label(R, y + 6, "Exact / visible", 8.6, MONO, SLATE, "right")
    table = [["Words", "Nested view", "Best direct", "Gap and 95% limits", "Visible F1"]]
    for j, w in enumerate((48, 112, 224)):
        d = row("fennel_eval_screens", part="eval", width=w, primary=1)
        p = row("fennel_eval_paired", part="eval", metric="text", against="direct", width=w)
        a, c, g = (int(d[k]) for k in ("exact", "text", "text_gold"))
        r = y + 30 + j * 29
        x = L + 73
        bar = U - 181
        b.label(L, r + 4, f"{w} words", 9.55, BOLD, INK)
        b.box(x, r - 7, bar, 13, "#EDF1ED")
        b.box(x, r - 7, bar * c / g, 13, "#81B9AB")
        b.box(x, r - 7, bar * a / g, 13, TEAL)
        b.label(R, r + 3.3, f"{a:,} / {c:,}", 10.5, MONO, INK, "right")
        table.append(
            [
                str(w),
                f"{float(p['mine']):.2f}%",
                f"{float(p['rival']):.2f}%",
                f"{float(p['delta']):+.2f} [{float(p['lo']):+.2f}, {float(p['hi']):+.2f}]",
                f"{float(d['f1']):.2f}",
            ]
        )
    y = b.par(
        y + 116,
        "All earlier words stayed on screen. Every excerpt preserved the source positions and every touched sentence marked by the wider cue list. Those checks cannot prove that the interpretation preserved a negation.",
        pt=10.05,
        leading=14.85,
    )
    y = group(b, y + 12, "02", "What the strongest direct placements found", "ALL 7,830 QUESTIONS")
    y = b.table(y - 6, [U - 446, 96, 79, 177, 94], table, height=21, pt=9.1)
    y = b.par(
        y + 19,
        "Percentages count complete literal answers per request. Visible F1 scores exact answers and supported verdicts. All questions stay in the test.",
        pt=10.05,
        leading=14.85,
    )
    y = b.par(
        y + 3,
        "Across the three widths, linked excerpts beat a continuous window by 5.21 points [4.65, 5.72]. They trailed the strongest direct choices by 1.69 points. Even with the same guard and nesting, direct choices led by 0.17 [0.07, 0.35].",
        pt=10.05,
        leading=14.85,
    )
    y = group(b, y + 11, "03", "Why a wider view cannot always fix a mistake", "THREE EXCERPTS")
    y = b.par(
        y,
        "At 224 words the independent placement found 208 answers missed by its nested twin. In 171 of those cases, keeping the previous words made the answer impossible to fit. The nested view also found 53 answers the independent view missed.",
        pt=10.05,
        leading=14.85,
    )
    y = b.callout(
        y + 5,
        "Where we still need independent evidence",
        "Of 3,340 literal targets, 3,253 questions occurred in earlier MRQA development work. Only 87 of the 3,653 other requests have literal targets. The largest screen showed 17 of those.",
        warm=True,
    )
    b.stop(y)
    end(
        b,
        ("CARAWAY", "FENNEL", "ANISE-LIMITS", "BLUEBELL"),
        "Next page    /    The effect of higher resolution",
        "risk",
    )


def resolution(b):
    y = start(
        b,
        "risk",
        "Where does finer resolution help?",
        "A trained reader found more exact answers. Asking the field to retain more possible locations also helped, until the extra options rarely changed what fit on screen.",
    )
    y = group(b, y, "01", "A better reader changes the starting point", "7,830 QUESTIONS")
    y = b.par(
        y,
        "Training first lifted short-answer F1 from 26.59 to 34.87. Training with competing passages raised it again to 41.70, a gain of 6.82 [5.43, 8.22]. A direct single update reached 41.74. The resolution study below used the earlier reader.",
        pt=10.4,
        leading=15.4,
    )
    y = group(b, y + 16, "02", "Keep the word limits fixed", "COMPLETE ANSWERS IN VIEW")
    y = b.par(
        y,
        "Each proposed answer can contain several separated pieces. For the same trained reader and field, raise the maximum number of proposals. Keep all earlier words, all promised passages and the same three-excerpt limit.",
        pt=10.4,
        leading=15.4,
    )
    widths = (48, 112, 224)
    table = [["What the planner could use", "48 words", "112 words", "224 words"]]
    for cap in (24, 256, 768):
        values = [
            row("pepper_eval_screens", part="eval", name=f"warm_solve_all_{cap}_horizon", width=w)
            for w in widths
        ]
        table.append([f"At most {cap} proposals", *[f"{int(float(d['text'])):,}" for d in values]])
    for tag, label in (
        ("protected", "Best direct, same promises"),
        ("direct", "Best direct, all options"),
        ("physical", "If we knew the answer"),
    ):
        values = [
            row(
                "pepper_eval_paired",
                part="eval",
                metric="text",
                design="primary",
                against=tag,
                width=w,
            )
            for w in widths
        ]
        table.append(
            [label, *[f"{round(float(t['rival']) * int(t['n']) / 100):,}" for t in values]]
        )
    y = b.table(y + 2, [U - 260, 86, 86, 88], table, emph=(2,), height=21.5)
    y = b.par(
        y + 20,
        "Going from 24 to 256 added 11, 16 and 12 answers. Going from 256 to 768 added zero, zero and two. The last row uses human labels to find the best legal positions. It measures room for improvement and cannot be served.",
        pt=10.15,
        leading=15,
    )
    y = group(b, y + 16, "03", "Which effect belongs to the field?", "10,000 PAIRED DRAWS")
    y = b.par(
        y,
        "At 256 proposals, solving the equation to convergence improved on a single update by 0.18 points [0.05, 0.31] across widths. Compared with 91 direct controls keeping exactly the same promises, it lost 0.37 points [0.22, 0.59]. With all 930 direct options the gap grew to 2.07 points [1.80, 2.43].",
        pt=10.35,
        leading=15.35,
    )
    y = b.callout(
        y + 9,
        "Why ordering matters",
        "An early guess can occupy the space needed by a correct answer. The planner checks exactly which promises can fit together. That proof leaves open whether the reader put the right guess first.",
        warm=True,
    )
    b.stop(y)
    end(
        b,
        ("BORAGE", "TARRAGON", "ALMOND", "BASIL", "PEPPER"),
        "Next page    /    Preserving meaning",
        "meaning",
    )


def meaning(b):
    y = start(
        b,
        "meaning",
        "Did the reader keep the meaning?",
        "Keeping every earlier word protects the quotation. It still leaves a harder test. If someone changes the scope of a negation, does the answer change for the right reason?",
    )
    y = group(b, y, "01", "Compare related edits during training", "7,240 HUMAN QUESTIONS")
    y = b.par(
        y,
        "Each question appears in isolation. During training we reward getting every version of a group right. The reader combines several predictions, including its answer before seeing a passage. Ordinary alternatives receive the same information.",
        pt=10.4,
        leading=15.4,
    )
    y = group(b, y + 14, "02", "Every available version must be correct", "2,057 GROUPS")
    table = [["View", "Joint", "Prior best", "New best", "Joint minus new, 95%"]]
    for width in (48, 112, 224, "through"):
        metric = "available" if width != "through" else "available_through"
        a = row("lavender_paired", target="joint", against="combined", metric=metric, width=width)
        r = row("lavender_paired", target="joint", against="previous", metric=metric, width=width)
        table.append(
            [
                f"{width} words" if width != "through" else "All three",
                str(round(float(a["mine"]) * int(a["n"]) / 100)),
                str(round(float(r["rival"]) * int(a["n"]) / 100)),
                str(round(float(a["rival"]) * int(a["n"]) / 100)),
                f"{float(a['delta']):+.2f} [{float(a['lo']):+.2f}, {float(a['hi']):+.2f}]",
            ]
        )
    y = b.table(y - 5, [U - 395, 60, 78, 80, 177], table, emph=(4,), height=22, pt=9.4)
    y = b.par(
        y + 18,
        "The joint reader beat all 462 earlier choices at each width. Adding 108 ordinary alternatives reversed the lead. The last column shows percentage points from 10,000 paired passage draws. Each draw reselects the strongest rival.",
        pt=10.05,
        leading=14.85,
    )
    y = group(b, y + 14, "03", "When should an answer change?", "FULL PASSAGE VISIBLE")
    table = [["Scope edit", "Pairs", "Changed", "Both correct", "Net correct pairs"]]
    for required, title in [(1, "Must change"), (0, "Must stay")]:
        a, r = [
            row("lavender_changes", width=224, target=m, edit="scope", should_change=required)
            for m in ("direct", "joint")
        ]
        table.append(
            [
                title,
                f"{int(a['n']):,}",
                a["changed"] + " → " + r["changed"],
                a["correct"] + " → " + r["correct"],
                f"{int(r['correct']) - int(a['correct']):+d}",
            ]
        )
    y = b.table(y - 5, [U - 373, 59, 94, 105, 115], table, height=22, pt=9.4)
    y = b.par(
        y + 18,
        "Arrows compare ordinary and joint rules chosen on development passages. With all words visible, the joint rule missed 734 of 1,107 required changes. Ten additional changes gave just one more fully correct pair.",
        pt=10.15,
        leading=15.05,
    )
    y = b.callout(
        y + 8,
        "Is the missing information on the screen?",
        "At 48 words, 333 groups required different answers to identical visible questions and text. A new selector cut that number to 271. At 224 no such conflict remained, yet errors persisted.",
        warm=True,
    )
    b.stop(y)
    end(
        b,
        ("MYRTLE", "DAISY", "LAVENDER", "THISTLE", "CATNIP"),
        "Next page    /    Spending fewer reads",
        "adapt",
    )


def adaptation(b):
    y = start(
        b,
        "adapt",
        "Who needs an extra read?",
        "At 1,535 calls on each of two queues, a conventional ranking met all four one-point averages. The advantage at equal work held up. The twofold price advantage proved fragile.",
    )
    y = group(b, y, "01", "What counts as a call?", "2,048 QUESTIONS PER QUEUE")
    y = b.par(
        y,
        "A compact reader proposes words from eight retrieved passages. A confidence estimate decides who may need help first. Each passage read by the larger model costs one call, even if the answer is discarded. Every earlier step still takes time.",
        pt=10.4,
        leading=15.4,
    )
    y = group(b, y + 14, "02", "Compare at the same mean work", "131,316 FIXED OPTIONS")
    table = [["Queue and calls", "Adaptive", "Best mixture", "Gain and 95% limits"]]
    for s, name in (("tune", "First"), ("check", "Second")):
        for role in ("tolerant_overall_1472", "tolerant_overall_1535"):
            t = row("pansy_" + s + "_paired", role=role, against="mixture", metric="f1")
            table.append(
                [
                    f"{name}, {round(float(t['bill']) * 2048):,}",
                    f"{float(t['mine']):.2f}",
                    f"{float(t['rival']):.2f}",
                    f"{float(t['delta']):+.2f} [{float(t['lo']):+.2f}, {float(t['hi']):+.2f}]",
                ]
            )
    y = b.table(y - 5, [U - 336, 81, 98, 157], table, emph=(4,), height=21.5, pt=9.4)
    y = b.par(
        y + 18,
        "We selected the rule on the first queue. Each of 10,000 paired article draws reassigns calls and reselects the best mixture of fixed depths. At 1,535 calls the F1 gain was positive in every draw on both queues.",
        pt=10.1,
        leading=14.9,
    )
    y = group(b, y + 12, "03", "Match the quality of eight reads", "SECOND QUEUE")
    table = [["Paid calls", "All", "Right source", "Low search", "Low locator"]]
    for name, k in (
        ("1,472", "tolerant_overall_1472"),
        ("1,535", "tolerant_overall_1535"),
        ("16,384", "reference"),
    ):
        v = (
            row("mango_check_summary", role=k)
            if k == "reference"
            else row("pansy_check_scores", role=k, allocation="reader")
        )
        table.append(
            [name, *[f"{100 * float(v[j]):.2f}" for j in ("f1", "source", "late", "hard")]]
        )
    y = b.table(y - 5, [U - 333, 61, 97, 88, 87], table, emph=(2,), height=21.5, pt=9.4)
    y = b.par(
        y + 18,
        "Right source is a percentage. Other columns show F1. The last two cover 77 and 27 questions whose correct passage initially ranked fourth or lower. At 1,535 calls the low-locator gap was -0.39 points [-19.68, +15.92].",
        pt=10.05,
        leading=14.85,
    )
    y = b.callout(
        y + 6,
        "Does the twofold comparison survive repricing?",
        "At 1,535 calls the cheapest qualifying fixed mixture cost 2.001× as much. On the second queue 3,284 resamples met all four quality floors and 3,620 halved the competing price. Only 80 did both. This measures calls. Service time remains open.",
        warm=True,
    )
    b.stop(y)
    end(
        b,
        ("MANGO", "MINT", "NECTARINE", "PANSY", "SUNDEW", "QUEUE-LIVE"),
        "Return    /    The three goals",
        "progress",
    )


def main():
    b = Book(TARGET)
    b.c.setTitle("Vectorai | What changed in the latest tests?")
    progress(b)
    design(b)
    pages(b)
    resolution(b)
    meaning(b)
    adaptation(b)
    b.finish()


if __name__ == "__main__":
    main()
