"""What makes a set of quotations complete enough to check a statement?"""

from .layout import (
    BOLD,
    INK,
    MONO,
    PALE,
    RUST,
    SKY,
    SLATE,
    TEAL,
    L,
    R,
    U,
    row,
)


def separate(b):
    y = b.section(
        "separate",
        "C   /   Checking a document      01",
        "The cost of deciding too early",
        "A short quotation may omit the phrase that changes the answer. Does it help to model which other sentences must accompany it?",
        0,
    )
    y = b.heading(y, "One expandable answer per statement")
    y = b.par(
        y,
        "ContractNLI supplies 17 fixed statements per document. A reader predicts support, contradiction or silence. The test has 123 documents. Among 2,091 decisions, 1,188 have evidence. For these, require a correct verdict and every marked span in the displayed text. The model reads the whole source before choosing excerpts.",
    )
    y = b.par(
        y + 3,
        "Keep each span's predicted chance of being needed fixed. The chain lets one mark raise the chance of a mark on the next span. The independent alternative ignores that link. With a short view chosen first, later choices must keep the original words. Choosing the largest view first also preserves nesting.",
    )
    y = b.heading(y + 14, "Correct verdict with complete evidence, in percent")
    data = [["Planner", "48 words", "112", "224", "Mean"]]
    for key, label in [
        ("chain", "Short first, linked"),
        ("independent", "Short first, independent"),
        ("independent_reverse", "Broad first, independent"),
        ("chain_reverse", "Broad first, linked"),
        ("chain_single", "Reselect freely, linked"),
    ]:
        data.append(
            [label]
            + [
                f"{100 * float(row('clause_view_shared_test', rule=key, axis='word', group='mentioned', level=i)['joint']):.2f}"
                for i in [48, 112, 224, "mean"]
            ]
        )
    y = b.table(y - 2, [U - 287, 85, 66, 66, 70], data, emph=(1, 3), height=24)
    y = b.note(
        y + 15,
        "Primary differences for the short-first chain in points, with adjusted intervals. Versus independent with the same order, -0.45 [-0.87, -0.08]. Versus the selected direct planner, -5.25 [-6.41, -4.10]. The final row allows earlier passages to disappear.",
    )
    y = b.callout(
        y + 6,
        "Plan from the longer explanation",
        "The primary design failed. Committing to individual short excerpts can leave too little room for a later group. A separate joint optimization of all three levels reached 56.59%. A simpler large-first planner nearly matched it with independent spans.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "CLAUSES-CHOICE.md   /   clause_view_shared_test.csv   /   clause_joint_shared_test_word.csv"
    )


def mesh(b):
    y = b.section(
        "mesh",
        "C   /   Checking a document      02",
        "How many arrows are enough?",
        "Hold the words, document scores and three word limits still. Change only how finely we solve the equation. We can check this experiment against an exact answer.",
        0,
    )
    y = b.heading(y, "A gradient flow for a missing piece")
    y = b.par(
        y,
        "Let m be the chance the previous span was required, given that we have missed nothing. Let p and q be the next span's probabilities after an unmarked or marked span. Put d = q - p. When 0 < d < 1, this equation has the following exact update over one span.",
    )
    b.box(L, y + 1, U, 57, PALE)
    b.label(L + 15, y + 23, "dm/dt = -log(d) [p / (1 - d) - m]", 12, MONO, TEAL)
    b.label(L + 15, y + 44, "m(1) = p + d m(0)", 11.6, MONO, INK)
    b.label(R - 13, y + 44, "When d = 0, reset to p.", 9.1, BOLD, SKY, "right")
    y = b.par(
        y + 79,
        "When omitting the span, multiply the chance of success by 1 - m(1), then reset m to zero. A displayed span keeps m(1). This gives a probability for a whole set of quotations. Here we reselect separately at each cap.",
    )
    data = [["Steps per span", "Views changed", "Largest loss", "Correct + complete"]]
    for i in [1, 4, 16, 64, 256, 4096, 1048576, 0]:
        r = row("clause_mesh_shared_test", level="all", policy="fresh", steps=i)
        data.append(
            [
                f"{i:,}" if i else "Exact",
                f"{int(r['different']):,}",
                f"{float(r['max_regret']):.5f}",
                f"{100 * float(r['joint']):.2f}%",
            ]
        )
    y = b.table(y + 4, [U - 353, 109, 102, 142], data, emph=(8,), height=21.5)
    y = b.note(
        y + 15,
        "Out of 6,273 views. Loss measures the drop in modeled completion probability. The last column uses human marks on mentioned cases. The discrete update was evaluated algebraically, even at 4,294,967,296 steps. We did not draw hundreds of trillions of cells.",
    )
    y = b.par(
        y + 8,
        "Adaptive refinement certified at most 0.001 loss on all three views for every decision. It took 9.80 seconds. Solving the exact law directly took about 0.25 seconds. The grid was useful for diagnosis. We would deploy the exact update.",
    )
    b.stop(y)
    b.foot("CLAUSES-MESH.md   /   clause_mesh_shared_test.csv   /   Theory 213-216")


def anchor(b):
    y = b.section(
        "anchor",
        "C   /   Checking a document      03",
        "A slider with a million positions",
        "Imagine putting a price on each word, then lowering that price continuously. We want every change of the optimal display. We can omit long stretches of the computation.",
        0,
    )
    y = b.heading(y, "Use what is missing")
    y = b.par(
        y,
        "If a display succeeds, each hidden position must be unmarked. In a chain, that gives an exact restart point. A path through these hidden positions describes the log probability of success. With positive dependence, the path can be found with a linear scan for one log price. Repeating on unresolved intervals yields a schedule of arrivals.",
    )
    y = b.par(
        y + 3,
        "On 2,091 actual decisions the compiled probability schedule agreed at all 164,265 recorded changes. Its largest measured loss was below two parts in a quadrillion. Compilation plus the probability schedule took 0.10 seconds against 20.82 to solve all word limits. A direct solver for just the smallest cap took 0.10 seconds too.",
    )
    y = b.heading(y + 14, "What changes at 1,048,576 positions?")
    data = [["Synthetic law", "Log views", "Probability views", "MB", "Seconds"]]
    for k, label in [
        ("block", "Blocks"),
        ("iid", "Independent"),
        ("correlated", "Correlated"),
        ("rare", "Rare events"),
        ("fall", "Falling rates"),
    ]:
        t = row("anchor_scale", n=1048576, style=k)
        data.append(
            [
                label,
                f"{int(t['log_knots']):,}",
                f"{int(t['prob_knots']):,}",
                f"{int(t['prob_bytes']) / 1e6:.2f}",
                f"{float(t['compile_s']):.3f}",
            ]
        )
    y = b.table(y - 2, [U - 350, 92, 123, 61, 74], data, emph=(4,), height=24)
    y = b.note(
        y + 15,
        "Counts include the extremes. MB measures only the probability schedule. The 33,006,986 words, their locations and learned inputs cost extra. A dense byte per position per word limit would take 34.6 TB. We calculated that size. We never allocated such an array.",
    )
    y = b.callout(
        y + 6,
        "A price can skip a perfectly feasible excerpt",
        "The probability slider left 22.08% of the three requested views blank on mentioned cases. Using log probability cut that to 10.30%. Both objectives rank displays the same under a hard word limit. They put a very different price on a partial answer.",
    )
    b.stop(y)
    b.foot(
        "ANCHORS.md   /   anchor_scale.csv   /   anchor_shared_test_work.csv   /   Theory 223-227"
    )


def million(b):
    y = b.section(
        "million",
        "C   /   Checking a document      04",
        "Why a perfect slider can go blank",
        "In a deliberately dense example, 17 topics can each require evidence at any of 1,048,576 positions. The first implementation appeared to find almost no useful detail.",
        0,
    )
    y = b.two(
        y,
        (
            "A failure of arithmetic",
            "A direct calculation saw only 2,822 positive increments in one order. Accumulating logarithms recovered all 1,048,576. The missing increments had fallen below machine precision.",
        ),
        (
            "A property of the question",
            "Even an optimal half has less than one chance in 2 to the power 30,069 of being complete. At a linear price the strict requirement selects either nothing or everything.",
        ),
    )
    y = b.heading(y + 18, "Credit partial evidence separately")
    y = b.par(
        y,
        "Combine the expected fraction of required positions shown with the chance of showing all of them. Vary the weight on completeness. Count intermediate displays that can win for some per-position price. These are certified counts over all subsets of this example.",
    )
    start = y + 17
    b.label(L, start, "Weight", 9.1, BOLD, SLATE)
    b.label(L + 95, start, "Last intermediate view, as a share of all positions", 9.1, BOLD, SLATE)
    b.label(R, start, "Views", 9.1, BOLD, SLATE, "right")
    x0 = L + 95
    w = U - 200
    for i, a in enumerate(["0", "0.01", "0.05", "0.10", "0.15", "0.20", "0.25", "0.30", "0.34"]):
        z = row("sheet_weights", alpha=a)
        n = int(z["min_views"])
        assert n == int(z["max_views"]) and int(z["proved"])
        yt = start + 24 + i * 22
        b.label(L, yt, f"{100 * float(a):g}%", 9.5, MONO, INK)
        b.box(x0, yt - 8.5, w, 9.1, PALE)
        x = w * int(z["last"]) / 1048576
        if n:
            b.box(x0, yt - 8.5, x, 9.1, TEAL)
            b.dot(x0 + x, yt - 4, 2.4, TEAL)
        b.label(R, yt, f"{n:,}", 9.5, MONO, TEAL if n else RUST, "right")
    y = b.note(
        yt + 20,
        "A dot marks the end of the last intermediate view, including when it occupies less than one printed pixel. Near 33.0097% weight the last single-position view disappears.",
    )
    y = b.callout(
        y + 4,
        "Give the reader two signals",
        "Offer a useful overview with a separate indicator for fully supported claims. A display can give real partial credit and still leave a decisive exception hidden. The crossover above belongs to the synthetic model. It is no estimate of what a person prefers.",
        warm=True,
    )
    b.stop(y)
    b.foot("SHEET-WEIGHTS.md   /   sheet_weights.csv   /   sheet_integer.csv   /   Theory 239-243")


def shared(b):
    y = b.section(
        "shared",
        "C   /   Checking a document      06",
        "One display for 17 statements",
        "Each document must now fit one common reading budget. A quotation can help several judgments at once. Its words count only once.",
        0,
    )
    y = b.heading(y, "Which bundle of quotations finishes the most answers?")
    y = b.par(
        y,
        "Consider two statements with evidence A and B for the first, B and C for the second. At one quotation, B looks most valuable but finishes neither answer. With room for three, charging twice for B would wrongly rule out finishing both.",
    )
    y = b.par(
        y + 3,
        "Our direct competitor allocates words separately to each statement, merges repeated quotations, then fills the space it saves. The joint method considers the value of the shared space from the start. It adds the predicted probabilities of a correct verdict and complete evidence across statements. Both plan the broadest view first.",
    )
    y = b.heading(y + 14, "Correct and complete on 1,188 mentioned statements")
    data = [["Planner", "112 words", "256", "512", "Mean"]]
    for k, label in [
        ("each", "Count individual marks"),
        ("split_refill_reverse", "Split, merge, refill"),
        ("joint_off", "Joint, independent spans"),
        ("joint", "Joint, linked spans"),
    ]:
        data.append(
            [label]
            + [
                f"{100 * float(row('sheet_shared_test', method=k, cap=i)['signed']):.2f}%"
                for i in [112, 256, 512, "average"]
            ]
        )
    data.append(
        ["With the reference marks"]
        + [
            f"{100 * float(row('sheet_ceiling_shared_test', cap=i)['signed_union']):.2f}%"
            for i in [112, 256, 512, "average"]
        ]
    )
    y = b.table(y - 3, [U - 304, 85, 72, 72, 75], data, emph=(4,), height=24)
    y = b.note(
        y + 15,
        "The last row knows the marked evidence but keeps the model's verdicts. The three ceilings allow reselection. At the 512-word level, the main method showed 42,254 marked words, worth 63,207 words if counted once for every statement needing them.",
    )
    y = b.callout(
        y + 5,
        "A narrow positive result",
        "The gain over the selected direct planner was 1.15 points [+0.01, +2.32]. All three point differences were positive. The gain from linking adjacent spans was 0.11 points [-0.36, +0.59]. Both intervals adjust for the two planned tests.",
    )
    b.stop(y)
    b.foot(
        "SHARED-EVIDENCE.md   /   sheet_shared_test.csv   /   sheet_diff_shared_test.csv   /   Theory 236-239"
    )


def nest(b):
    y = b.section(
        "nest",
        "C   /   Checking a document      07",
        "When the best plan barely helps",
        "The broadest view might exclude the perfect short answer. Does choosing all three views simultaneously leave a better set of passages?",
        0,
    )
    y = b.heading(y, "What we can prove")
    y = b.par(
        y,
        "A tangent to an exponential curve supplies a lower estimate. A chord between feasible endpoints supplies an upper one. A path through the excluded positions optimizes each linear estimate. Split uncertain regions and rule out any arrival time whose best possible plan already falls behind.",
    )
    y = b.par(
        y + 3,
        "We ran this on the 123 documents with three different readers. One case remained open. For that example we put a price on one word limit while keeping the other two. This smaller table can exclude more candidates before the original search starts.",
    )
    y = b.heading(y + 14, "How close to the best predicted score?")
    data = [["Additional search", "Peak entries", "Closed", "Seconds"]]
    for k, label in [
        ("original", "Original"),
        ("room", "Larger table"),
        ("priced", "Price one allowance"),
        ("small", "Price with a smaller table"),
    ]:
        t = row("nest_price_cost", group="all", method=k)
        data.append(
            [
                label,
                f"{int(float(t['peak'])):,}",
                f"{int(float(t['done']))} / 369",
                f"{float(t['time']):.2f}",
            ]
        )
    y = b.table(y - 1, [U - 270, 99, 86, 85], data, emph=(4,), height=24)
    y = b.note(
        y + 15,
        "Closed means within 0.000003 expected correct completions across the three budgets, using numerical bounds. Peak refers to one forward table. The first 50.68 seconds of common planning and verification work outside the search timer are separate.",
    )
    y = b.two(
        y + 15,
        (
            "One repaired case",
            "The 300,000-entry limit closed the hard example in 0.048 seconds. For the other 368, time fell from 48.27 to 46.47 seconds. The paired ratio of 1.04 had a 95% interval of 0.95 to 1.18.",
        ),
        (
            "No new human success",
            "The repair changed one schedule and no human score. Overall, optimizing all three levels reached 45.65% versus 45.51% for broad first with the shared reader. The public reader reached 46.13% versus 46.07%.",
        ),
    )
    y = b.par(
        y + 14,
        "The remaining disagreement is mostly about what a reader needs. Tightening a search bound protects the decision under a model. It cannot correct that model's beliefs.",
    )
    b.stop(y)
    b.foot(
        "NEST-PRICE.md   /   nest_price_cost.csv   /   nest_price_grade.csv   /   Theory 244-248"
    )


def distribution(b):
    y = b.section(
        "distribution",
        "C   /   Checking a document      08",
        "Who loses when evidence is shared?",
        "The joint planner helped in aggregate. The effect reverses for a statement whose marked spans serve no other statement. The algorithm cannot see this label.",
        0,
    )
    y = b.heading(y, "Split by what the source actually requires")
    out = [["Reader and evidence type", "Split rule", "Joint plan", "Gain in points"]]
    for key, name in [("shared", "One pass"), ("external", "Public"), ("lexical", "Lexical")]:
        for group, target in [("shared", "shared"), ("unique", "unique")]:
            t = row(
                "sheet_transfer",
                split="test",
                model=key,
                base="split_refill_reverse",
                cap="average",
                group=group,
            )
            out.append(
                [f"{name}, {target}"]
                + [f"{100 * float(t[k]):.2f}%" for k in ("control", "first")]
                + [f"{100 * float(t['difference']):+.2f}"]
            )
    y = b.table(y, [U - 290, 91, 93, 106], out, emph=(1, 2), height=24)
    y = b.note(
        y + 15,
        "A shared case has at least one mark that serves another statement. A unique case can have many required spans. The two additional readers use the same split baseline for this comparison. Their own development winners differed.",
    )
    y = b.heading(y + 17, "The same reader can win or lose as the mix changes")
    a = row(
        "sheet_transfer",
        split="test",
        model="shared",
        base="split_refill_reverse",
        cap="average",
        group="shared",
    )
    x0 = L + 54
    w = U - 96
    ym = y + 53
    xmid = x0 + w * float(a["crossover"])
    b.line(x0, ym, x0 + w, ym)
    b.line(x0, ym + 41, xmid, ym, RUST, 2)
    b.line(xmid, ym, x0 + w, ym - 42.45, TEAL, 2)
    b.dot(xmid, ym, 3, INK)
    b.label(xmid, ym - 13, "49.13%", 9.5, MONO, INK, "center")
    b.label(x0 - 8, ym + 44, "-5.36", 10, MONO, RUST, "right")
    b.label(x0 + w + 7, ym - 39, "+5.55", 10, MONO, TEAL)
    b.label(x0 - 8, ym + 3, "0", 9.1, MONO, SLATE, "right")
    here = 709 / 1188
    yy = ym - 41 * 1.1504 / 5.3584
    b.dot(x0 + w * here, yy, 3.2, TEAL)
    b.label(x0 + w * here + 3, yy + 25, "Observed  +1.15", 9.5, BOLD, TEAL)
    b.label(x0, ym + 63, "No shared cases", 9.0, BOLD, SLATE)
    b.label(x0 + w, ym + 63, "All cases shared", 9.0, BOLD, SLATE, "right")
    y = b.par(
        ym + 92,
        "Holding both group effects fixed gives a straight line. The one-pass joint planner breaks even at 49.13% shared cases. Here, 709 of 1,188 cases shared evidence, or 59.68%. A new statement menu could also change the two group effects.",
    )
    y = b.note(
        y + 7,
        "This follow-up used the same documents. The paired 95% intervals were +3.76 to +7.46 for shared cases and -7.00 to -3.85 for the other 479. We used the tradeoff to design a separate follow-up.",
    )
    b.stop(y)
    b.foot("sheet_transfer.csv   /   SOLE.md   /   Theory 284")


def sole(b):
    y = b.section(
        "sole",
        "C   /   Checking a document      09",
        "Protect the one-use quotation",
        "A qualification needed by one statement may lose to a sentence that helps many. We tried to give it extra value before the planner sees any human marks.",
        0,
    )
    y = b.heading(y, "Estimate the chance that no other statement needs it")
    y = b.par(
        y,
        "For each possible set of required marks, multiply the chances that no competitor needs each mark. This approximation ignores correlations between competitors at different positions. A backward calculation converts it into another chain of the same kind. The extra reward is half a point for a complete, correct answer with unique evidence.",
    )
    y = b.par(
        y + 3,
        "The value of one half was selected on 61 development documents. In the 123 test documents the forecast of unique evidence had a mean squared probability error of 0.146, versus 0.241 for always predicting the development frequency.",
    )
    y = b.heading(y + 14, "Correct and complete over three budgets")
    data = [["Same one-pass reader", "Unique", "Shared", "Overall"]]
    for k, label in [
        ("split_refill_reverse", "Split, merge, refill"),
        ("joint", "Joint plan"),
        ("mix", "Random mixture of the two"),
        ("scalar_0.5", "Reweight entire statements"),
        ("independent_0.5", "Reweight independent spans"),
        ("path_0.5", "Reweight linked spans"),
    ]:
        data.append(
            [label]
            + [
                f"{100 * float(row('sole_scores_shared_test', population='all', method=k, cap='average', group=g)['score']):.2f}%"
                for g in ("unique", "shared", "all")
            ]
        )
    y = b.table(y - 2, [U - 246, 82, 82, 82], data, emph=(6,), height=23)
    y = b.note(
        y + 15,
        "The mixture picks a whole joint plan 52% of the time. Reweighting beat its expected score by 0.92 points. The advantage over independent spans was just 0.08 points [-0.41, +0.53]. Same test documents throughout this follow-up.",
    )
    y = b.callout(
        y + 6,
        "A compromise survives two checks",
        "For unique cases the gain over the joint plan was 3.62 points [+2.20, +5.08]. For shared cases it gained 3.71 over splitting [+1.68, +5.83]. The reader still trails whichever rule did best within each group. Both planned comparisons are exploratory.",
    )
    b.stop(y)
    b.foot(
        "SOLE.md   /   sole_scores_shared_test.csv   /   sole_diff_shared_test.csv   /   Theory 285"
    )


def dyadic(b):
    y = b.section(
        "dyadic",
        "C   /   Checking a document      05",
        "Which view wins at the boundary?",
        "In small synthetic fields with tiny probabilities, two solvers disagreed at 538 word costs. Both reported almost the same reward. We needed a third way to check the sets.",
        0,
    )
    y = b.heading(y, "First, check every view in the list")
    y = b.par(
        y,
        "When marks are independent, every price-supported display is a prefix of one order. We used integer bounds to check that order. To decide whether two consecutive groups should arrive together, cancel their common probability of success on later spans. The calculation no longer needs to subtract almost identical rewards.",
    )
    y = b.par(
        y + 3,
        "All 538 conflicts resolved in favor of the compiled method. The slower method had lost distinctions. The compiled method also matched all 989,994 supported sets of the largest falling-rate case. A separate problem appeared when we queried the list.",
    )
    y = b.heading(y + 13, "Second, check the exact price that opens each view")
    y = b.par(
        y,
        "When two views tie, show fewer words. For each real switch store the smallest 64-bit floating number at least as large as the switch. Any machine price below that key must also be below the true switch. This gives an exact comparison at every such price.",
    )
    data = [["Address lookup", "Near changes", "Random", "Time"]]
    for k, label in [
        ("prior", "Original log prices"),
        ("local", "Local floating arithmetic"),
        ("rounded", "Upward rounded keys"),
    ]:
        a = row("dyadic_probes_test", style="fall", method=k, probes="boundary")
        t = row("dyadic_probes_test", style="fall", method=k, probes="grid")
        data.append(
            [
                label,
                f"{int(a['incorrect']):,}",
                f"{int(t['incorrect']):,}",
                f"{float(t['median']):.3f} s",
            ]
        )
    y = b.table(y + 4, [U - 285, 116, 82, 87], data, emph=(3,), height=24)
    y = b.note(
        y + 15,
        "Errors at 2,969,979 prices on or adjacent to a switch and at 1,000,000 log-uniform random prices on the falling law. Timings are medians of five batched passes on the random sample. The original scalar and batched lookups agreed on all the boundary probes.",
    )
    y = b.callout(
        y + 5,
        "A reproducibility guarantee for a particular model",
        "Certified construction took 5.56 seconds, conversion 0.69 and checking 0.65. The exported arrays used 24 MB. These costs buy exact machine decisions for fixed independent probabilities. An inaccurate forecast can still give the wrong passage.",
    )
    b.stop(y)
    b.foot(
        "DYADIC.md   /   dyadic_small_test.csv   /   dyadic_probes_test.csv   /   Theory 287-288"
    )


def sole_direct(b):
    y = b.section(
        "sole_direct",
        "C   /   Checking a document      10",
        "Let the simpler model compete",
        "The independent reader nearly matched the linked one on the weighted task. In our first implementation, planning its displays actually took longer. We gave it a solver tailored to the simpler law.",
        0,
    )
    y = b.heading(y, "One table can answer many questions")
    y = b.par(
        y,
        "For independent marks, log probability gains add across positions. This holds after reweighting for unique evidence. At a fixed slope, store the best gain from earlier spans at every remaining word limit. Scan backward, combining that table with the best later gains. This computes the price of forcing each quotation in or out.",
    )
    y = b.par(
        y + 3,
        "The overall probability objective is still nonlinear. Both methods used the same search limit and all 123 documents, planning three views each. Timings include constructing the new laws from available predictions. The model reading the document is separate.",
    )
    data = [["Input probabilities", "General", "Specialized", "Ratio", "Changed"]]
    for k, label in [
        ("shared", "Shared reader"),
        ("external", "Public reader"),
        ("lexical", "Lexical reader"),
    ]:
        a = row("sole_wall", model=k, rule="general")
        t = row("sole_wall", model=k, rule="fast")
        data.append(
            [
                label,
                f"{float(a['mean']):.2f} s",
                f"{float(t['mean']):.2f} s",
                f"{float(t['ratio']):.2f}x",
                f"{t['changed']} / 369",
            ]
        )
    y = b.table(y + 6, [U - 334, 81, 93, 73, 87], data, emph=(1,), height=26)
    y = b.note(
        y + 15,
        "Means of two alternating passes. The paired 95% intervals on the ratios were 3.28 to 4.69, 3.23 to 4.36 and 3.51 to 5.16. All three rows measure the same independent law with two implementations.",
    )
    y = b.two(
        y + 12,
        (
            "More search",
            "A later run resolved three open development bounds and eight test bounds. No displayed word changed. This eliminated uncertainty about the optimum for those individual planning steps.",
        ),
        (
            "Less search",
            "Stopping at one node on the shared inputs took 0.19 seconds. It changed 187 views, leaving 358 open bounds. Success fell from 45.79% to 44.58%.",
        ),
    )
    y = b.par(
        y + 12,
        "For these inputs, choose the independent formulation with the faster solver if planning cost matters. The measured contribution from neighboring links was 0.08 percentage points, with uncertainty including zero.",
    )
    b.stop(y)
    b.foot(
        "SOLE-CHECK.md   /   sole_wall.csv   /   sole_repair.csv   /   sole_check_score.csv   /   Theory 286"
    )
