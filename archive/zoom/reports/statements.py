"""Independent evidence retrieval and the cost of specialist review."""

from .layout import (
    BOLD,
    INK,
    MONO,
    PALE,
    RUST,
    L,
    R,
    U,
    row,
)


def clauses(b):
    y = b.section(
        "clauses",
        "D   /   Repeated judgments      01",
        "What if the questions are known?",
        "One model can share the cost of reading a document across 17 fixed jobs. The strongest comparison needs a public model that can also score many statements in one call.",
        1,
    )
    y = b.heading(y, "A shared encoder against Laya Evidence v2")
    y = b.par(
        y,
        "We ran the public checkpoint locally. We timed 123 test documents with two CPU threads, through returning evidence and three sets of original quotations per statement. We measured quality on the 109 documents whose eight-word overlap with every training and development document was below a Jaccard similarity of one half.",
    )
    data = [["Reader", "Warm s", "F1", "Topic AP", "Full set"]]
    for k, label in [
        ("laya", "Laya, four statements"),
        ("batch17", "Laya, all 17"),
        ("one_new", "Shared, 12 layers"),
        ("one_direct", "Direct, same features"),
        ("early_new", "Shared, six layers"),
        ("lexical", "Words and phrases"),
    ]:
        a = row("clean_live_time", method=k)
        t = row("clean_live_scores", split="clean", method=k)
        data.append(
            [label, f"{float(a['total_s']):,.2f}"]
            + [f"{float(t[key]) * 100:.2f}" for key in ["f1", "topic_ap", "add"]]
        )
    y = b.table(y + 7, [U - 297, 84, 55, 80, 78], data, emph=(3,), height=24)
    y = b.note(
        y + 15,
        "Evidence F1 counts correctly selected span and statement pairs. Topic AP averages precision over rankings by statement. Full set gives the percent showing all the evidence when needed, averaged across 48, 112 and 224 words. It disregards the verdict.",
    )
    y = b.two(
        y + 14,
        (
            "Compared with four at once",
            "The shared system was 47.42 times faster. It lost 1.82 F1 points [-3.50, -0.17], missing the one-point tolerance. With all 17 at once the ratio fell to 14.18. F1 fell 0.51 points [-1.95, +0.92].",
        ),
        (
            "Compared with the local reader",
            "Speed was almost identical at 1.01 [0.96, 1.07], as was F1. The advantage comes from sharing computation on known tasks. The public system can also take new statements.",
        ),
    )
    y = b.par(
        y + 12,
        "One-time setup adds 2.64 seconds to the shared service and 1.95 to Laya. Time intervals resample 31 groups. These measurements do not support the same ratio for free-form questions about a new book.",
    )
    b.stop(y)
    b.foot(
        "CLEAN-LIVE.md   /   clean_live_time.csv   /   clean_live_scores.csv   /   clean_live_diff.csv"
    )


def permutation(b):
    y = b.section(
        "permutation",
        "D   /   Repeated judgments      02",
        "Same question, different quotation",
        "The evidence F1 of a public reader barely moved after a change of statement order. The selected quotations changed thousands of times.",
        1,
    )
    y = b.heading(y, "Hold the document, checkpoint and CPU fixed")
    y = b.par(
        y,
        "Laya Evidence v2 processes several statements together. We compared official list order with the order in a published grouping procedure. With all 17 in one call only their order can change. At four per call the other statements in the same group can change too.",
    )
    y = b.par(
        y + 4,
        "A score must cross a fixed threshold to alter a yes or no decision for a span. The excerpt planner sees more information. A tiny change in two competing scores can change which set of whole quotations fits best.",
    )
    y = b.heading(y + 13, "Fraction of 6,273 views whose source set changed")
    for i, width in enumerate([4, 17]):
        a = row("permutation_changes", test="order_only", width=width)
        fraction = int(a["card_changes"]) / int(a["cards"])
        yt = y + 7 + 37 * i
        b.label(L, yt + 3, f"{width} per pass", 10.1, BOLD, INK)
        b.box(L + 103, yt - 8, U - 180, 13, PALE)
        b.box(L + 103, yt - 8, (U - 180) * fraction, 13, RUST)
        b.label(R, yt + 3, f"{fraction * 100:.2f}%", 11, MONO, RUST, "right")
    y = b.note(
        yt + 26,
        "Each of the 2,091 requests yields three views. A change at one level need not mean the underlying conclusion changed. Group membership stayed fixed at width 17.",
    )
    data = [["Change", "Four per pass", "17 per pass"]]
    for k, label in [
        ("crossings", "Threshold changes, out of 171,037"),
        ("card_changes", "Changed views, out of 6,273"),
        ("visible_pairs", "Requests with a changed view, out of 2,091"),
    ]:
        data.append(
            [label]
            + [
                f"{int(row('permutation_changes', test='order_only', width=w)[k]):,}"
                for w in [4, 17]
            ]
        )
    data.append(["Clean-subset F1 change, points", "+0.34", "-0.24"])
    y = b.table(y + 9, [U - 208, 104, 104], data, height=23)
    y = b.callout(
        y + 14,
        "Audit the citations that the reader sees",
        "Record the statement order and check source addresses under plausible batch changes. The two F1 intervals include zero. This two-order comparison cannot tell us which citations readers prefer or how often all possible permutations would disagree.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "PERMUTATION.md   /   permutation_changes.csv   /   permutation_diff.csv   /   Theory 256"
    )


def opinion(b):
    y = b.section(
        "opinion",
        "D   /   Repeated judgments      03",
        "When to request a second reading",
        "A specialist can revisit a statement. Some errors cannot be corrected in the available words, even if the specialist can identify every necessary quotation.",
        2,
    )
    y = b.heading(y, "Pay for a chance of changing the result")
    y = b.par(
        y,
        "First read all 17 statements together. Estimate how likely the marked text is to fit each allowance. Use that upper limit on possible improvement to select statements. Each selected statement costs all its specialist windows. The comparison rule estimates the chance of a changed verdict.",
    )
    y = b.par(
        y + 3,
        "Each request receives one verdict and expanding views of 48, 112 and 224 words. A correct silence earns credit. Otherwise the verdict and every marked span are required. The mentioned column excludes silent cases. The specialist is a separate BERT model.",
    )
    data = [["System", "Windows", "Seconds", "All", "Mentioned"]]
    for k, label in [
        ("first", "First read"),
        ("class_change", "Change of verdict"),
        ("attainable", "Possible improvement"),
        ("paid", "Review everything"),
    ]:
        t = row("opinion_live_test", method=k)
        vals = []
        for field in ("inspection", "signed"):
            q = row(
                "opinion_diff_test",
                divisor=8,
                method="attainable",
                against="first" if k == "attainable" else k,
                metric=field,
            )
            vals.append(f"{float(q['first' if k == 'attainable' else 'control']) * 100:.2f}%")
        data.append([label, f"{int(t['windows']):,}", f"{float(t['elapsed']):,.2f}", *vals])
    y = b.table(y + 5, [U - 311, 78, 82, 65, 86], data, emph=(3,), height=25)
    y = b.note(
        y + 15,
        "123 documents, 2,091 total decisions, 1,188 mentioned. The service replay and fresh run agreed on purchases, outputs and quotations. Seconds are warm totals from a single live run per policy.",
    )
    y = b.two(
        y + 14,
        (
            "A specific saving",
            "At roughly one eighth of the specialist budget, 390 decisions got a second look. It helped 59 and harmed 34. Full review took 6.60 times as long. The buyer took 5.71 times as long as the first pass.",
        ),
        (
            "Where the loss hides",
            "On all cases the buyer trailed full review by 0.21 points. On mentioned cases it trailed by 1.54 [-2.20, -0.87]. Silent cases can make a weak evidence result look acceptable.",
        ),
    )
    y = b.par(
        y + 12,
        "The gain of 0.69 points over the selected direct rule narrowly survived adjustment. The gain over random review did not. The adjusted interval ran from -0.19 to +1.70 points.",
    )
    b.stop(y)
    b.foot(
        "SECOND-OPINION.md   /   opinion_live_test.csv   /   opinion_diff_test.csv   /   Theory 249-252"
    )


def markers(b):
    from .charts import interval_plot

    y = b.section(
        "markers",
        "D   /   Repeated judgments      04",
        "Which windows need review?",
        "If one sentence is uncertain, it can be wasteful to read every window relevant to the same statement. A smaller unit of purchase helped more than a more complicated price.",
        1,
    )
    y = b.heading(y, "The bill for an observation")
    y = b.par(
        y,
        "Some evidence scores average two overlapping specialist windows. Paying for only one does not reveal the average. Of 171,037 possible statement and span links, 31,791 needed two windows. The optimizer remembers whether the preceding window was bought.",
    )
    y = b.par(
        y + 5,
        "The reader forecasts the distribution of an extra observation, then buys the windows with the most value at a price per positive link. The root of a scalar equation gives half the best model F1, a ratio of expected counts. Seven rounds sufficed for every group. A separate cutoff makes the final decisions.",
    )
    y = b.heading(y + 17, "F1 points gained at one eighth")
    items = []
    for k, label in [
        ("none", "No specialist"),
        ("random", "Random windows"),
        ("laya", "Public Laya scores"),
        ("constant", "Constant price"),
    ]:
        r = row("marker_diff", split="clean", method="primary_8", control=k, metric="f1")
        items.append((label, *[float(r[field]) * 100 for field in ("delta", "lo", "hi")]))
    y = interval_plot(b, y + 7, items, lo=-1, hi=5.5, marks=(-1, 0, 1, 2, 3, 4, 5))
    y = b.note(
        y + 6,
        "Comparisons on 109 less overlapping documents. Family coverage is 95% across four tests, with 5,000 group draws. The lower bound versus a fixed price touched zero. The public comparison includes zero.",
    )
    y = b.two(
        y + 15,
        (
            "Where prediction failed",
            "At a common cutoff, 242 links were fixed and 115 were damaged. A buyer that already knew the outcomes could reach 79.09 F1 with just 269 windows. The learned buyer needed 1,611 to reach 76.62.",
        ),
        (
            "What the proof covers",
            "The numerical gap on the fitted objective was below one ten-billionth. No threshold can force the forecasts to be right. We also hid every unbought score and recovered the same decisions.",
        ),
    )
    b.stop(y)
    b.foot("MARKERS.md   /   marker_diff.csv   /   marker_oracle.csv   /   Theory 266-268")


def marker_cost(b):
    y = b.section(
        "marker_cost",
        "D   /   Repeated judgments      05",
        "The cost of selective review",
        "Calling a specialist on one eighth of the windows brought evidence F1 close to full review. The largest measured gains came from deciding how much text needed review.",
        1,
    )
    y = b.heading(y, "All 123 documents through final serialization")
    table = [["Reader", "Windows", "Warm s", "F1", "Full set"]]
    for k, label in [
        ("one_new", "First pass"),
        ("primary_32", "One thirty-second"),
        ("primary_16", "One sixteenth"),
        ("primary_8", "One eighth"),
        ("constant_8", "Constant price"),
        ("statement_8", "Whole statements"),
        ("all", "Full specialist"),
        ("laya", "Laya, four per pass"),
        ("batch17", "Laya, all 17"),
    ]:
        a = row("marker_live_time", method=k)
        t = row("marker_live_scores", split="clean", method=k)
        count = "Own reader" if k in ("laya", "batch17") else f"{int(a['specialty']):,}"
        table.append(
            [
                label,
                count,
                f"{float(a['seconds']):,.2f}",
                f"{float(t['f1']) * 100:.2f}",
                f"{float(t['add']) * 100:.2f}%",
            ]
        )
    y = b.table(y + 5, [U - 306, 82, 84, 59, 81], table, emph=(4,), height=23)
    y = b.note(
        y + 14,
        "Same 17 known questions, CPU and scoring rules as the earlier comparison. Quality uses the 109 less overlapping documents. The local update differs from the earlier whole-statement model. Times compare only services interleaved in this run.",
    )
    y = b.two(
        y + 14,
        (
            "Against published software",
            "At one eighth the speed ratio was 10.32 [9.75, 10.88] against Laya with four statements and 3.12 [2.96, 3.29] against all 17. The local reader has a fixed inventory. Laya can take new statements.",
        ),
        (
            "Against a matched buyer",
            "Full review took 7.04 times as long. At the same allowance the fixed price took slightly less time, with nearly identical F1. The specialist used 188.32 seconds and allocation used 0.20.",
        ),
    )
    y = b.par(
        y + 11,
        "Adding setup brought the one-eighth service to 234.23 seconds. Every purchase and delivered quotation agreed with the corresponding replay. Small differences in scores remained.",
    )
    b.stop(y)
    b.foot(
        "MARKERS-LIVE.md   /   marker_live_time.csv   /   marker_live_scores.csv   /   marker_live_parity.csv"
    )
