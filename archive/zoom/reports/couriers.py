"""Measured costs of short reads and the potential of uniform acceleration."""

from .layout import U, row, rows

TOPIC = "AF   /   How much can routing buy?      "
LABELS = {
    "fixed8": "All eight",
    "need_direct_protected": "Old greedy, 320",
    "need_core_protected": "Old allocation, 256",
    "need_core_protected_use_path": "Old integrated, 256",
    "primary": "Seven layers, 320",
    "low": "Low budget, 128",
    "last": "Wait for rivals, 256",
    "transported": "Transport, 256",
    "last_paired": "Paired, 256",
    "last_free": "Free choice, 256",
    "last_score": "Score, 256",
    "transported_average": "Average, 256",
    "transported_plain": "Plain, 256",
    "transported_original": "Original, 256",
}


def name(k):
    return LABELS[row("courier_menu", method=k)["aliases"].split("|")[0]]


def pct(z):
    return f"{100 * float(z):.2f}"


def measured(b):
    decision = row("courier_decision", panel="pooled")
    y = b.section(
        "opening_times",
        TOPIC + "01",
        "What did a short first look save?",
        "Fourteen services answered the same 30,000 questions. Each built the appropriate index from scratch, read the requests as they arrived and returned quotations from the original text.",
        2,
    )
    y = b.heading(y, "Three collections, 10,000 questions apiece")
    labels = [["Service and budget", "F1", "Source", "Late", "Hard", "Seconds", "Pass"]]
    highlights = []
    for r in rows("courier_scores"):
        if r["panel"] != "pooled":
            continue
        if r["method"] in (decision["fastest"], decision["primary"]):
            highlights.append(len(labels))
        labels.append(
            [
                name(r["method"]),
                *(pct(r[k]) for k in ("f1", "source", "late", "hard")),
                f"{float(r['seconds']):.2f}",
                "Yes" if r["qualifies"] == "True" else "No",
            ]
        )
    y = b.table(y, [U - 330, 50, 59, 50, 50, 74, 47], labels, emph=highlights, height=19.5, pt=9.0)
    y = b.note(
        y + 13,
        f"Source is the percentage returning the right passage. Late and hard are F1 when it ranked fourth to eighth in retrieval ({int(decision['late_n']):,}) or after reordering ({int(decision['hard_n']):,}). A pass means all four are within one point of eight reads or better. The budget gives a limit on average work per question in each block. One unit pays for one token through twelve layers, before padding.",
    )
    y = b.callout(
        y + 9,
        "What counts as a win here?",
        "Only eight full reads and the earlier greedy policy passed all four pooled checks. The earlier trial selected a reader with seven layers. It saved 19.48 seconds against the greedy policy and lost 3.68 hard-case points against eight reads.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "COURIER.md   /   courier_scores.csv   /   courier_menu.csv   /   Same training articles as the earlier trial."
    )


def margins(b):
    q = row("courier_decision", panel="pooled")
    y = b.section(
        "opening_test",
        TOPIC + "02",
        "How far from a twofold lead?",
        "The selected reader finished in 245.63 seconds. To meet the goal it needed to finish in 132.56 seconds or less while preserving quality. The cheapest rival changed across collections.",
        2,
    )
    y = b.heading(y, "The choice made before timing")
    items = [["Collection", "Selected, s", "Best other, s", "Speed", "F1 change", "Hard change"]]
    for k, title in (
        ("part1", "First"),
        ("part2", "Second"),
        ("part3", "Third"),
        ("pooled", "Combined"),
    ):
        d = row("courier_decision", panel=k)
        a = row("courier_effects", panel=k, control="fixed8")
        items.append(
            [
                title,
                *(f"{float(d[v]):.2f}" for v in ("primary_s", "competitor_s")),
                f"{float(d['speed']):.3f}×",
                *(f"{100 * float(a[v]):+.2f}" for v in ("f1", "hard")),
            ]
        )
    y = b.table(y, [U - 400, 79, 86, 62, 81, 92], items, height=24, pt=9.55, emph=(4,))
    y = b.note(
        y + 14,
        "Seconds include index construction and reload. Speed divides the fastest eligible rival’s time by the selected time. The last two columns measure changes in points from eight full reads. The competitor can differ by collection.",
    )
    y = b.heading(y + 13, "Do all four quality comparisons clear the bar?")
    c = row("courier_effects", panel="pooled", control="fixed8")
    items = [["Measure", "Change", "95% interval", "Lower limit", "Target"]]
    for k, t in (
        ("f1", "Answer F1"),
        ("source", "Right source"),
        ("late", "Late F1"),
        ("hard", "Hard F1"),
    ):
        items.append(
            [
                t,
                f"{100 * float(c[k]):+.2f}",
                f"{100 * float(c[k + '_lo']):+.2f} to {100 * float(c[k + '_hi']):+.2f}",
                f"{100 * float(q[k + '_lower']):+.2f}",
                "-1.00",
            ]
        )
    y = b.table(y, [U - 348, 71, 122, 91, 64], items, height=22.5, pt=9.6)
    y = b.note(
        y + 13,
        "The lower limits adjust for 17 comparisons. Each of 20,000 draws resamples whole articles for quality and blocks for time within each collection. Setup charges stay fixed. These intervals omit variation over model training and hardware.",
    )
    y = b.par(
        y + 11,
        "For the pooled comparison, the speed ratio was 1.079× [1.076, 1.082]. The earlier rule paid 207.52 seconds for the main reader. The new one reduced that bill to 166.06 but spent another 21.73 on its opening. Eliminating the 0.78 seconds it spent predicting and deciding cannot cover the remaining gap.",
    )
    b.stop(y)
    b.foot(
        "courier_decision.csv   /   courier_effects.csv   /   The combined comparison was designated in advance."
    )


def moving(b):
    y = b.section(
        "common_gain",
        TOPIC + "03",
        "What if all readers get faster?",
        "Even an ideal router choosing among all 47 recorded methods could gain at most 1.776× on this workload. That holds at every common acceleration of the reading step.",
        2,
    )
    y = b.heading(y, "Let the benchmark change at every price")
    y = b.par(
        y,
        "Scale every measured reading time by a common fraction. Recompute the cheapest eligible single service. Then give a challenger the answers in advance, free switching and an ideal choice of how to split each block among the recorded services. Charge it only the cheapest index in each collection.",
    )
    y = b.heading(y + 12, "Largest advantage over the best eligible single service")
    items = [["Menu", "Quality", "Choice", "Today", "Free reads", "Peak", "No routing fee"]]
    for menu, n in (("current", "14"), ("all", "47")):
        for rule, label in (("ordinary", "Mean"), ("protected", "All four")):
            for scope, kind in (("mix", "Once"), ("block", "Per block")):
                options = dict(menu=menu, criteria=rule, scope=scope)
                v = row("union_maxima", paid=True, **options)
                w = row("union_maxima", paid=False, **options)
                items.append(
                    [
                        n,
                        label,
                        kind,
                        *(f"{float(v[k]):.3f}×" for k in ("at_current", "at_zero", "ratio")),
                        f"{float(w['ratio']):.3f}×",
                    ]
                )
    y = b.table(
        y, [55, 61, 73, 62, 81, 60, U - 392], items, height=21, pt=9.35, emph=(4, 8), left=(0, 1, 2)
    )
    y = b.note(
        y + 13,
        "Once permits a lottery over complete readers. Per block permits a different lottery for each of 237 blocks. Mean protects only answer F1 and correct source. All four also protects both difficult groups. The final column removes measured allocation charges for the challenger alone and maximizes again.",
    )
    y = b.callout(
        y + 10,
        "Why the calculation covers every speed",
        "While the winning single service stays the same, its cost changes along a straight line. So does the cost of any fixed challenger. A ratio bound at both ends holds everywhere between. Check the two endpoints and every price where the winning competitor changes.",
    )
    y = b.par(
        y + 21,
        "The larger menu adds 33 earlier measurements on the very same questions. With four quality limits, the minimum possible bill was 149.32 seconds, above the 132.56 needed. Changing the reader or making choices inside the recorded blocks could escape this limit.",
    )
    b.stop(y)
    b.foot(
        "UNION.md   /   Theory sections 592 to 593   /   union_maxima.csv   /   An exact comparison at recorded outputs."
    )
