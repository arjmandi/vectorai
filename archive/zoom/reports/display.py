"""Document-level decisions. Displaying all the evidence and finding a first quotation."""

from .layout import (
    BOLD,
    INK,
    MID,
    MONO,
    PALE,
    RUST,
    SKY,
    TEAL,
    L,
    U,
    row,
)


def hinge(b):
    y = b.section(
        "hinge",
        "D   /   Repeated judgments      06",
        "Which signal changes the view?",
        "A model may be uncertain about a passage that is much too long for the screen. Paying to resolve that uncertainty will never put the passage on this screen.",
    )
    y = b.heading(y, "Locate the switch before buying the answer")
    y = b.par(
        y,
        "Solve twice. In one solution the chosen segment must fit. In the other it must be left out. A change in the probability of needing this segment can switch the preferred solution. Its value is the average gain from switching after the signal arrives.",
    )
    y = b.par(
        y + 6,
        "A forward table records the best display before each position. A reverse table solves the remaining text. Joining them at the residual word budget finds both sides of every decision. The calculation is exact for one local observation under an independence assumption.",
    )
    y = b.heading(y + 14, "One sixteenth of the specialist windows")
    lines = [["Buyer", "Link F1", "Gained", "Lost", "Complete"]]
    for k, label in [
        ("none", "No specialist"),
        ("single_16", "One signal per claim"),
        ("complete_16", "Complete evidence"),
        ("entropy_16", "Uncertainty"),
        ("primary_16", "Earlier F1 buyer"),
        ("mixed10_16", "Mixed objective"),
        ("all", "Full specialist"),
    ]:
        r = row("hinge_grade", name=k, part="clean", post="continuous", display="log")
        lines.append(
            [label, f"{100 * float(r['f1']):.2f}", r["gained"], r["lost"], f"{int(r['views']):,}"]
        )
    y = b.table(y + 3, [U - 268, 68, 67, 53, 80], lines, emph=(3, 6), height=22)
    y = b.note(
        y + 14,
        "Counts are views that show every marked source, out of 3,141. Gains and losses compare the same 109 documents to no additional review. All rows use the same broad-first log display. Binary cutoffs were refitted on development at this allowance.",
    )
    y = b.callout(
        y + 5,
        "The physical limit came first",
        "The new buyer gained six complete views. Of the 997 still missing, 801 were too long to fit even with perfect selection. The adjusted intervals against all four comparison methods included zero.",
        warm=True,
    )
    b.stop(y)
    b.foot("HINGE.md   /   hinge_grade.csv   /   hinge_effects.csv   /   Theory 299-301")


def elastic(b):
    y = b.section(
        "elastic",
        "D   /   Repeated judgments      07",
        "What if answers can share words?",
        "Give each statement a separate answer, but share a single word limit across the 17 answers to a document. The reader can now spend more words on a long qualification.",
    )
    y = b.heading(y, "Complete views out of 1,047 at each setting")
    y += 6
    for off, (name, tone) in enumerate(
        [("Fixed length", SKY), ("Flexible length", TEAL), ("Upper limit with key", RUST)]
    ):
        x = L + off * 159
        b.box(x, y - 7, 8, 8, tone)
        b.label(x + 13, y, name, 9, BOLD, MID)
    y += 21
    for cap, label in [(48, "Short"), (112, "Middle"), (224, "Broad")]:
        fixed = row("elastic_levels", split="clean", reader="mixed10_16", rule="fixed", level=cap)
        flex = row("elastic_levels", split="clean", reader="mixed10_16", rule="elastic", level=cap)
        b.label(L, y + 10, label, 10.2, BOLD, INK)
        b.label(L, y + 25, f"{cap} base", 8.7, MONO, MID)
        x = L + 84
        for num, tone in [(fixed["hit"], SKY), (flex["hit"], TEAL), (flex["shared_upper"], RUST)]:
            wide = 360 * int(num) / 1047
            b.box(x, y - 7, 360, 7, PALE)
            b.box(x, y - 7, wide, 7, tone)
            b.label(L + U - 6, y + 1, f"{int(num):,}", 9.6, MONO, tone, "right")
            y += 13
        y += 12
    y = b.note(
        y,
        "The shared allowance is the actual cost of the old fixed answers on each document. One answer can take up to four times the original limit. The orange ceiling assumes complete knowledge of the sources, choosing each setting independently.",
    )
    y = b.two(
        y + 15,
        (
            "532 more complete views",
            "Coverage rose from 68.32% to 85.26% at 698,791 words, one fewer than before. The adjusted gain was 16.94 points [15.31, 18.63]. At the short level 104 documents improved and one declined.",
        ),
        (
            "A cost for some questions",
            "Of the 1,047 statements with evidence, 135 showed nothing at the first level. Keeping the highest-scored first quote where possible reduced that to three. Mean coverage fell to 82.78%.",
        ),
    )
    y = b.heading(y + 14, "How much came from the equation?")
    y = b.par(
        y,
        "An alternative rule using the square root of the predicted completeness reached 85.13%. The adjusted difference was +0.13 points [-0.20, +0.47]. A direct optimizer for the expected number of marks reached 84.34%. Sharing words accounts for most of the gain.",
    )
    b.stop(y)
    b.foot(
        "ELASTIC.md   /   elastic_levels.csv   /   elastic_scores.csv   /   elastic_effects.csv   /   Theory 302-304"
    )


def retain(b):
    y = b.section(
        "retain",
        "D   /   Repeated judgments      08",
        "A first quotation has value",
        "A page can be incomplete and still give a reader a useful place to start. Reward the first relevant quotation as well as the final one that completes the set.",
    )
    y = b.two(
        y,
        (
            "Require a starting point",
            "If the fixed reader had an excerpt, give this question some text. Retain at least 1% of the estimated chance that the original first view contains a relevant source.",
        ),
        (
            "Reward partial evidence",
            "Give a one-point increase in the chance of any first hit one fifth the value of the same increase in complete coverage. Both settings came from 61 development documents.",
        ),
    )
    y = b.heading(y + 17, "The same 109 documents under each policy")
    table = [["Rule", "Blank", "First hit", "First full", "All full", "Words"]]
    for k, label in [
        ("fixed", "Fixed"),
        ("elastic", "Flexible"),
        ("reserve", "Keep top quote"),
        ("cheapest", "Keep cheapest"),
        ("p50_h0_f1", "Direct control"),
        ("p100_h20_f1", "Floor + bonus"),
    ]:
        r = row("retain_scores", split="clean", rule=k)
        table.append(
            [label] + [f"{float(r[j]):,.0f}" for j in ("empty", "first_hits", "first", "views", "total_words")]
        )
    y = b.table(y + 4, [U - 346, 55, 66, 68, 75, 82], table, emph=(6,), height=23)
    y = b.note(
        y + 15,
        "Blank, first hit and first full count the 1,047 relevant statements. All full counts displays showing every marked passage across 3,141 views. The word total also charges questions without a mark.",
    )
    y = b.heading(y + 14, "Two empty answers and 128 wrong starts")
    y = b.par(
        y,
        "Protecting the first read helped. Relative to keeping the top quotation, the first hit rate rose 3.25 points [1.31, 5.24]. Only four fewer views were complete on net than under full flexibility. The adjusted change was -0.13 points [-0.53, +0.25].",
    )
    y = b.par(
        y + 5,
        "The direct control completed one more view. A nonempty screen still gives no assurance that its quotation is relevant. This follow-up reused the documents that exposed the problem.",
    )
    b.stop(y)
    b.foot("RETAIN.md   /   retain_scores.csv   /   retain_effects.csv   /   Theory 305-306")


def transfer(b):
    from .charts import interval_plot

    y = b.section(
        "transfer",
        "D   /   Repeated judgments      09",
        "Two new tests of shared reading",
        "Freeze the rule for sharing words. Train new estimates of relevance on each task. The first test asks about 41 clauses per contract. The second asks questions about a passage, with every answer choice removed.",
    )
    y = b.heading(y, "Change in percentage points at the same document budget")
    points = []
    for corpus, name in [("cuad", "CUAD"), ("multirc", "MultiRC")]:
        for metric, label in [("coverage", "all sources"), ("hit", "first hit")]:
            result = row(
                f"checklist_{corpus}_test_effects",
                primary=True,
                control="fixed",
                metric=metric,
            )
            points.append((f"{name}   /   {label}", *(100 * float(result[k]) for k in ("change", "low", "high"))))
    y = interval_plot(b, y + 19, points, -10, 22, (-10, -5, 0, 5, 10, 15, 20))
    y = b.note(
        y + 2,
        "Each point compares the protected reader with fixed lengths. Intervals use 10,000 paired document resamples and adjust for eight primary tests. All sources averages three stops. First hit asks for a full annotation at the first stop.",
    )
    y = b.two(
        y + 18,
        (
            "CUAD   /   102 contracts",
            "Complete displays rose from 2,265 to 2,739 out of 3,732. The display used 101 fewer words overall. At first, 1,132 answers touched part of a clause. Only 879 included a whole one. These are archived predictions with uncertain training overlap.",
        ),
        (
            "MultiRC   /   83 passages",
            "Complete displays rose from 1,303 to 1,500 out of 2,859 at 264 fewer words. But 84 questions lost their first useful sentence and only 42 gained one. That penalty exceeded the two-point tolerance in the point estimate.",
        ),
    )
    y = b.callout(
        y + 11,
        "What transferred",
        "Both gains in complete coverage cleared five points. A different adaptive rule with the same forecasts beat this one by 1.05 points on CUAD and effectively tied on MultiRC. The robust result is the value of sharing words.",
    )
    b.stop(y)
    b.foot("TRANSFER-ZOOM.md   /   checklist_cuad_test_effects.csv   /   checklist_multirc_test_effects.csv")


def partners(b):
    y = b.section(
        "partners",
        "D   /   Repeated judgments      10",
        "The missing partner",
        "One sentence tells us who arrived. Another tells us where the envelope went. Four equally likely sentences can still form only two plausible pairs. Independent scores cannot say which pairs they are.",
    )
    y = b.heading(y, "A controlled test of relationships")
    y = b.par(
        y,
        "The reader predicts the possible sets of supporting sentences. Build a second reader with the same probabilities for each sentence at each set size. Preserve the chances of needing two, three or four. Among all distributions meeting those constraints, use the one with maximum entropy.",
    )
    y = b.par(
        y + 4,
        "Individual probabilities matched to within 0.00000000021. The reader with learned links completed 28 more displays. The gain was +0.98 points [0.29, 1.75] after adjustment.",
    )
    table = [["Selection on MultiRC", "First hit", "First full", "All full", "Words"]]
    for method, label in [
        ("fixed", "Fixed words per question"),
        ("protected", "Earlier protection"),
        ("odds_1_100", "Counts and independent odds"),
        ("matched_1_100", "Interactions removed"),
        ("frequency_1_100", "Links and common counts"),
        ("flow_1_100", "Links and predicted counts"),
        ("flow_0_0", "Links without protection"),
    ]:
        r = row("partners_scores_test", method=method)
        table.append([label] + [f"{int(r[k]):,}" for k in ("hits", "small", "views", "words")])
    y = b.table(y + 6, [U - 290, 70, 70, 69, 81], table, height=22, emph=(4, 6), pt=9.0)
    y = b.note(
        y + 15,
        "The same 953 questions and 2,859 displays. The first two columns count questions with at least one source or all sources at the short stop. All full counts complete displays at all stops.",
    )
    y = b.two(
        y + 14,
        (
            "The tradeoff",
            "The proposed reader gained 59 first hits and completed 36 more views than the earlier protection. At the smallest setting it completed 19 fewer.",
        ),
        (
            "The limit",
            "Using common counts nearly tied. Removing protection left 494 opening views blank. This study reused known test outcomes and measured selection quality.",
        ),
    )
    b.stop(y)
    b.foot("PARTNERS.md   /   partners_scores_test.csv   /   partners_balance_test.csv   /   Theory 309-311")
