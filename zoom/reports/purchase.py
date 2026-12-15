"""The value of extra observations, model choices and blocking failures."""

from .charts import interval_plot, track
from .layout import SKY, SLATE, TEAL, U, row


def value(b):
    y = b.section(
        "value",
        "F   /   The price of another observation      01",
        "Two billion replies, 120 jumps",
        "A small reader suggests one quote from each of eight passages. A second reader can check any suggestion. We want to know what its response would be worth before paying for it.",
        2,
    )
    y = b.two(
        y,
        (
            "The apparent cost",
            "For each check, distinguish 15 possible responses using confidence and overlap with the first quote. Even a single purchase of all eight has 15 to the eighth power possible outcomes.",
        ),
        (
            "The reduction",
            "Give the possible true passage a likelihood weight. Under a common distribution for all off-target replies, the normalizing constant cancels. We can now integrate the chance of beating the best unreviewed answer.",
        ),
    )
    y = b.callout(
        y + 4,
        "An exact result under explicit assumptions",
        "With conditionally independent responses, multiply eight individual probabilities at each score threshold. Their product changes at most 8 × 15 times. The area above the current best score is the expected improvement. Actual response errors can be correlated.",
    )
    y = b.heading(y + 29, "What changes if the same budget is spent another way?")
    y = b.par(
        y,
        "On 10,570 questions, 137 options per question share a verifier allowance of 96 tokens each on average. The integral reached 82.50 F1. The bars show its advantage in answer F1 points over other ways to choose work. Brackets are paired 95% intervals.",
    )
    data = []
    for key, desc in [
        ("fixed", "Mix of fixed plans"),
        ("8_tree", "Predict gain directly"),
        ("8_independent", "Add gains separately"),
        ("double", "Previous two stages"),
        ("fixed8", "Eight full checks"),
    ]:
        if key == "fixed":
            rec = row("value_test_frontier", name="8_law", cap=96, metric="f1")
        else:
            rec = row("value_test_diff", group="all", name="8_law", cap=96, ref=key, metric="f1")
        data.append((desc, *(100 * float(rec[k]) for k in ("value", "low", "high"))))
    y = interval_plot(b, y + 12, data, -2, 2, [-2, -1, 0, 1, 2])
    y = b.note(
        y + 4,
        "The fixed mixture is optimized with hindsight for the same mean token spend. Eight full checks use more tokens. The comparison with a prior two-stage policy reverses the gain against fixed work.",
    )
    b.stop(y)
    b.foot(
        "SQuAD   /   evidence/VALUE.md   /   value_test_frontier.csv   /   value_test_diff.csv   /   Theory 148-151"
    )


def adaptive_grid(b):
    y = b.section(
        "adaptive_grid",
        "F   /   The price of another observation      02",
        "Move the sampling points",
        "A rare answer with a large likelihood ratio can stretch a uniform grid. Replacing the score axis with the accumulated chance of exceeding it gives a tighter error bound.",
        2,
    )
    y = b.heading(y, "How often did a coarse calculation change the result?")
    y = b.par(
        y,
        "For each of 10,570 requests, compare a numerical plan with the exact finite calculation on the previous page. Count changes to what is purchased, then changes to the returned address or the review width that supplies the answer.",
    )
    items = [["Intervals", "Plain plans", "New plans", "Plain outputs", "New outputs"]]
    for steps in [1, 4, 16, 64, 256, 1024]:
        recs = [row("value_grid_summary", method=f"{kind}_{steps}") for kind in ("score", "excess")]
        items.append(
            [f"{steps:,}"]
            + [f"{int(r[key]):,}" for key in ("changed", "answers_changed") for r in recs]
        )
    y = b.table(y + 3, [U - 422, 100, 95, 115, 112], items, emph=(6,), height=24)
    y = b.note(
        y + 15,
        "The identical outputs at 1,024 intervals are an observed result. A different collection can have a near tie on a decision boundary. Counting a different plan and counting a different answer give different tests.",
    )
    y = b.two(
        y + 15,
        (
            "Why the bound improves",
            "Use the sum of the individual survival probabilities to measure distance. In these coordinates the integrand increases from at least one divided by the number of checks to at most one. A large rare score can no longer make the error bound arbitrarily large.",
        ),
        (
            "What the clock says",
            "The largest grids represent 1.48 billion intervals over 1,448,090 plans. We used jump points to sum them. Preparing the grid comparison took 0.79 seconds. Integrating the finite distribution directly took 0.38 seconds. Both exclude neural checks.",
        ),
    )
    y = b.callout(
        y + 6,
        "A more precise forecast can still be wrong",
        "On 153 hard questions the exact planner reached 15.09 F1. If its model assigns little chance to a passage that really holds the answer, greater numerical precision can reinforce that mistake.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "value_grid_summary.csv   /   value_grid_times.csv   /   tests/test_offer.py   /   Theory 150 and 153"
    )


def champion(b):
    y = b.section(
        "champion",
        "F   /   The price of another observation      03",
        "What if we cancel a check?",
        "An initial plan commissions expensive checks of a few passages. After each response, choose whether to continue. The buyer can cancel any check. It cannot add a source that the first plan excluded.",
        2,
    )
    y = b.heading(y, "Refine the predicted distribution of reviewer replies")
    y = b.par(
        y,
        "For a fixed price of 0.15 per 128 tokens, merge neighboring score categories before solving the stopping problem. The table counts changes relative to the 16-category model. The same 10,570 questions are used throughout.",
    )
    items = [["Categories", "Plans changed", "Quotes changed", "Tokens saved", "Answer F1"]]
    for k in (1, 2, 4, 8, 16):
        rec = row("contest_replay_test_mesh", role="exact_teacher_primary", bins=k, cap=128)
        items.append(
            [
                str(k),
                f"{int(rec['patterns']):,}",
                f"{int(rec['answers']):,}",
                f"{-int(rec['token_delta']):,}",
                f"{100 * float(rec['f1']):.2f}",
            ]
        )
    y = b.table(y + 3, [U - 417, 106, 113, 106, 92], items, height=23, emph=(4,))
    y = b.heading(y + 30, "How much time did we actually save?")
    y = track(
        b,
        y + 7,
        [
            ("Initial 128-token rule", 46.86, SLATE),
            ("Cancel after observing", 45.33, TEAL),
            ("Earlier adaptive rescan", 43.72, SKY),
        ],
        50,
        wide=166,
    )
    y = b.note(
        y + 2,
        "Live run of 10,000 distinct questions including the collection write. Cancelling cut 1.53 seconds. Answer F1 fell by 0.13 points [0.02, 0.24]. Eight unrestricted full checks took 280.91 seconds.",
    )
    y = b.callout(
        y + 9,
        "A hard limit imposed before the first check",
        "Only nine of the 153 hard questions in the replay had their correct sources on the commissioned list. A better stopping policy has no way to recover the other 144. The next experiment keeps every passage eligible after the first response.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "evidence/CHAMPION.md   /   contest_replay_test_mesh.csv   /   contest_live_test.csv   /   Theory 197-199"
    )


def focus(b):
    y = b.section(
        "focus",
        "F   /   The price of another observation      04",
        "Where does a shorter read help?",
        "We can save work by looking at fewer passages, shortening them before verification or dropping words inside the model. The three interventions have different effects on difficult answers.",
        1,
    )
    y = b.two(
        y,
        (
            "Crop inside the model",
            "The surviving queries can use the full previous set of keys and values at the transition. After the cut they lose access to words outside the region. Keeping 24 tokens after two layers nearly halved the work estimate. Selection F1 fell from 82.16 to 73.74.",
        ),
        (
            "Change which passages to inspect",
            "After a brief look, spend the remaining allowance on the most promising locations. Compared with hiding that first result, answer F1 gained 0.47 points [0.32, 0.63] and 4.89 [2.89, 6.95] for answers far down the initial list.",
        ),
    )
    y = b.heading(y + 16, "End-to-end service for 10,000 questions")
    items = [["Policy and mean allowance", "Seconds", "F1", "Source hit", "Hard F1"]]
    for name, key in [
        ("Eight full reviews", "fixed8"),
        ("Earlier direct exit", "direct_0.015"),
        ("Earlier rule, 160 tokens", "single_160"),
        ("Earlier rule, 112 tokens", "single_112"),
        ("Simple gap, 112 tokens", "scan_gap_primary_112"),
        ("Advance choice, 112 tokens", "scan_overall_strict_112"),
        ("Two stages, 112 tokens", "rescan_adaptive_primary_112"),
        ("Two stages with cut, 96", "rescan_cut_96"),
    ]:
        r = row("focus_live_test", method=key)
        items.append(
            [
                name,
                f"{float(r['seconds']):.2f}",
                f"{100 * float(r['f1']):.2f}",
                f"{100 * float(r['hit']):.2f}%",
                f"{100 * float(r['hard']):.2f}",
            ]
        )
    y = b.table(y, [U - 302, 80, 65, 84, 73], items, height=23, emph=(6,))
    y = b.note(
        y + 15,
        "These clocks include construction. The two comparisons above the table were separate selection and replay tests. Hard F1 here covers 140 cases ranked below third by the cheap reader, within the eight.",
    )
    y = b.callout(
        y + 8,
        "The comparison changes the claim",
        "The highlighted reader was 7.07 times faster than checking all eight passages, 1.09 times faster than the earlier 112-token buyer and 1.05 times faster than a simple gap rule. Its hard-case F1 was 25.79 points below full review.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "evidence/FOCUS.md   /   evidence/SCAN.md   /   focus_live_test.csv   /   focus_audit.csv   /   Theory 160"
    )


def reopen(b):
    y = b.section(
        "reopen",
        "F   /   The price of another observation      05",
        "Give hard questions another chance",
        "Open the first passage, then let all seven other candidates compete for a second round. Each question can spend more than three reads if another one can use fewer.",
        2,
    )
    y = b.heading(y, "The rule behind the allocation")
    y = b.par(
        y,
        "If each candidate has a fixed score and ties are settled consistently, we reproduce the full winner exactly when that winner is in the purchased set. The events that individual passages win are mutually exclusive. Their probabilities add, even when their scores are dependent.",
    )
    y = b.par(
        y + 2,
        "This makes sorting the predicted probabilities optimal for matching a single winner with equal call prices. The argument does not apply when every part of a multi-source answer must be found. A wrong forecast can still omit the winner.",
    )
    y = b.heading(y + 15, "Fresh service on 10,000 requests")
    items = [["Calls allowed", "Seconds", "Changed", "F1", "Hard F1"]]
    for key, name in [
        ("fixed8", "Eight per question"),
        ("open_fixed_response_winner_3", "Three per question"),
        ("open_faithful_2", "Two on average"),
        ("open_faithful_3", "Three on average"),
        ("open_faithful_4", "Four on average"),
        ("single_128", "Earlier 128-token rule"),
    ]:
        r = row("reopening_live_test", method=key)
        changes = (
            int(row("reopening_live_test_matches", method=key, reference="fixed8")["changed"])
            if key != "fixed8"
            else 0
        )
        items.append(
            [
                name,
                f"{float(r['seconds']):.2f}",
                f"{changes:,}",
                f"{100 * float(r['f1']):.2f}",
                f"{100 * float(r['hard']):.2f}",
            ]
        )
    y = b.table(y, [U - 313, 86, 86, 65, 76], items, height=24, emph=(4,))
    y = b.note(
        y + 14,
        "Changed counts a different source or different quote boundaries relative to all eight. Hard F1 uses the 140 cases where the true source is among the eight but ranked below third in the cheap order.",
    )
    y = b.callout(
        y + 8,
        "Agreement and correctness diverge",
        "On a separate replay of 10,570 questions, three calls on average beat the best fixed mix by 3.42 agreement points [2.82, 4.04]. It lost 0.26 answer F1 points [0.11, 0.66] against the mix optimized for F1. Across 3,000 adversarial questions it changed 298 winners.",
    )
    b.stop(y)
    b.foot(
        "evidence/REOPENING.md   /   reopening_live_test.csv   /   reopening_test_hull.csv   /   Theory 200-202"
    )
