"""What can be promised when a reader changes its depth or collection?"""

from .layout import BOLD, INK, LINE, MONO, RUST, SLATE, TEAL, L, R, U, row, rows


def rivals(b):
    y = b.section(
        "rivals",
        "F   /   The price of another observation      06",
        "Find the answer. Then choose it.",
        "A model can pay for an answer, see the correct quotation and still return the wrong one. We separated these errors by recording the source and exact boundaries of every candidate.",
        2,
    )
    y = b.heading(y, "Can more flexible windows bring the winner into reach?")
    y = b.par(
        y,
        "An early read may cover a short window. A subsequent read of the same source must be wider. On 10,570 requests, allocate 160 reviewer tokens each on average. A winner here is the answer the eight-read system would return.",
    )
    items = [
        ["Challenger width", "Available", "Delivered", "F1", "Hard F1"],
        ["Selected fixed width", "9,587", "9,403", "84.01", "18.06"],
        ["Full with matched opener", "9,682", "9,443", "83.88", "19.46"],
        ["Variable with price rounding", "9,717", "9,350", "84.14", "23.89"],
        ["Variable, optimize fitted bids", "9,714", "9,349", "84.16", "23.89"],
    ]
    y = b.table(y + 2, [U - 298, 83, 81, 62, 72], items, height=23, emph=(4,))
    y = b.heading(y + 28, "Keep all purchases fixed. Change who gets the final say.")
    y = b.par(
        y,
        "Of the 9,714 winners now available, the original rule missed 365. A new model estimates each rival’s chance of winning at every score. Compare this with selecting the highest score among the latest replies.",
    )
    items = [
        ["Selection after purchase", "Delivered", "Missed", "F1", "Source hit"],
        ["Original", "9,349", "365", "84.16", "89.89%"],
        ["Enforce consistency", "9,414", "300", "84.12", "89.76%"],
        ["Highest latest score", "9,509", "205", "83.74", "89.33%"],
        ["Model with 16 score bins", "9,510", "204", "83.76", "89.29%"],
    ]
    y = b.table(y + 2, [U - 298, 82, 70, 62, 84], items, height=22, emph=(4,))
    y = b.callout(
        y + 15,
        "The choice of target matters",
        "The model matched 161 additional answers. The simple score rule matched 160 more. Against human references the model improved 140 answers and harmed 192. Paying to copy a larger reader can preserve its errors.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "evidence/RADIUS.md   /   evidence/RIVALS.md   /   radius_test.csv   /   rivals_test.csv   /   Theory 295-297"
    )


def witness(b):
    y = b.section(
        "witness",
        "F   /   The price of another observation      07",
        "What can a sample guarantee?",
        "Imagine a fixed queue of questions with eight answers each. We want to disagree with the full reader on at most 1% of the queue, with at most a 5% chance of exceeding that limit.",
        2,
    )
    y = b.two(
        y,
        (
            "How to audit",
            "Freeze an inspection policy. Finish a uniform sample of questions without replacement. Stop the rest at the earliest point that would have found every sampled winner. Pay for every read, including the sample.",
        ),
        (
            "Why the count works",
            "If at most r differences are allowed, a violation means the sample missed all of the r + 1 questions whose winners arrived latest. Count the samples that avoid this group and divide by the number of possible samples.",
        ),
    )
    y = b.heading(y + 15, "How many passages must we read?")
    items = [["Queue", "Questions", "Sample", "Expected reads", "Misses / limit"]]
    for key, tag in [
        ("DROP", "DROP"),
        ("DuoRC.ParaphraseRC", "DuoRC"),
        ("RACE", "RACE"),
        ("RelationExtraction", "Relation extraction"),
        ("TriviaQA-web", "TriviaQA web"),
        ("SearchQA", "SearchQA"),
        ("test", "SQuAD"),
        ("adv", "AdversarialQA"),
    ]:
        r = row("witness_scores_" + key, goal="point", method="feedback_later")
        v = row("witness_replay_" + key, goal="point", method="feedback_later", mode="rows")
        items.append(
            [
                tag,
                f"{int(r['n']):,}",
                r["sample"],
                f"{float(r['calls']):.2f}",
                f"{v['miss']} / {r['limit']}",
            ]
        )
    y = b.table(y, [U - 337, 86, 67, 97, 87], items, height=21.5, emph=(1,), accent=RUST)
    y = b.note(
        y + 14,
        "Expected reads average over samples and include the audit. The last column is one recorded draw per queue. The original task here is search across a collection. The unit is a reply, independent of its length.",
    )
    y = b.callout(
        y + 8,
        "What a failure of a valid procedure looks like",
        "On DROP the seeded draw led to 14 misses. The limit was 12. The chance of exceeding it before sampling was 4.94%. The guarantee describes repeated draws. A specific queue can still exceed the limit.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "evidence/WITNESS.md   /   witness_scores_*.csv   /   witness_replay_*.csv   /   Theory 204-208"
    )


def slider(b):
    y = b.section(
        "slider",
        "F   /   The price of another observation      08",
        "Change the guarantee after reading",
        "Suppose a user decides how precise a response should be only after seeing the first result. Protecting each setting separately creates multiple chances to exceed a limit.",
        2,
    )
    curve = [
        v for v in rows("slider_curve_test") if v["task"] == "SearchQA" and v["policy"] == "exact"
    ]
    assert len(curve) == 9
    y = b.heading(y, "SearchQA   /   Expected reads per request")
    y = b.par(
        y,
        "Inspect 363 of 16,979 queries in full. Every integer limit from 169 through 848 different locations is available. The staircase comes from the number of allowed exceptions in the sample.",
    )
    y += 11
    x0 = L + 27
    x1 = R - 20
    h = 123

    def X(n):
        return x0 + (n - 169) * (x1 - x0) / (849 - 169)

    def Y(c):
        return y + (6 - c) * h / 2.5

    for v in [3.5, 4, 4.5, 5, 5.5, 6]:
        b.label(L, Y(v) + 3, f"{v:.1f}", 8.3, MONO, SLATE)
        b.line(x0, Y(v), x1, Y(v), LINE, 0.6)
    point_list = []
    for r in curve:
        left, right, value = int(r["start"]), int(r["end"]) + 1, float(r["calls"])
        point_list.extend([(X(left), Y(value)), (X(right), Y(value))])
    b.polyline(point_list, TEAL, 2.0)
    for count in (169, 339, 509, 679, 848):
        b.label(X(count), y + h + 14, f"{count}", 8.5, MONO, SLATE, "center")
        b.line(X(count), y + h - 1, X(count), y + h + 4, SLATE)
    b.label(
        (x0 + x1) / 2,
        y + h + 31,
        "Maximum permitted differences from the full reader",
        9.4,
        BOLD,
        INK,
        "center",
    )
    y += h + 56
    y = b.two(
        y,
        (
            "5%, then 2%, then 1%",
            "Expected cost starts at 3.66 passages. Tightening to 2% brings the running total to 4.98, then to 5.62 at 1%. Answer F1 stays near 37. Copying a reader more closely need not improve its answers.",
        ),
        (
            "Protect the whole slider",
            "Count the samples that first fail at any depth. The chance of a violation at some setting was 14.54% to 15.26% under separate checks on eight queues. The joint construction kept it below 5% on each queue.",
        ),
    )
    y = b.callout(
        y + 7,
        "What we can reuse",
        "Across 43,861 questions, moving forward through the price schedules consumed 222,339 passage replies. Recreating earlier views took zero additional replies. The test replays fixed answers. A direct reader can also cache them.",
    )
    b.stop(y)
    b.foot(
        "evidence/SLIDER.md   /   slider_curve_test.csv   /   slider_service_test.csv   /   Theory 289-291"
    )


def continuation(b):
    y = b.section(
        "continuation",
        "F   /   The price of another observation      09",
        "When a read only helps later",
        "A check may be worthwhile because it unlocks another, more valuable check. An optimal solution on a known decision tree lets us test whether a model can learn that reason to continue.",
        2,
    )
    y = b.heading(y, "Work backward from the last possible answer")
    y = b.par(
        y,
        "At each state, calculate the expected credit of reading one more candidate. Subtract its price. Then add the expected net returns of later branches, dropping each losing branch. The price where this sum reaches zero is the highest sensible price to continue.",
    )
    y = b.par(
        y + 3,
        "As the price falls, the slope changes whenever another branch becomes useful. Merging these changes solves the equation exactly on a finite tree. On a 253-state example, a 4,096-step grid still changed three decisions. The exact merge took 0.26 milliseconds against 16.54 for solving at each price.",
    )
    y = b.heading(y + 17, "Does the behavior transfer to unseen collections?")
    y = b.par(
        y,
        "Use 12,933 completed paths to train new priority models. Keep the candidate order fixed. Report expected reviewer calls to recover the full winner within the one-percent agreement allowance. The sample cost is included. Lower is better.",
    )
    items = [
        ["Rule", "TriviaQA web", "SearchQA"],
        ["Previous order", "4.99", "5.48"],
        ["Empirical decision tree", "6.17", "7.05"],
        ["Direct network", "5.06", "5.67"],
        ["Boosted average", "5.03", "5.57"],
        ["Learned monotone field", "5.56", "5.82"],
    ]
    y = b.table(y + 3, [U - 233, 119, 114], items, height=23, emph=(1,))
    y = b.callout(
        y + 13,
        "An exact rule needs accurate inputs",
        "In 5,000 common random assignments the learned field beat the prior rule in 20.9% of draws on TriviaQA web and 34.3% on SearchQA. It cost more in expectation on both. All times above concern the decision tree alone.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "evidence/CONTINUATION.md   /   continuation_grid.csv   /   continuation_scores_*.csv   /   Theory 209-212"
    )


def survey_time(b):
    y = b.section(
        "survey_time",
        "F   /   The price of another observation      10",
        "Does an audited reader save time?",
        "The same 291 questions are checked in full before each protected run. Include building the index, retrieval, selection, all neural reads, decoding and formation of the quotation. Start each arm from 10,000 question strings.",
        1,
    )
    y = b.heading(y, "Reading a collection of 2,067 SQuAD paragraphs")
    items = [["Policy", "Rounds", "Reads", "Total s", "Changes", "F1"]]
    for k, tag in [
        ("full", "Eight each"),
        ("flat3", "Three, unaudited"),
        ("equal", "Equal depth"),
        ("audit", "Earlier feedback"),
        ("cheap_gate", "Early gap rule"),
        ("once", "Two rounds"),
        ("price", "Value prediction"),
        ("field", "Learned field"),
        ("network", "Direct neural rule"),
    ]:
        r = row("survey_live_test", method=k)
        items.append(
            [
                tag,
                r["rounds"],
                f"{int(r['visits']):,}",
                f"{float(r['total']):.2f}",
                r["changed"],
                f"{100 * float(r['f1']):.2f}",
            ]
        )
    y = b.table(y, [U - 337, 60, 74, 68, 72, 63], items, height=23, emph=(9,))
    y = b.note(
        y + 15,
        "The limit is 100 different winners. The early gap rule exceeded it. For each fixed policy, the chance of avoiding all of a specified 101 late questions is 4.989%. The protection does not extend to selecting the cheapest policy afterward.",
    )
    y = b.two(
        y + 15,
        (
            "Three times faster against eight",
            "The direct rule saved 190.60 seconds. Answer F1 moved by +0.052 points, with an interval of -0.066 to +0.170. The assisted index occupied 37.7 MB versus 5.7 MB for the exhaustive system.",
        ),
        (
            "Nearly tied against two rounds",
            "The two fastest audited readers differed by 1.30 seconds. The two-round reader preserved four more winners. Most of the time saving is available without the additional scheduling complexity.",
        ),
    )
    y = b.callout(
        y + 6,
        "The implementation affects the reference",
        "With fixed input shapes, repeating calls and reversing the execution order reproduced the response vectors exactly. Flexible padding changed 35,054 vectors and one winner. An agreement audit needs a fixed reference.",
    )
    b.stop(y)
    b.foot(
        "evidence/SURVEY.md   /   survey_live_test.csv   /   survey_live_test_diff.csv   /   SURVEY-SERVICE.md"
    )
