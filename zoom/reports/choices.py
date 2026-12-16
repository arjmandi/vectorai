"""Preserve good answers, choose a reply and pay for further reading."""

from .layout import BOLD, INK, LINE, MID, MONO, PALE, RUST, SANS, SKY, TEAL, L, R, U, row

TOPIC = "AA   /   Revising an answer      "
EXITS = "AB   /   Counting and reading in stages      "


def pct(value):
    return f"{100 * float(value):.2f}"


def bound(b):
    y = b.section(
        "answer_bound",
        TOPIC + "01",
        "How much could a revision hurt?",
        "More information sometimes spoils a good answer. If we have both replies but no answer key, can we put a ceiling on the damage from changing the words?",
    )
    y = b.heading(y, "One word changes")
    b.box(L, y, U, 70, PALE)
    for i, (tag, s) in enumerate((("OLD ANSWER", "June Monday"), ("NEW ANSWER", "June Tuesday"))):
        x = L + 18 + i * U / 2
        b.label(x, y + 21, tag, 9.4, MONO, TEAL if not i else SKY)
        b.label(x, y + 50, s, 16, BOLD, INK)
    y = b.par(
        y + 94,
        "Word F1 counts the words an answer shares with the reference, counting repeated words up to their common number of copies. Divide twice this count by the sum of the two lengths. A blank answer here is worth zero.",
    )
    items = [
        ["Suppose the answer key says", "Old score", "New score", "Loss"],
        ["June Monday", "100.00", "50.00", "50.00"],
        ["Monday", "66.67", "0.00", "66.67"],
        ["Tuesday", "0.00", "66.67", "-66.67"],
    ]
    y = b.table(y + 6, [U - 236, 83, 83, 70], items, emph=(2,), height=25)
    y = b.par(
        y + 20,
        "The worst possible loss is exactly 66.67 points. A shorter reference can make the original word that disappears much more important.",
    )
    y = b.heading(y + 13, "Why this can be checked without a vocabulary")
    y = b.par(
        y,
        "A worst-case reference can always be made from a subset of the old words, counting repeats. At each possible size, find the selection with the smallest overlap with the new answer. Only partially matched repeated words need a special calculation.",
    )
    y = b.callout(
        y + 9,
        "What a guarantee cannot tell us",
        "“Mira lent Jo money” and “Jo lent Mira money” have the same words. F1 cannot see that the lender has changed. A promise about this score does not establish truth.",
        warm=True,
    )
    y = b.note(
        y + 17,
        "On 17,580 realized changes, one minus the agreement of the replies understated the sharp bound 9,619 times. In 60 cases it even understated the observed loss against the actual answer key.",
    )
    b.stop(y)
    b.foot(
        "DAMAGE.md   /   THEORY.md §§546-548   /   damage_edges.csv   /   Independent enumeration in test_damage.py"
    )


def pause(b):
    y = b.section(
        "firststop",
        TOPIC + "02",
        "When can the model stop answering?",
        "Once a real answer appears, a guarantee of zero loss forbids any change in its word counts. We can keep expanding the evidence and stop generating replies.",
        1,
    )
    y = b.heading(y, "The smallest possible price of a change")
    y = b.par(
        y,
        "If the current answer contains n words, adding a word costs at least 1 / (2n + 1) in the worst case. This minimum is attainable. Removing or replacing a word can cost even more. If every future reply must stay below that limit, no later call can produce an allowed change.",
    )
    y = b.two(
        y + 10,
        (
            "Four words",
            "The smallest possible price is 11.11 points. A ten-point limit leaves the answer fixed.",
        ),
        ("Five words", "The price falls to 9.09 points. A further generation might now be useful."),
    )
    y = b.heading(y + 16, "What each policy cost in the recorded calls")
    items = [["Rule", "Calls", "Seconds", "Search F1", "Given F1"]]
    for k, label in [
        ("initial", "First reply"),
        ("final", "Last reply"),
        ("until_known", "First non-abstention"),
        ("stop_0", "Guarantee zero loss"),
        ("stop_10", "Allow ten points"),
        ("update", "Always update"),
    ]:
        g = row("pause_summary", family="given", rule=k)
        d = row("pause_summary", family="found", rule=k)
        items.append(
            [
                label,
                f"{float(d['calls']):.2f}",
                f"{float(d['seconds']):.2f}",
                pct(d["f1"]),
                pct(g["f1"]),
            ]
        )
    y = b.table(y, [U - 286, 55, 72, 80, 79], items, emph=(4,), height=23, pt=9.35)
    y = b.note(
        y + 14,
        "Calls and seconds refer to 1,366 searches at 256, 512 and 1,536 words. Given F1 uses 464 questions at one through four supplied passages, averaging the 24 orders. Time excludes setup, retrieval and selection.",
    )
    y = b.callout(
        y + 8,
        "An inexpensive promise with a tradeoff",
        "The strict rule cut recorded search time by a factor of six, tying a simple stopping rule. With supplied passages, it gave up 11.74 F1 points compared with using the last reply.",
        warm=True,
    )
    y = b.heading(y + 24, "Why does a looser promise cost more?")
    y = b.par(
        y,
        "Knowing that a change might fit the limit leaves the option open. To learn whether the next reply qualifies, we may have to generate it. On search, allowing ten points cost 10.79 seconds per question and changed the mean score by less than 0.01 points.",
    )
    b.stop(y)
    b.foot(
        "PAUSE.md   /   pause_summary.csv   /   pause_effects.csv   /   All policies retain the source passages."
    )


def result(family, method, stage=None):
    if stage is None:
        stage = 3 if family == "found" else 4
    return row("jury_scores", family=family, method=method, prefix=stage)


def jury(b):
    y = b.section(
        "choose_reply",
        TOPIC + "03",
        "Is the new answer any better?",
        "A model that sees the actual replies can decide which one to keep. On searches, this raised final F1 by 2.79 points and more than halved the number of questions that suffered a decline.",
        0,
    )
    y = b.heading(y, "Mean score and the chance of any step backwards")
    items = [["Method", "Search F1", "Decline", "Given F1", "Decline"]]
    for k, s in (
        ("latest", "Latest reply"),
        ("consensus", "Highest agreement"),
        ("single", "Score one answer"),
        ("pair", "Score a pair directly"),
        ("project_difference", "Corrected differences"),
        ("keep_5", "Switch above five points"),
        ("oracle", "Best with the answer key"),
    ):
        a = result("found", k)
        c = result("given", k)
        items.append([s, pct(a["f1"]), pct(a["falls"]) + "%", pct(c["f1"]), pct(c["falls"]) + "%"])
    y = b.table(y, [U - 295, 79, 69, 76, 71], items, emph=(5,), height=25, pt=9.2)
    y = b.note(
        y + 14,
        "Search uses three real replies per question. Given uses the four supplied passages in stages. Hold out each of 19 books and train the selector on the other 18. The two panels can share questions.",
    )
    y = b.heading(y + 16, "The change on individual searches")
    y = b.two(
        y,
        (
            "Always show the latest",
            "435 ended better than the first reply. 402 ended worse. A total of 643 took a step backwards at some point.",
        ),
        (
            "Learn which reply to keep",
            "370 ended better. 194 ended worse. The number with any decline fell to 248, including temporary declines.",
        ),
    )
    y = b.callout(
        y + 8,
        "The comparison that matters",
        "The simpler model that scored each answer alone was slightly ahead on search. The difference method led with supplied passages. Neither lead was conclusive. Both used all the generation calls.",
    )
    y = b.note(
        y + 17,
        "Exact match on searches rose from 8.78% to 10.32% using corrected differences. The estimated contradiction rate barely moved, from 29.57% to 29.40%. Requiring five points raised that rate to 31.24%.",
    )
    b.stop(y)
    b.foot(
        "JURY.md   /   jury_scores.csv   /   jury_works.csv   /   Each selection sees only the replies already purchased."
    )


def differences(b):
    y = b.section(
        "consistent_replies",
        TOPIC + "04",
        "The differences should add up",
        "Three answers give us three comparisons. If we know how much the second improves on the first and the third improves on the second, we already know the third comparison.",
        0,
    )
    y = b.heading(y, "Three estimated changes, in F1 points")
    y = b.table(
        y,
        [U - 276, 92, 92, 92],
        [
            ["Estimation", "1 to 2", "2 to 3", "1 to 3"],
            ["Learn each difference", "+3", "+6", "+3"],
            ["Fit one value per answer", "+1", "+4", "+5"],
        ],
        emph=(2,),
        height=26,
    )
    y = b.par(
        y + 22,
        "The original estimates disagree by six points. The least-squares fit shares this discrepancy among all three comparisons. One more correction imposes every possible loss limit from the words themselves.",
    )
    y = b.callout(
        y + 9,
        "Two proven reductions in squared error",
        "The first step removes the part that cannot come from any scalar score. The second moves to the nearest values that obey the limits. Both help or tie against every possible reference, averaged over pairs.",
    )
    y = b.heading(y + 24, "How much of the prediction error did that remove?")
    items = [["Root mean squared error in points", "Search", "Supplied"]]
    for k, s in (
        ("field", "Original predictions of change"),
        ("difference", "Fit one value per answer"),
        ("project_difference", "Enforce possible loss limits"),
        ("project_pair", "Same limits on direct grade predictions"),
    ):
        items.append(
            [
                s,
                *[
                    pct(row("jury_errors", family=f, method=k, prefix=i)["rmse"])
                    for f, i in (("found", 3), ("given", 4))
                ],
            ]
        )
    y = b.table(y, [U - 168, 82, 86], items, emph=(3,), height=24, pt=9.25)
    y = b.par(
        y + 22,
        "Removing an inconsistency cannot guarantee we choose the right reply. The loss limits changed final F1 by -0.06 points in search and +0.003 with supplied excerpts. Both intervals include zero.",
    )
    y = b.note(
        y + 10,
        "Against always updating, the gains were +2.79 [1.26, 4.16] and +0.94 [0.05, 1.81]. The 95% limits adjust for twelve contrasts, conditional on fitted predictions. We sampled whole books together 20,000 times.",
    )
    b.stop(y)
    b.foot(
        "THEORY.md §§549-550   /   jury_errors.csv   /   jury_project.csv   /   jury_effects.csv"
    )


def tally(b):
    y = b.section(
        "count_names",
        EXITS + "01",
        "Count first, then locate the answers",
        "Which witnesses gave evidence? Several plausible quotations may all refer to one witness. A separate estimate of how many answers to expect can change which names the reader returns.",
        0,
    )
    y = b.two(
        y,
        (
            "Location forecast",
            "Estimate where an answer can begin and end. Sum over lists of disjoint quotations. Allow the list to be empty.",
        ),
        (
            "Count forecast",
            "From the same hidden states, predict zero, one, two or at least three annotated intervals. Then combine the two estimates.",
        ),
    )
    y = b.callout(
        y + 8,
        "What a repeated name is worth",
        "Compute the probability that a name occurs at least once. Count its first appearance in each possible list. Give it a fixed source address and a price at which it enters the answer.",
    )
    y = b.heading(y + 26, "What happens when the user asks for more?")
    items = [["Price", "Names", "New hits", "New errors", "Exact F1", "Partial F1", "Sets right"]]
    for k, c in (("strict", "0.575"), ("center", "0.450"), ("wide", "0.325")):
        d = row("tally_scores", method="count12", scope="expanded", level=k)
        delta = (
            row(
                "tally_zoom",
                method="count12",
                before="strict" if k == "center" else "center",
                after=k,
            )
            if k != "strict"
            else None
        )
        items.append(
            [
                c,
                f"{int(d['n_output']):,}",
                delta["new_hits"] if delta else "-",
                delta["new_wrong"] if delta else "-",
                pct(d["em_f1"]),
                pct(d["overlap_f1"]),
                f"{int(d['sets']):,}",
            ]
        )
    y = b.table(y, [U - 442, 65, 68, 81, 75, 78, 75], items, emph=(2,), height=27, pt=9.4)
    y = b.note(
        y + 13,
        "The expanded MultiSpanQA public validation set contains 1,959 questions. Both exact and partial F1 pool answers over the set. A matching empty reply earns one hit but has no displayed name.",
    )
    y = b.heading(y + 15, "Every earlier name and address survived")
    y = b.par(
        y,
        "The first price cut completed 19 sets and spoiled seven. The next completed six and spoiled 30. A longer list improved recall from 67.52% to 71.65%. Of 349 names added, only 133 were correct.",
    )
    y = b.callout(
        y + 9,
        "A real limit on semantic zoom",
        "The interface can guarantee that an earlier quotation stays where it was. It cannot guarantee that the next one belongs in the list. We did not need another neural read to change the price.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "TALLY.md   /   tally_scores.csv   /   tally_zoom.csv   /   All names are counted after normalization."
    )


def comparisons(b):
    y = b.section(
        "count_accuracy",
        EXITS + "02",
        "Which part improved the answers?",
        "The larger reader gained 4.24 exact F1 points over our earlier MiniLM. A fairer test of the count estimate keeps every neural weight and every location score fixed.",
        0,
    )
    y = b.heading(y, "The same 1,959 questions, with 653 asking for several answers")
    items = [["Rule", "All", "Multiple", "Gain on all, with 95% limits"]]
    for k, tag in (
        ("count12", "Both forecasts"),
        ("ablate12", "Ignore the count head"),
        ("ordinary12", "Also refit thresholds"),
        ("head12", "Classifier sets count"),
        ("path_free", "Highest scoring list"),
        ("mini", "Earlier MiniLM"),
        ("paper", "Released specialist"),
    ):
        a, c = [
            row("tally_scores", method=k, level="center", scope=g) for g in ("expanded", "multi")
        ]
        diff = "-"
        if k != "count12":
            v = row("tally_effects", scope="expanded", other=k)
            diff = f"+{pct(v['difference'])}   [{pct(v['low'])}, {pct(v['high'])}]"
        items.append([tag, pct(a["em_f1"]), pct(c["em_f1"]), diff])
    y = b.table(y, [U - 291, 50, 67, 174], items, emph=(1,), height=25, pt=9.4)
    y = b.note(
        y + 15,
        "Exact F1 in points. Each gain subtracts the row from the first line. Intervals use 10,000 paired passage resamples and adjust for ten planned contrasts. Recalibration used 1,574 training-reserve questions.",
    )
    y = b.heading(y + 17, "The specialist is still stronger on lists")
    y = b.par(
        y,
        "On multiple answers we lost 4.70 points [1.47, 8.13] to the available SpanQualifier model. It struggled with empty and single-answer questions. It also used different supervision and truncation. These validation scores cannot be read as an official leaderboard result.",
    )
    y = b.callout(
        y + 8,
        "What else changed?",
        "We started with RoBERTa base and trained 85.5 million parameters on 14,116 questions. Even the location-only controls shared count supervision. We isolated the effect of using the extra prediction at inference.",
    )
    y = b.note(
        y + 15,
        "On the 1,691 questions with passages absent from expanded training, the combined reader scored 70.70, versus 68.91 for recalibrated locations and 66.55 for MiniLM.",
    )
    b.stop(y)
    b.foot(
        "TALLY-CHOICE.md   /   tally_effects.csv   /   tally_public.csv   /   One training run with four passes."
    )


def schedule(b):
    y = b.section(
        "further_layers",
        EXITS + "03",
        "Buying the next four layers",
        "We can return a list at layer four, eight or twelve. Each continuation lets the model reconsider its answer. The first continuation also tells us whether the final four layers may help.",
        2,
    )
    y = b.heading(y, "An example with equally likely outcomes")
    b.box(L, y, U, 81, PALE)
    x = L + 14
    b.label(x, y + 21, "AFTER LAYER FOUR", 8.8, MONO, TEAL)
    b.label(x, y + 46, "Expected gain of 1", 11.6, BOLD, INK)
    b.label(x, y + 65, "for buying the next step", 9.6, SANS, MID)
    for j, (tag, color) in enumerate(
        (("Stop if the last step offers 0", SKY), ("Buy if it offers 4", TEAL))
    ):
        yy = y + 25 + 34 * j
        b.line(L + 195, y + 41, L + 247, yy - 3, LINE, 1.8)
        b.label(L + 263, yy, tag, 10.05, BOLD, color)
    y = b.par(
        y + 105,
        "At a price of two per step, the first costs one more than it gives us. With probability one half the second gives a net two. The expected surplus just covers the first deficit. We could pay only 1.5 per step if we committed to both in advance.",
    )
    y = b.callout(
        y + 10,
        "The entry price",
        "Add the immediate gain to the expected positive excess of the next offer over the price. Set the result equal to the price. Each offer is in units of predicted benefit per unit of work.",
    )
    y = b.heading(y + 24, "Parallel calls with the same sequential decisions")
    y = b.par(
        y,
        "Begin with a group of new reads that the serial rule would reach even if every one of them earned another step. Reveal those prices together. Continue until the queue runs out of credit or positive offers.",
    )
    y = b.two(
        y + 10,
        (
            "What we proved",
            "With the specified forecasts, logarithmically many parallel rounds suffice. No choice may depend on the result of an unpaid read.",
        ),
        (
            "What we checked",
            "Four queues of up to 512 requests needed eight rounds each to reveal 1,186 offers. Hiding every unseen result left the decisions unchanged.",
        ),
    )
    y = b.note(
        y + 7,
        "The count excludes the initial read and terminal replies. The bound on lost reward additionally assumes correct conditional forecasts for a linear reward. It does not bound errors in actual F1.",
    )
    b.stop(y)
    b.foot(
        "RUNGS.md   /   THEORY.md §§531-534   /   rungs_charges.csv   /   Serial and batched acquisition checks."
    )


def depth(b):
    y = b.section(
        "depth_cost",
        EXITS + "04",
        "How far does half the work take us?",
        "At half the token-layer allowance, directing extra work to selected questions beat the best fixed mixture by 7.67 F1 points. It still fell 10.39 points short of reading everything.",
        2,
    )
    y = b.heading(y, "Exact F1 versus share of full depth")
    x = L + 82
    width = U - 132
    for i, c in enumerate((40, 50, 60, 70, 80)):
        xx = x + width * i / 4
        b.label(xx, y + 2, str(c), 8.6, MONO, MID, "center")
        b.line(xx, y + 9, xx, y + 149, LINE, 0.6)
    y += 18
    colors = (SKY, TEAL, RUST)
    for j, budget in enumerate((400, 500, 625, 750, 875)):
        d = row("rungs_frontier", size=512, budget=budget)
        lim = row("rungs_limits", budget=budget, rule="matched")
        vals = [float(d["fixed"]), float(d["achieved"]), float(lim["exact"])]
        xx = [x + width * (v - 0.4) / 0.4 for v in vals]
        yy = y + j * 30
        b.label(L, yy + 3, f"{100 * float(d['fraction']):.2f}%", 9.7, BOLD if j == 1 else SANS, INK)
        b.line(xx[0], yy, xx[2], yy, LINE, 2.4)
        for t, (pos, color) in enumerate(zip(xx, colors, strict=True)):
            h = 6 if t != 1 else 8
            b.box(pos - h / 2, yy - h / 2, h, h, color)
        b.label(R, yy + 3, pct(vals[1]), 9.6, MONO, TEAL, "right")
    y += 157
    for offset, label, color in zip(
        (0, 134, 268),
        ("Best fixed mix", "Adaptive", "With answer key and fractional work"),
        colors,
        strict=True,
    ):
        b.box(L + offset, y - 7, 7, 7, color)
        b.label(L + offset + 13, y, label, 8.75, SANS, color)
    y = b.note(
        y + 22,
        "Right column gives the adaptive score. Each unit is one input token for four layers. The fixed mixture can use validation grades to pick its mix, but must assign depths independently of the question.",
    )
    y = b.heading(y + 16, "What the reader did at half the allowance")
    y = b.par(
        y,
        "It stopped at four layers for 773 questions, eight for 1,165, and twelve for only 21. Predicting the immediate gain alone tied at 61.05. Prioritizing uncertainty scored 57.68. Even a simple policy spending nearly everything on the middle layer scored 61.20.",
    )
    y = b.callout(
        y + 8,
        "The weak first exit is expensive",
        "Layer four alone got 35.41 F1. Layer eight reached 68.99 and the full reader got 71.45. Three quarters was the first tested allowance that put the adaptive score within a point of full depth.",
        warm=True,
    )
    y = b.note(
        y + 17,
        "This replays 1,959 validation decisions using measured input lengths with future observations hidden. Real elapsed time also depends on batching, padding, memory traffic and prediction overhead.",
    )
    b.stop(y)
    b.foot(
        "RUNGS.md   /   rungs_frontier.csv   /   rungs_limits.csv   /   rungs_effects.csv   /   Queue size up to 512."
    )
