"""Which gaps prevent a reading list from becoming a complete answer?"""

from .layout import BOLD, DARK, LINE, MID, MONO, RUST, TEAL, L, R, U, row

TOPIC = "Q   /   Assembling the answer      "


def _reading(panel, key, subset="primary", **extra):
    return row(panel, method=key, subset=subset, mode="single", cap=1024, **extra)


def _values(r):
    return [f"{float(r[v]):.2%}" for v in ("complete", "fraction")] + [r["hits"]]


def roles(b):
    y = b.section(
        "roles",
        TOPIC + "01",
        "Which clue is missing?",
        "A question can ask who sent a letter, who received it and what happened next. Four highly ranked paragraphs might all describe the sender. A useful reader should ask what the passages can explain together.",
        0,
    )
    y = b.heading(y, "One equation for many combinations")
    y = b.par(
        y,
        "Divide the question into four overlapping parts. The small reader gives each of 512 passages a vote for each part. An equation tracks all 16 subsets of parts that different passages can cover. A derivative gives the probability that a particular paragraph participates.",
    )
    y = b.par(
        y + 4,
        "On 17 of 19 books the aligned parts raised the average log probability of the true set compared to giving each part the same vote. We then asked the reader to reveal 1,024 words in whole paragraphs. Would it actually bring back the missing evidence?",
    )
    y = b.heading(y + 17, "Evidence found without consulting a second reader")
    tab = [["Reader", "Complete", "Coverage", "Count"]]
    for k, label in (
        ("baseline", "Earlier word-pair scorer"),
        ("faces_relative", "Small reader, plain order"),
        ("tied_dynamic", "All four parts identical"),
        ("broken_dynamic", "Randomly misaligned parts"),
        ("roles_dynamic", "Aligned parts, update as we read"),
        ("roles_marginal", "Aligned parts, fixed probability"),
        ("original_relative", "Full encoder, plain order"),
    ):
        tab.append([label, *_values(_reading("role_test_outcomes", k))])
    y = b.table(y, [U - 236, 83, 86, 67], tab, emph=(5,), height=23)
    y = b.note(
        y + 15,
        "Complete gives the percentage of requests with all evidence. Coverage credits individual sources. Both rates weight each of 19 books equally. Count pools the 1,861 gradeable requests. The remaining 92 arrived too, including another edition and requests with missing source alignments.",
    )
    y = b.callout(
        y + 12,
        "Predicting a set and finding it are different tests",
        "Updating the decision after each new passage produced four extra completions over the plain order. A fixed priority found two more than the updating rule. A quarter of a question is a rough clue to meaning. We still have no reliable gain in the actual choice.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "evidence/ROLES.md   /   role_test_outcomes.csv   /   role_test_math.csv   /   Theory 439-445"
    )


def influence(b):
    y = b.section(
        "influence",
        TOPIC + "02",
        "Can a second opinion travel?",
        "A second reader checks the question against a passage in detail. What should its response tell us about another paragraph that mentions the same people and places? We allowed each paid response to change the scores of other passages.",
        2,
    )
    y = b.heading(
        y,
        "Keep what the reviewer told us separate from what we infer",
        "Each passage connects to a selection of up to 48 recurring words. An observation can travel across a word to a related passage and repeat. We solve the equilibrium on the word side. Before ranking, subtract the signal each address sends back to itself.",
    )
    tab = [["Reading rule", "Checks", "Complete", "Coverage", "Count", "Four"]]
    for k, label in (
        ("plain_0", "First reader"),
        ("paid_64", "Update reviewed only"),
        ("local_64", "Local correction"),
        ("one_64", "One step"),
        ("field_64", "All path lengths"),
        ("broken_64", "Misplaced signals"),
        ("field_96", "All paths, more checks"),
    ):
        v = _reading("influence_test_outcomes", k)
        tab.append(
            [label, v["depth"], *_values(v), _reading("influence_test_outcomes", k, "four")["hits"]]
        )
    y = b.table(y + 8, [U - 333, 61, 79, 80, 61, 52], tab, emph=(3, 5), height=23, pt=9.35)
    y = b.note(
        y + 14,
        "The local correction gets each address's own observations and shared summaries of the reviews. Four counts complete requests among 480 needing four sources. The other columns describe the same 1,024-word task and 19 works as on the preceding page.",
    )
    y = b.two(
        y + 17,
        (
            "What helped",
            "At 64 checks the local correction raised complete requests from 679 to 751. The gain was strongest when fewer sources were needed. A contextual ranker with 96 checks still led with 43.17% complete evidence.",
        ),
        (
            "What did the longer paths add?",
            "The field trailed the local correction by 0.84 points. The adjusted interval was -2.54 to +0.33. On the four-source task it gained five and lost five against the unreviewed reader.",
        ),
    )
    y = b.par(
        y + 15,
        "These experiments change the meaning of the response at fixed addresses. The next comparison changes which observations we buy, while holding the interpretation fixed.",
    )
    b.stop(y)
    b.foot(
        "evidence/INFLUENCE.md   /   influence_test_outcomes.csv   /   influence_test_paired.csv   /   Theory 446-448"
    )


def scatter(b):
    y = b.section(
        "scatter",
        TOPIC + "03",
        "What is one more check worth?",
        "We obtained a second opinion on all 999,936 pairs of questions and candidate passages. The policy sees a response only after paying for it. To test that restriction, we changed the hidden entries in 280 runs. Every decision was unchanged.",
        2,
    )
    y = b.heading(
        y,
        "Buy observations for the whole queue",
        "Pay first for eight checks per question. Share the remaining token budget across up to 32 requests from the same book. The equation estimates what each new observation could change in the best available display as more of its competitors become known.",
    )
    tab = [["Policy", "Checks", "Tokens", "Complete", "Coverage", "Count"]]
    for k, label in (
        ("bins_8", "Eight only"),
        ("bins_64", "First 64"),
        ("cheap_64", "Shortest inputs"),
        ("prior_64", "Prior per token"),
        ("local_64", "Initial value"),
        ("integral_64", "Integrated value"),
        ("local_update_64", "Initial value twice"),
        ("update_64", "Integral twice"),
        ("broken_64", "Shuffled prices"),
        ("bins_512", "All candidates"),
    ):
        v = _reading("scatter_test_outcomes", k)
        bill = row("scatter_test_bills", method=k)
        tab.append(
            [label, f"{float(bill['checks']):.2f}", f"{float(bill['tokens']):,.0f}", *_values(v)]
        )
    y = b.table(y + 8, [U - 350, 62, 70, 79, 80, 59], tab, height=21, emph=(8, 10), pt=9.35)
    y = b.note(
        y + 14,
        "Token and check averages include all 1,953 arrivals. Quality uses the 1,861 gradeable questions. The two-stage rules decide again after spending half the optional budget. The earlier local correction used a different interpretation of the reviewer's score.",
    )
    y = b.callout(
        y + 11,
        "At 17.18% of the full token cost",
        "The two-stage reader found 741 of the 742 complete sets reached by exhaustive scoring. The simpler rule changing prices twice found the same 741. The earlier local correction found 751 with 64 checks. How we interpret the reviews matters more here than how precisely we price them.",
    )
    b.stop(y)
    b.foot(
        "evidence/SCATTER.md   /   scatter_test_bills.csv   /   scatter_test_outcomes.csv   /   Theory 449-451"
    )


def subjects(b):
    y = b.section(
        "subjects",
        TOPIC + "04",
        "What did earlier questions teach us?",
        "A series of requests about a book can return to the same person or place. Without seeing any earlier answer, could the reader remember a few likely subjects and find the next piece of evidence more easily?",
        1,
    )
    y = b.heading(y, "A small state for a large set of possibilities")
    y = b.par(
        y,
        "Choose five active terms from 320 recurring names and phrases. Over 27 billion sets are possible. Our restricted family needs just 320 strengths. After each question we adjust the strengths to preserve the estimated chance that each term is active.",
    )
    y = b.par(
        y + 4,
        "The next forecast uses this state and the new question. A simple alternative accumulates earlier subject predictions and uses their mean. The sequence is artificial. Queries are ordered by a hash of the text and the history resets at each book.",
    )
    tab = [["Use of history", "First", "First five", "Complete", "Coverage", "Count"]]
    for k, label in (
        ("names", "Name features"),
        ("cold", "Current question"),
        ("mean", "Running mean"),
        ("posterior", "Mean after updating"),
        ("set", "Five active subjects"),
        ("single", "Just one iteration"),
        ("broken", "Misplaced history"),
    ):
        key = k + "_64"
        z = row("subjects_test_terms", method=key, seed=0, subset="primary")
        tab.append(
            [
                label,
                f"{float(z['top1']):.2%}",
                f"{float(z['top5']):.2%}",
                *_values(_reading("subjects_test_outcomes", key, seed=0)),
            ]
        )
    y = b.table(y + 9, [U - 347, 59, 71, 78, 79, 60], tab, height=23, emph=(5,))
    y = b.note(
        y + 14,
        "First and First five measure recovery of the original question writer's keyword. It was in the dictionary for 86.70% of requests, averaging by book. All rows use 64 paid checks for the final 1,024-word display.",
    )
    y = b.callout(
        y + 11,
        "Increased precision rarely changed a decision",
        "Projection took 22.24 iterations on average. Its largest discrepancy in term probability was below one part in ten billion. It added just one complete answer over a single step and tied the running mean. The original reader without this subject signal found 751 complete sets.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "evidence/SUBJECTS.md   /   subjects_test_terms.csv   /   subjects_test_outcomes.csv   /   Theory 459-463"
    )


def oracle(b):
    y = b.section(
        "subject_oracle",
        TOPIC + "05",
        "Give the reader the right subject",
        "The first keyword used to generate a four-source question frequently appears in every supporting passage. We gave the evaluator that keyword, including terms our dictionary missed. What limitation could it overcome?",
        0,
    )
    y = b.heading(y, "The 480 questions requiring four sources")
    chart = [
        ("All 512 candidates", "all_shortlist", MID),
        ("Can fit in 1,024 words", "unconstrained", DARK),
        ("Best split, fixed orders", "two_lists", TEAL),
        ("Matches first", "matches_first", TEAL),
        ("Original order", "original", RUST),
    ]
    for label, key, color in chart:
        v = row("subjects_oracle", method=key, subset="four")
        n = int(v["hits"])
        b.label(L, y + 12, label, 9.3, limit=146)
        b.box(L + 153, y + 1, 295, 14, LINE)
        b.box(L + 153, y + 1, 295 * n / 480, 14, color)
        b.label(R, y + 12, str(n), 10, MONO, color, "right")
        y += 25
    y = b.note(
        y + 10,
        "Complete sets out of 480. The first line ignores word cost. The next lets the answer key choose any paragraphs. The final three keep the relative order within matching and nonmatching passages.",
    )
    y = b.heading(y + 19, "Why does the best split bound all such orders?")
    y = b.par(
        y,
        "Imagine any way of merging two ranked lists while keeping each internal order. Read until the budget runs out, skipping passages that do not fit. Record how much each list actually spent. Now replay each list alone with exactly its share of the bill.",
    )
    y = b.par(
        y + 4,
        "Every chosen paragraph still fits. Every skipped paragraph has at most as much free space as it had in the original run. The same choices therefore recur. Giving the evaluator even more freedom to choose both budgets can only improve its best result.",
    )
    y = b.callout(
        y + 12,
        "218 feasible answers require a different order within a group",
        "Out of 250 feasible completions, the best possible split permits just 32. A better guess at the subject alone cannot reach the rest under this rule. The reader needs to distinguish passages about the same subject.",
    )
    b.label(
        L,
        y + 23,
        "This diagnostic uses the answer key. Neither of the two upper bounds is a deployable reader.",
        9.1,
        BOLD,
        TEAL,
        limit=U,
    )
    b.stop(y + 23)
    b.foot(
        "evidence/SUBJECTS.md   /   subjects_oracle.csv   /   SUBJECTS-ORACLE.md   /   Theory 464"
    )
