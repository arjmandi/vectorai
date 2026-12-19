# Can we give every unread passage a forecast?

[Question](../DEFER.md) · [Proofs](../THEORY.md#809-commuting-the-choice-of-a-reader-with-the-construction-of-a-forecast) · [Replay](../REPRODUCE.md#ja-delay-phrase-computation-for-both-observed-and-unobserved-locations) · [Validation choices](../results/defer_validation.csv) · [All test counts](../results/defer_summary.csv)

**The selected policy more than halved neural input against the previous adaptive reader. Its advantage against the cheapest qualifying fixed reader was 1.61×.** It needed 698,283 input tokens for 1,800 questions on 60 books. It recovered a complete supporting phrase in 2,713 of the 5,400 displays. This is 23 fewer than the earlier adaptive method and 29 more than reading the first four candidates in the learned order. All previously shown words survived expansion.

## What changed in the equation

A word location offers potential credit toward showing a complete quotation. The display solver needs both the amount of credit and where it goes. The old approach could be forced to ask for a neural score just to rule out one possible competitor. A [lower bound](VETO.md) showed that a cleverer order alone has little room left under that requirement.

We now give **every** region a point estimate, using the earlier search score for those we elect to leave unread. A paid region still uses a neural response and the previous two-unit allowance. Asking which pieces of evidence to display under these mixed estimates is a different optimization problem. Its answer need not be the same as if we had read everything.

The second change is exact. Each region has a known total credit allowance. Before locating its possible quotations, we can grant this whole allowance to any view overlapping the region. Solve for the best nested windows with these optimistic credits. Expand the phrase predictions only where they could have contributed to that winner, and repeat. When no such credit is still in play, the result must be the same as expanding every region. This protects the **chosen mixed prediction**. We checked all 64,800 decisions, including three variable policies and 33 fixed counts per question. All returned the same starts and integer scores as the independent eager calculation for the corresponding purchased set.

For the selected method, the solver used **7,477 of 57,600** detailed phrase forecasts. Of these, 3,273 came from neural observations and 4,204 from syntax and query features. Another 1,211 neural observations helped decide what to read or how much credit was available without needing their individual phrase distributions. The cost of those neural observations is included.

## What the choices knew

We kept the initial ranking and the existing model from the [earlier study](GUTEN-INSPECTION.md). All three policies read at least one candidate and at most eight after tuning the range on 16 validation books. There were 480 validation questions and 1,440 views. The full model found 707 complete phrases. We required at least 700 for selection. The lowest-input fixed count clearing this threshold on validation was five, with 702 hits and 375,288 tokens.

| Variable policy | When it decides | Gap | Validation hits | Validation input |
|---|---|---:|---:|---:|
| Initial | Once, before any reply | 2.25 | 705 | 274,401 |
| Second | Once more after the first reply | 1.25 | 700 | 197,378 |
| **Next** | After every observation | 1.50 | 700 | 184,954 |

In the last rule, stop when the next initial score falls more than 1.50 below the strongest capped score observed. Each comparison uses only already observed numbers. This policy won on validation. The [choices](../DEFER-CHOICE.sha256) were fixed before making new test decisions. The same 60 books had already been used for earlier diagnostics and for grading the fixed controls.

## Which transfers survived?

| Policy | Paid reads | Joint tokens | Complete at 48 | 112 | 224 | All | Change from full, points |
|---|---:|---:|---:|---:|---:|---:|---:|
| Earlier exact adaptive | 10,312 | 1,609,839 | 669 | 947 | 1,120 | 2,736 | 0 |
| Initial | 6,354 | 990,542 | 662 | 940 | 1,111 | 2,713 | −0.43 |
| Second | 4,719 | 735,660 | 663 | 941 | 1,121 | **2,725** | −0.20 |
| **Next** | **4,484** | **698,283** | 658 | 937 | 1,118 | **2,713** | −0.43 |
| No neural calls | 0 | 0 | 498 | 851 | 1,056 | 2,405 | −6.13 |
| Fixed two | 3,600 | 557,508 | 631 | 904 | 1,086 | 2,621 | −2.13 |
| Fixed three | 5,400 | 839,498 | 640 | 918 | 1,091 | 2,649 | −1.61 |
| Fixed four | 7,200 | 1,120,855 | 654 | 928 | 1,102 | 2,684 | −0.96 |
| Fixed five | 9,000 | 1,403,271 | 655 | 935 | 1,111 | 2,701 | −0.65 |

Fixed controls all use the same blended model, at a constant number of observations. The live comparison also includes the older prefix readers. The work reported here is the compulsory joint-model input including repeated question tokens. It excludes question encoding, book preparation, ranking and computation of the display itself. [Live timing plan](../DEFER-LIVE.md).

The selected method used **2.305× less input [2.246, 2.370]** than exact adaptive inspection. However, 710 requests changed at least one address. Forty-six views gained the complete phrase and 69 lost it. The net change of −0.43 points had an interval of [−1.09, +0.19]. The one-point criterion passes on the sample and fails at the lower end of that interval. The two-round alternative used **2.188× less input [2.130, 2.249]**, with an evidence change of −0.20 points [−0.94, +0.50]. Its 49 gains and 60 losses include one more net success on the largest view.

The fixed four qualified by only two hits. Against the fastest qualifying fixed count **by input**, the primary ratio was 1.605 [1.177, 2.415]. Reselecting within each of 10,000 paired book resamples gave four reads in 4,980 and five in 3,716. No resample lacked a qualifying fixed reader. The primary method passed both the evidence criterion and the twofold comparison against the older adaptive reader in 9,607 resamples, and against the cheapest qualifying fixed count in 2,544. These are descriptive resamples of the existing panel, seed 201229. They cannot resolve selection effects across studies or determine actual service time.

[Decisions before grade lookup](../DEFER-VIEWS.sha256) · [Book-level results](../results/defer_books.csv) · [Reselected fixed counts](../results/defer_winners.csv) · [Operational and simulated policies](../src/defer.py)
