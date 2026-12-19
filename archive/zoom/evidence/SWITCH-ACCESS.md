# Did the service skip the question or the passage?

**It opened every one of the 27 difficult questions. It missed the right passage on ten of them.** All three reading policies made this kind of mistake equally often. In each of the ten cases, a passage the service had yet to buy could have yielded more F1. The next decision to examine is which passage to read after the question is open.

[Plan](../SWITCH-ACCESS.md) · [Earlier upper bounds](SWITCH-SUPPORT.md) · [What the running service achieved](SWITCH.md) · [Mathematics](../THEORY.md#1069-what-can-one-more-check-on-the-right-passage-change)

## Where did the equilibrium service stop?

The service first locates eight passages for each request and then decides how to distribute 1,535 full checks across 2,048 requests. It has a compact suggestion even on requests that get zero checks. A late retrieval means the source ranked fourth or later in the initial eight. A late locator means it ranked fourth or later after reordering. Twenty-one requests belong to both groups. We keep all 53 questions whose source was missing from the eight.

| Population | Requests | No full check | Checked other passages only | Checked source |
|---|---:|---:|---:|---:|
| All | 2,048 | 694 | 113 | 1,241 |
| Late retrieval | 77 | 11 | 17 | 49 |
| Late locator | 27 | 0 | 10 | 17 |
| More F1 available from the eight | 125 | 40 | 65 | 20 |
| Late locator and more F1 available | 12 | 0 | 10 | 2 |

[All groups and all three services](../results/switch_access_stages.csv). “More F1 available” means some measured answer in the all-eight service scores higher than **every** purchased answer and the compact proposal. Two of those 12 difficult requests already had a check on the source. A higher string score is possible with a different passage, even with an incorrect citation. This is why we measure source accuracy separately.

## What would a single well-placed check be worth?

Use the earlier evaluator that sees the answer key and chooses a stopping point separately per request. Starting from its retained purchases, allow exactly one more check on the true passage for each of the 27 cases where that passage has yet to be checked. Pay for every extra check. Require the evaluator to return a real span and its own citation. Keep each choice fixed as we resample 48 articles 10,000 times.

| Equilibrium replay with the answer key | Full checks | F1 | Correct source | F1 on late retrieval | F1 on late locator | Joint passes, strict / one point |
|---|---:|---:|---:|---:|---:|---:|
| Choose a paid prefix per request | 583 | 87.31 | 93.36 | 66.49 | 52.06 | 5,012 / 5,605 |
| Add one correct check when missing | 596 | 87.70 | 93.90 | 75.79 | 81.88 | 9,933 / 9,972 |

[Before](../results/switch_limit_witness.csv) · [After, with both independent all-eight runs](../results/switch_access_scores.csv). The evaluator discarded checks on three of the 17 previously reached sources when choosing shorter prefixes. It therefore bought **13** checks, changed 11 answers and raised F1 on ten. On the 27 requests from 17 articles the paired gain is **+29.82 points [13.12, 47.48]**. The increase over the best fixed mixture at the new mean work is 13.04 points. The other two services also needed 13 extra checks and reached the same final difficult-group F1.

The joint counts require four quality floors, a positive F1 gain at equal work and at least twice as many checks for the cheapest qualifying fixed mixture. These counts use labels for selection, targeting and passage choice. **No live system achieved the second line.** The 596 checks describe the cost of the selected observations only. The calculation grants the evaluator free access to the labels and the alternatives.

As a separate quality-only ceiling, give the evaluator every span bought by the original equilibrium service and allow the same targeted addition where missing. Let each metric use the most favorable words. This passes at most [9,977 of 10,000 one-point draws](../results/switch_access_ceilings.csv). This is a different menu from the earlier union across three services. Neither ceiling prices live selection.

## Was there a signal before reading?

Rank all 2,048 requests by a single quantity available before the first full check. At 1,535 checks, reading all eight passages for 191 requests would use 1,528 checks, leaving just seven for the rest. The first 191 positions are a capacity illustration. No checks have been allocated in this table.

| Opening order | Late locator in first 27 | In first 191 | Positions for at least 90% / all | Of 125 with extra F1 in first 191 | Of 12 with both in first 191 |
|---|---:|---:|---:|---:|---:|
| Largest opening bid | 1 | 11 | 855 / 1,277 | 27 | 5 |
| Smallest maximum source probability | 9 | 23 | 209 / 402 | 53 | 9 |
| Smallest top-two probability gap | 9 | 23 | 248 / 377 | 52 | 9 |

[All cutoffs](../results/switch_access_coverage.csv). The small maxima concentrate difficult cases. Still, 168 of those 191 positions are outside the 27. The ranking offers no way to choose the correct extra passage, and each actual policy already opened all 27 by the end. Any new spending on these questions has an opportunity cost elsewhere. We have evidence for a specific access failure and a cheap warning signal on a familiar sample. Transfer, final answer selection and the cost of buying the right spans together remain open.
