# Can we locate an actual quotation by beginning to copy it?

**In the first four training books, deeper copying helped locate a start. Its confidence was a poor guide to precision.** The top legal start received an average of 90.31% of model mass and matched the start of the target in 27 of 120 questions. Counting any of four starts raised that to 53. These four retained 99.72% of the mass.

[Motivation](../HAZEL.md) · [Fitting diagnostic](../HAZEL-FIRST.md) · [First words](../results/hazel_first_starts.csv) · [Last words](../results/hazel_first_stops.csv) · [Four books](../results/hazel_first_books.csv)

## Which information did the longer copying reveal?

The reader is given eight unmarked regions per question. It measures the scores of actual possible next tokens, sharing computation while two starts still have the same continuation. A unique start needs no more disambiguation. Split a tied prefix equally across the starts. The direct score uses the measured model probabilities. The conditional score renormalizes at each split over feasible next tokens. Greedy copying chooses one branch at a time. The length adjustment uses mean log probability over the measured prefix before splitting any ties.

There is an exact target somewhere in the book on 83 questions and in a supplied piece on 76. Keep all 120. The last three columns use the answer key to test whether a **protected continuous interval** from the nominated opening could include the required words under each budget. The left edge may be expanded to include the rest of a sentence marked for protection. The result is a measure of opportunity. It does not show how often a deployed reader found that interval.

| Opening | Exact start | Within five words | 48 | 112 | 224 |
|---|---:|---:|---:|---:|---:|
| One token, direct or conditional | 20 | 22 | 21 | 35 | 42 |
| Six, direct | 30 | 34 | 29 | 39 | 41 |
| Six, greedy | 28 | 32 | 28 | 38 | 40 |
| Six, length adjustment | 29 | 35 | 28 | 39 | 41 |
| Six, conditional | 27 | 31 | 27 | 37 | 39 |
| Any of four conditional starts | 53 | 55 | 45 | 62 | 64 |

A higher resolution located 10 additional starts by the direct score. The corresponding change in opportunity at 224 words was −1. A better address for the left boundary does not ensure a better long view.

## Does the model know when to stop?

We compared the end-of-message token to copying the next actual token at each representable word cut. No comparison exists where they coincide. The [survival equation in §989](../THEORY.md#989-a-stopping-time-measured-on-representable-source-boundaries) left 56.32% of the probability at the first start beyond the last measured decision on average. Only 53 of the 120 cases placed more than half of the mass on stopping somewhere before censorship. The differential solution and an ordinary product agreed within $3.34\times10^{-16}$ across all four starts.

At the first start, the highest measured stopping mass gave 14 exact pairs of boundaries and 29 intervals containing the target. For at least one of the four starts, 43 questions could have both exact endpoints measured, 23 had them as a preferred pair and 48 had a preferred interval containing the target. No interpolation or arbitrary last-word stop is credited.

The first four fitting books were inspected while the remaining measurements were running. All location statistics are exploratory. Keep alternatives outside the four chosen positions, calibrate the concentration of mass on the leader, and model uncertainty about the endpoint. A deeper search is not by itself evidence that meaning or negation survives zoom. [Independent implementation](../experiments/hazel_first.py) · [Tests](../tests/test_hazel_first.py)
