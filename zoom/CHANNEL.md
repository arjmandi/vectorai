# How much must a reader know to decide when to read more?

[Previous block-wise limit](evidence/UNION.md) · [Measured setting](evidence/RECOVERY.md) · [Decision criteria](PROTOCOL.md)

## Why this question matters

If the only way to distinguish a difficult question is to pay for a complete read, a controller cannot save that work. But the missing signal might be very small. We want to know how informative a new signal would have to be, in bits per request, about **which service to choose**. This measures a gap between a reader's present observations and its decision. It does not measure storage of a book, transmission of a question or the size of an AI model.

## Data

Use the three complete 10,000-request panels from the existing [live comparison](RECOVERY-LIVE.md). Use their recorded responses and pre-existing grades, including difficult subsets. These collections are familiar to the project. This is a new diagnosis of known observations, with no testing against a new population. Do not mix the later fourteen-service readings into these scores.

Use exactly five interventions with a fixed amount of work per question. Choose the cheap locator's span without asking the full passage reader, or use the existing answer after reading the first 1, 2, 4 or 8 retrieved passages in full. Retain the original answer for every case and every choice. Only the five services `only`, `fixed1`, `fixed2`, `fixed4` and `fixed8` participate. They make no choice of another question to read in exchange. Larger conditional policies can depend on the other questions in a block and are outside this model.

Check the original hashes, candidate ranks, locations, grades, number of reads and totals. Give the theoretical router the cheap locator every time. Its call count measures **additional complete passage reads**, ignoring differences in length, all search, locator, storage, formatting and launch costs. Timed claims require separate fresh deployment. A sub-unit answer here does not imply a twofold latency gain. Conversely a bound on these five choices would not cover a reader using shorter excerpts.

## Information and work

Draw a uniform request from the pooled 30,000. Keep expected answer F1 and correct passage within 0.01 of the eight-read reader, and impose the same F1 requirement for each subgroup where the correct passage was ranked fourth through eighth by retrieval or the locator. Use exactly the stored ordering of the locator, including its disagreements with the winning span of the locator-only service. These are aggregate constraints, not individual agreement promises. Compare to the same conditions with only mean answer and source, and to zero permitted loss under all four. Keep all signed improvements.

1. Find the least additional work using a fixed lottery. Also give a router its own lottery per block of at most 128, per request, or per group defined from the cheap output. Use exact rational verification of both a feasible mixture and a lower bound. If a pair cannot be certified, report the bracket. Report service shares, gains, losses and the contribution of the difficult subsets.
2. As free side information try no signal, the rank of the locator's returned passage among eight, and that rank together with the character length of the returned span in bins 1–4, 5–12, 13–24 and 25 or more. These are nested partitions. The locator rank and length can be obtained from the five-service interface before requesting any complete read. Estimate the best rates within each partition in hindsight. Do not give the service the true subgroup, correctness or human annotation.
3. For the primary four one-point limits, ask what extra information a routing signal needs at mean allowances of 0.5, 0.75, 1, 1.25, 1.5, 2 and 4 passage reads. Include 0.9 as a comparison near half of the old adaptive reader's mean count. Estimate the minimum conditional mutual information between the request and its selected action, given the supplied signal. Exclude infeasible budgets with the linear lower bound and declare zero only when achieved by a certified group lottery. Otherwise bound the answer from below and above, using the same loss and cost constraints. Target a numerical gap below $10^{-4}$ bits. Show the largest gap, feasibility residual and any failure. A stochastic answer is permissible. Its rate can be well below the number of bits for a deterministic index of the selected action.

The strong oracle observes every outcome. No trained service can use that assumption. The informative quantity here is the distance from operating on the available observations alone. An encoder that already sees the original question has a richer input. This study cannot prove a minimum storage requirement for such an encoder.

## Prior work and interpretation

The optimization uses [Blahut's rate-distortion formulation](https://bpb-us-e1.wpmucdn.com/sites.gatech.edu/dist/c/565/files/2017/01/0460blah.pdf?bid=565) with several simultaneous restrictions. [FrugalGPT](https://arxiv.org/abs/2305.05176) and [BEST-Route](https://arxiv.org/abs/2506.22716) illustrate the use of predicted benefit to route an input to different computations. This comparison fixes a finite response table and charges for choosing where to read, so it can also identify operating points that no such restricted policy can reach.

This is an information-theoretic test of adaptive computation. A new measurement of a book is useful if it changes a consequential decision. Neither a finer picture nor a richer score representation on its own guarantees that outcome.
