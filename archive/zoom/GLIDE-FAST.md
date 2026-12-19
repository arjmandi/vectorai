# Can we turn fewer words into less time?

[Question](GLIDE.md) · [Earlier 1.69× measurement](evidence/GLIDE.md) · [Original word index](evidence/GLIMPSE.md)

Freeze all four earlier services, including their stopping thresholds, on all eight readers. The old implementation passed the input and quality goals but took 74.60 ms against 126.23 ms on the full order model. The gap between 2.80× by words and 1.69× by time could come from tokenization, repeated scoring or the kinds of words the reader retained. This follow-up looks at implementation on the same 949 requests. It adds no new evidence on generalization.

## What changes in the program

Parse words and recognized terms, maintain the state across paid words and return a chapter in one native call. Whitespace determines consumption. Extract runs of two or more ASCII letters and digits, lowercase them and apply the original English stemmer. A small spelling dictionary can memoize individual terms and misses per title. Do not retain prompts, multi-word chunks, query states or answers. No unconsumed spelling may enter this cache. Provide the same implementation to every method, including the previous word index. Preserve the two-pass variance calculation, all features and all posting updates. If a method skips a confidence check, it can read to the next active boundary in one pass.

## Measurements

Use the [previous protocol](GLIDE.md#a-fair-test-of-time), warm each title's service once, then time seven shuffled rounds with one CPU thread from a string to its answer. Use the same seeds. Price every implementation on the same questions. Grade the median of the seven totals. Require zero changes in all decisions, stages, charges, visits and checks. Check confidence errors against the frozen outcomes. The goal is at least 2× for the primary adaptive reader against full order with the same backend. Compare with the other services separately. Ratios against earlier code cannot satisfy this goal.

For the full order model, its primary adaptive rule and the full prior word index, measure an extra pass with internal counters. Split time between spelling lookup, processing the matching chapters, scoring and state reset. Distinguish the cache for one spelling from the already compiled book. For a cold spelling trial clear both the per-title dictionary and the original stemmer's word cache before each title and method. Rebuild them from consumed terms, in source request order. Time one such pass per book separately from service construction. Inspect any change in returned data. No timing from the profiled or cold pass enters the primary ratio. The cold pass is descriptive and assumes the stemmer code, book and models were already loaded.

If the primary ratio misses, keep the miss. A decision to change the number of checks or to train a cheaper predictor needs a separate evaluation.
