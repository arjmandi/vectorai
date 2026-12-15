# Can we afford to forget the question when storing a fact?

[Question inventory](ABSENCE.md) · [Early stopping](EXITS.md) · [Cost definition](../ABSENCE-SERVE.md) · [Timing records](../ABSENCE-LIVE.sha256) · [Reproduce](../REPRODUCE.md#ca-which-questions-have-no-answer-in-this-sentence)

**For known property names a compact record exactly preserves the writer's decisions. For unfamiliar relationships the fastest reusable reader returned a different answer or address on 4,575 of 10,000 requests.** Changing the service contract changes the conclusion. Perfect reproduction of a stored decision says nothing about whether the original decision was correct.

## Unfamiliar relationships

We timed 30 services on the same 10,000 distinct questions in the first public fold. We started each service with the runtime installed, weights on disk and no input or answer caches. The service had to read the subject, question and sentence, supply the answer or refuse, and return exact character addresses. We measured model loading, encoding, allocation, reading, making the response and serializing it on an M1 Pro with two PyTorch CPU threads. The source sentence is part of the request. Searching an entire book would be extra. Two orders, forward and reverse, were averaged. The workload contains 5,407 positive and 4,593 negative examples. These results belong to this **one timing panel**. They differ from the mean of ten complete test folds.

| Reader | Total seconds | F1 | Correct answer or refusal, % | Speed vs full | Within one point on both? |
|---|---:|---:|---:|---:|:---:|
| Twelve layers, set of quotations | 52.22 | 69.83 | 76.35 | 1.00× | Yes |
| Twelve layers, independent endpoints | 52.33 | 69.37 | 76.03 | 1.00× | Yes |
| Public RoBERTa | 150.94 | 67.19 | 74.63 | 0.35× | No |
| Save the small article field | **2.11** | 38.43 | 52.28 | 24.70× | No |
| Give the small writer the question | 2.24 | 41.29 | 54.46 | 23.30× | No |
| Forecast half the transformer work | 29.03 | 66.25 | 73.99 | 1.80× | No |
| Enforce half in each batch | 28.99 | 64.97 | 73.11 | 1.80× | No |
| Enforce three quarters | 42.78 | 68.35 | 75.35 | 1.22× | No |
| Enforce seven eighths | 49.21 | 68.82 | 75.60 | 1.06× | No |

[Every reader](../results/absence_open_test_times.csv) · [Differences from replay](../results/absence_open_test_details.csv) · [Blocks](../results/absence_open_test_service.csv)

The best strictly capped reader shown missed by **1.0104 F1 points**. The forecast at the half setting used 818,408 of 1,513,635 available four-layer token increments, or 54.07%. The cap held it to 756,636. Of the 10,000 capped requests, 5,753 stopped at four layers, 3,155 at eight and 1,092 at twelve. The speed ratio of 1.801 versus full had a paired timing interval of 1.788 to 1.814. It could not reach 2× even ignoring the loss of answer quality. Intervals use 5,000 resamples of the complete 512-question blocks. Short blocks and mean startup costs stay fixed. These ranges describe variability across this workload on one machine.

| Number of different questions served | 1 | 100 | 1,024 | 10,000 |
|---|---:|---:|---:|---:|
| Full set reader, cumulative seconds | 0.236 | 1.207 | 6.281 | 52.217 |
| Half limit | 0.419 | 0.903 | 3.729 | 28.993 |
| Small stored field | 0.339 | 0.473 | 0.827 | 2.114 |

The small stored field paid for 279 question templates and 8,278 distinct subject-sentence pairs. Its retained arrays cost about 96.04 MB for scores, 4.73 MB for positions and 0.43 MB for templates, excluding Python objects, inputs and model weights. Recomputing the same small field on each request took 2.35 seconds. Saving the intermediates accounts for a small part of its apparent gain over the large reader. Most of the speed came from using a different and substantially less accurate model.

## A fixed inventory of 25 properties

Now each request supplies the name of the property. The writer has training examples of it. The 10,000 different requests come from 9,812 sources, with at most three requests per source. Only 4.08% of all possible decisions are requested. Neither a full table nor a sparse one needs a trained model once built.

| Same input contract | Seconds with setup | F1 | Correct answer or refusal, % | Different from set reader |
|---|---:|---:|---:|---:|
| Set reader on request | 1.677 | 82.24 | 86.56 | 0 |
| Equivalent compact addresses | 1.564 | 82.24 | 86.56 | 0 |
| Equivalent expanded table | 1.589 | 82.24 | 86.56 | 0 |
| Direct single-phrase reader | 1.643 | 83.23 | 87.42 | 930 |
| Direct independent endpoints | 1.644 | 82.71 | 87.32 | 1,029 |
| Local model, set of quotations | 1.640 | 79.64 | 84.51 | 1,163 |

[All 12 readers](../results/absence_closed_test_times.csv) · [Output checks](../results/absence_closed_test_details.csv) · [Blocks](../results/absence_closed_test_service.csv)

The compact reader saved a factor of **1.07** versus the matching on-demand answer and **1.05** versus the cheapest direct method within one point. The direct single-phrase reader was actually more accurate than the set model on this panel. Every live answer, address and routing decision matched the corresponding replay in both studies and both orders.

## What can be thrown away?

In a separate experiment the writer processed all 9,812 sources **before being told which properties would be requested**. The archive stores the text and, per source, a bit mask of accepted properties and variable-length counts, gaps and lengths of their quotations. Across 245,300 source-property decisions it kept 56,578 nonempty records with 59,318 quoted spans. It withheld all 25 properties on 527 sentences. We checked every decision against a separate decode of the writer. Both compact and expanded lookup returned identical text and positions. Only the original requested cases have benchmark labels.

| Cost of the portable archive | Direct lookup in compact rows | Expand on load |
|---|---:|---:|
| Initialize, write and serialize | 1.489 s | 1.489 s |
| Reload and validate | 75.77 ms | 83.22 ms |
| Return all 10,000 replies after loading | 27.71 ms | **8.21 ms** |
| Total for these requests | **1.592 s** | **1.580 s** |

The text alone used 743,003 compressed bytes. The decisions added **112,353 bytes** for an archive of 855,356 bytes. The two columns use the same file. Expansion changes memory use. The measurements include in-memory serialization and validation, with no network or separate charge for disk transfer. The independent all-property verification ran outside the client service. [Per-run times and response digests](../results/absence_test_books.csv) · [Exhaustive positions](../results/absence_test_positions.csv) · [Reader using only the standard library](../src/absence_archive.py)

**Implication.** Serving a saved response can be extremely cheap. A fair direct competitor can save the same decisions. The original source and the actor's uncertainty matter again when the reader asks a new kind of question or wants a different tradeoff between refusing and returning several values.
