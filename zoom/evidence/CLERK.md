# Can we turn half the arithmetic into half the time?

**The closest fast reader used 20.50 seconds versus 36.23 for the larger reader, a 1.77× speedup.** Its F1 was 70.4506 versus 71.4492, just inside the one-point screen. The next fastest qualifying control took 25.20 seconds. The advantage against that control was only **1.23×**. None of the 18 methods passed the joint quality and twofold time test.

[Timing plan](../CLERK.md) · [Accuracy convention](../CLERK-CHECK.md) · [Live results](../results/clerk_summary.csv) · [Uncertainty](../results/clerk_effects.csv) · [Reproduce](../REPRODUCE.md#fc-time-the-three-resolution-quotation-service)

## What we measured

Run each reader on all 1,959 expanded MultiSpanQA public validation questions in a new process. Every request comes with its source passage. It receives three nested displays with the answer names and their character offsets. Each method loads its own models, tokenizes the words again, processes four queues, and must pay for its decisions. This measures batched reading of fresh questions. It leaves out book search and waiting for the queue to fill. Initialization of the interpreter and imports are outside the main timer. A separate [process clock](../results/clerk_time.csv) includes those costs.

We used the first repetition for accuracy as specified and the median of three for time. Work counts transformer multiply-adds without padding, relative to the large reader. The second opinions column counts queries routed to the larger model after running the smaller one. All scores are central-display exact F1. The 653 multiple-answer cases are included in the main panel.

| Reader | Work | Second opinions | All | Multiple | Seconds | Range |
|---|---:|---:|---:|---:|---:|---:|
| Small endpoint model | 26.37% | 0 | 67.36 | 68.01 | 12.03 | 12.03–12.08 |
| Small teacher-weighted fit | 26.37% | 0 | 67.59 | 66.34 | 12.94 | 12.93–13.03 |
| Small protected fit | 26.37% | 0 | 67.22 | 66.43 | 20.35 | 20.35–20.38 |
| Discounted gain, 35% | 34.97% | 264 | 68.68 | 69.32 | 16.08 | 16.07–16.40 |
| **Discounted gain, half** | 49.98% | 590 | 70.15 | 70.65 | 20.46 | 20.43–20.64 |
| **Signed gain, half** | 49.98% | 670 | 70.45 | 70.76 | 20.50 | 20.39–20.56 |
| Discounted gain, 62.5% | 62.46% | 850 | 71.38 | 71.52 | 25.20 | 25.20–25.30 |
| Discounted gain, 75% | 74.96% | 1,112 | 71.69 | 71.69 | 29.27 | 28.96–29.35 |
| Large reader, eight layers | 66.67% | 0 | 68.99 | 67.89 | 21.37 | 21.06–22.14 |
| Large reader, twelve layers | 100% | 0 | 71.45 | 70.20 | 36.23 | 36.21–36.60 |
| Both on every question | 126.37% | 1,959 | **72.56** | **72.49** | 51.73 | 51.70–51.76 |

For the prespecified half-budget policy the change from the large reader was −1.30 points [−3.18, 0.55]. The simpler rule predicted the signed change directly. Its difference was −0.9986 [−2.84, 0.76], just 0.0014 points inside the target on point estimates. At 62.5% the difference was −0.07 [−1.65, 1.56]. Intervals resample 1,941 passage groups 10,000 times and adjust for 17 comparisons. Even the 75% policy had a lower bound of −1.17. Only running both readers on all requests passed the one-point lower-bound test against the full twelve-layer reader. It was slower.

## What took the time?

At half work with signed gain, the first reader took 11.29 seconds, prioritization 1.12, second opinions 6.57 and final decisions 0.58. The separate stage medians need not sum to the median total. Counting whole process time gave 21.12 seconds versus 36.85 for the large reader. The slowest signed repetition divided into the fastest qualifying competing repetition yielded 1.226×.

Identical transformer shapes can give very different times. The final [protected student](PUPIL.md) spent 8.61 seconds on decisions versus 1.23 for the teacher-weighted student. Both spent about 11.3 seconds on the neural forward pass. The large reader alone spent 8.23 seconds on decisions. Optimizing that code can also speed up the strongest control.

## Which outputs changed?

Across timing repetitions the [purchases, names and coordinates](../results/clerk_changes.csv) agreed exactly. Relative to the earlier [replay](GRAFT.md), recomputing the two half-budget policies changed 12 and 14 purchase decisions and five and eleven central name sets respectively. The live smaller reader differs in arithmetic precision and batching. Treating the earlier quality numbers and the new time as if they were one run would have overstated the gain.

All [display expansions](../results/clerk_zoom.csv) retained prior names and coordinates. For the signed method the middle display added 175 names, with 70 correct. The widest added another 329, with 86 correct. This makes source references stable. It leaves substantial room for improvement in the usefulness of added evidence.
