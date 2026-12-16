# Can we save the most expensive decision until last?

**The first answer is a useful signal. Waiting for a rival before deciding to read that first passage again did not reliably help.** None of 2,556 tested configurations reached all four quality targets on the 3,072 development questions. The closest option in the grid started with a seven-layer model trained on short windows. It fell short on the questions where retrieval was difficult.

[Design](../RECHECK.md) · [Test plan](../RECHECK-TEST.md) · [Decision identity](../THEORY.md#558-when-a-full-comparison-has-additive-value) · [Full grid](../results/recheck_scores.csv) · [Selections](../results/recheck_selection.csv) · [Replicate](../REPRODUCE.md#fd-price-a-second-look-after-inspecting-another-source)

## Why try one more decision?

Suppose a short reader locates a name. The complete reader might find a different name in that passage. A different passage might win. Or the short answer might already be exactly right. The reader can check all eight passages, buy checks for a few, or save the original passage for one last look after seeing a rival.

We trained the purchase rules on a separate tuning set. An allowance of 128 means the equivalent of 128 token positions through twelve layers, averaged over each block of at most 128 requests. A read of seven layers pays seven twelfths of that amount per position. This is an upper limit on counted unpadded work. It excludes index construction, padding, the controller and scheduling delays. One more wave can increase latency even if it saves work.

## Matched comparison

Here the opening reader is the [48-token transport model](OUTSIDE.md) at depth twelve. Each column gives mean answer F1. The reference uses eight complete reads and scores 84.94.

| How to use the remaining budget | 128 | 256 |
|---|---:|---:|
| Always check the opener if buying any long read | 81.70 | 84.16 |
| Buy any set together and use a learned chooser | 81.88 | 84.03 |
| Same purchases, compare raw scores | 81.77 | 83.49 |
| **Inspect rivals first, decide on the opener last** | **81.56** | **83.93** |
| Last, but hide the short answer when buying | 80.36 | 82.87 |
| Last, vary the weight of the pointer over an interval | 81.81 | 84.21 |

Showing the first answer and its diagnostics to the purchase model improved F1 by **1.21 points [0.36, 2.06]** at 128 and **1.06 [0.21, 2.04]** at 256. The eight other [simultaneous comparisons](../results/recheck_effects.csv) all included zero. In particular at 256 the extra decision changed F1 by −0.10 [−0.57, 0.37] points against buying any set together. The intervals use 20,000 paired article resamples of the current decisions with adjustment for ten contrasts. They describe the 48-article inspection set, which has informed earlier designs.

**Where was the answer lost?** At 256 the last-decision rule paid for 3,746 complete reads, including 1,302 returns to the first location. It could have matched the original full reader's exact source and offsets on 2,920 questions. It did so on 2,916. On **152 of 156 differences**, no available reply matched the reference. Improving the final chooser alone can fix at most four. The one-round learned chooser had a match available 2,928 times and chose it 2,908 times. Matching the reference exactly and answering a human correctly have different failure modes.

## Search over readers and budgets

The protection rule allows at most one percentage point of loss on each of four outcomes against the original [eight-read reference](../results/recheck_baseline.csv). Late questions have an annotated source at ranks four through eight in the original retrieval. Hard questions meet this definition after applying the additional locator. The groups contain 131 and 60 questions respectively. The table shows the setting at each cap minimizing the largest excess loss, with ties broken by the predeclared rule. More budget can lead to different models and poorer performance on a particular group.

| Allowance | Opening model, width and depth | F1 | Source hit | Late F1 | Hard F1 |
|---:|---|---:|---:|---:|---:|
| 128 | Local, 48 at seven | 76.13 | 86.78 | 67.98 | 53.90 |
| 160 | Local, 32 at seven | 80.37 | 90.40 | 63.50 | 45.99 |
| 192 | Local, 48 at twelve | 81.11 | 88.80 | 72.98 | 61.95 |
| 256 | Transport, 48 at twelve | 81.92 | 88.93 | 72.83 | 60.48 |
| 320 | Trained crop, 48 at seven | 83.94 | 90.62 | 71.22 | 59.85 |
| **Required** | Reference minus one | **83.94** | **90.34** | **72.00** | **61.65** |
| 1,434.30 | Eight complete reads | 84.94 | 91.34 | 73.00 | 62.65 |

The chosen row at 320 actually loses 1.007 points on overall F1 despite rounded values looking equal to the threshold. It loses 1.78 on the late group and 2.81 on the hard group. At 192 it is possible to defend both groups on these examples while losing over 3.8 overall. The subgroup means are noisy. Selection using those same means makes any test on them optimistic.

We [locked fourteen services](../results/courier_menu.csv) for the [next live comparison](../COURIER.md) before testing that collection of services. It includes the closest policy, simpler controls, the earlier competitive methods and the full reference. Timing on the three collections can tell us whether this trade persists. No speed claim follows from the count of layers here.

## Could a lottery over all the new rules meet the target?

**No.** Even giving the lottery access to aggregate scores before setting its probabilities, the smallest achievable worst loss was **1.7074 points**. The best lottery chose the short seven-layer rule at 320 on 79.82% of blocks and an averaging reader at 256 on the rest. The two binding criteria were overall F1 and F1 on the hard group. Allow the expensive reference too and the cheapest qualifying lottery needs **774.10** equivalent positions per request. It uses the full reader 41.43% of the time. This is a result about these 2,556 policies plus that single reference, with fixed probabilities across request blocks. The earlier 320-unit competitor lies outside this menu.

This additional calculation came after the grid search. [Why the bound holds](../THEORY.md#568-mixing-rules-that-already-adapt-to-individual-requests) · [Exact supporting weights](../results/recheck_bound.csv). Reproduce with `python -S -m experiments.recheck_bound` from `zoom`. This check uses the published decimals and the standard library only. Its lower bound does not apply to a new policy that adapts the mixture to the questions received.
