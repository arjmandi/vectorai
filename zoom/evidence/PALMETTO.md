# Does the order of changes in eleven readers explain the improvement on negation?

[Hypothesis](../PALMETTO.md) · [Proof and numerical check](PALMETTO-INPUTS.md) · [Decision rule](../PALMETTO-GRADE.md) · [Development choices](../results/palmetto_choice.csv) · [Test scores](../results/palmetto_summary.csv) · [Paired comparisons](../results/palmetto_paired.csv)

**The ensemble helped. We found no advantage for signed area over equally informed direct models.** On a supplied passage we observed each reader before showing any text, then after showing up to 48, 112 and 224 words. The area tracks which reader changed its mind first. We selected one model on development passages before opening the comparison results.

## How many groups had every answer right?

| Out of 2,057 | 48 | 112 | 224 |
|---|---:|---:|---:|
| Best of 2,525 earlier settings per width | 644 | 729 | 732 |
| Chosen direct model, current observations | 691 | 791 | 784 |
| **Chosen signed area model** | **682** | **801** | **806** |
| Best of 2,727 direct settings per width | 709 | 823 | 835 |
| Area minus best direct, points | −1.31 | −1.07 | −1.41 |
| Paired 95% interval | [−2.76, −0.88] | [−2.58, −0.53] | [−2.87, −0.49] |
| Adjusted upper limit | −0.68 | −0.24 | −0.19 |

The mean difference versus the strongest direct methods was −1.26 points [−2.47, −0.87]. Against the single direct method chosen on development it was +0.37 [−0.60, +1.36]. Compared only to older readers, the new area method gained +1.85, +3.50 and +3.60 points. The adjusted lower limit at the first width was −0.49. We resampled the same 700 passages together 10,000 times and reselected the best competitor inside each draw. The adjusted limits cover the three widths and the mean. These are exploratory comparisons on a familiar test set.

The strongest direct alternatives at the three widths used the latest change, the latest change and plain history, respectively. All direct methods could use the same eleven streams and the full legal history. A control can reconstruct [the exact area from ordinary products](../THEORY.md#1030-can-a-direct-reader-reproduce-the-order-of-three-observations). No reader sees a related edit or a future view. Widths with identical evidence must give identical outputs.

## Where did the mistakes go?

| Area model | 48 | 112 | 224 |
|---|---:|---:|---:|
| Correct answers / 7,240 | 4,777 | 5,031 | 5,056 |
| Complete quartets / 1,402 | 425 | 512 | 517 |
| Both sides of a scope change / 1,107 | 366 | 441 | 435 |
| Score moves in the right direction / 1,107 | 734 | 881 | 886 |
| Correct unknowns / 431 | 1 | 12 | 14 |
| Yes or no answers lost to unknown, versus chosen direct | 6 | 10 | 13 |

From 48 to 112 words the reader gained 590 correct answers and lost 336. From 112 to 224 it gained 138 and lost 113. Just 582 groups stayed wholly correct at every nonblank width, versus 554 for the chosen direct competitor, +1.36 points [0.24, 2.52]. A direct symmetric interaction model preserved 634. The 89 unscorable answers under the three-class model remain failures. [Unknown audit](../results/palmetto_cross.csv) · [Scope changes](../results/palmetto_changes.csv)

## What was paid for?

We reused the saved observations for this comparison. Producing the 11 columns for a fresh request would involve **eight** reader evaluations per distinct view, plus the auxiliary fits. [One large reader](../results/daisy_test_read.csv) supplied the letter scores and the measurements for three averages over 64 fitted heads, with 25,109 prompts and 1,649,643 physical token positions in the original run. Two adapted readers supplied the [ordinary](../results/edelweiss_test_ordinary_runs.csv) and [joint](../results/edelweiss_test_joint_runs.csv) canonical columns. Their source experiment included other displays as well. The [five new readers](LOBELIA.md) processed 125,545 sequences for the fixed paths. The 23 observed coordinates generated 253 area features. These costs exclude student training.

All [1,090 development fits](../results/palmetto_dev_fits.csv) and [218 comparison fits](../results/palmetto_test_fits.csv) finished without a failed solver. The 14 remaining controls were untrained. The fits took about 295 and 75 seconds on saved inputs during concurrent research. Both stages reproduced. Independent replay of [the passage counts](../results/palmetto_passages.npz) reproduced all 1,044 paired rows. Those times cannot establish a fresh service speedup.
