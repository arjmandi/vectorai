# Can we stop generating while the evidence grows?

**When no loss in word-overlap F1 is acceptable, keep the first answer with at least one normalized token.** Once that answer is on the screen, a new answer with even one change to the bag of words can do worse on some possible reference. Rephrasing might explain things better to a user. This guarantee cannot measure that.

[Reason for the experiment](DAMAGE.md) · [Decision rule](../PAUSE.md) · [Proof](../THEORY.md#548-the-smallest-possible-change-gives-a-stopping-test) · [Costs](../results/pause_summary.csv) · [Intervals](../results/pause_effects.csv) · [By book](../results/pause_books.csv)

## Exactly when a new call cannot change the display

For a current normalized answer of $a>0$ words, **the smallest strictly positive worst-case loss is $1/(2a+1)$**. Adding one word attains that limit. An existing answer of four words therefore costs at least 11.11 points to change. With permission to lose at most ten, no future proposal can be accepted unless it contains exactly the same words with the same multiplicities. With five words, a one-word addition could be accepted. A higher tolerance may require buying many more proposals to see if such an addition ever arrives.

Use the same replacement rule as the earlier study and keep the original wording on exact bag ties. The [online implementation](../src/pause.py) can access responses only through its purchase callback. Across every path and tolerance it displayed the same answer at every stage as the implementation that evaluated all replies with this tie convention. The earlier latest-wording convention gave the same F1 rates.

## Replaying what we paid to generate each reply

| Decision | Search calls | Search s | Search F1 | Supplied calls | Supplied s | Supplied F1 |
|---|---:|---:|---:|---:|---:|---:|
| First only | 1 | 2.19 | 29.97 | 1 | 1.48 | 13.25 |
| Last only | 1 | 8.80 | 30.66 | 1 | 3.58 | 30.16 |
| First, then last on abstention | 1.03 | 2.45 | 30.75 | 1.20 | 2.33 | 19.36 |
| First non-abstention | 1.04 | 2.40 | 30.65 | 1.33 | 2.40 | 18.42 |
| **Guaranteed, zero points** | **1.04** | **2.40** | **30.65** | **1.33** | **2.40** | **18.42** |
| Guaranteed, five points | 1.32 | 4.14 | 30.65 | 1.89 | 4.22 | 18.42 |
| Guaranteed, ten points | 2.40 | 10.79 | 30.65 | 3.50 | 8.75 | 18.44 |
| Always update | 3 | 14.48 | 30.66 | 4 | 10.12 | 30.16 |

The zero-loss reader was **6.03×** [5.72, 6.29] faster than evaluating every proposal under that same constraint for search. Compared with the direct first-non-abstention rule it was **1.00×**. In the supplied-source test the corresponding ratios were 4.22× [3.91, 4.56] and 1.00×. All intervals are exploratory paired resamples by work. These are elapsed times of the component generation calls in their original runs, added according to the replay. They exclude indexing, source selection, display preparation, setup and policy overhead.

The search questions had a strong first answer and many abstentions were cheap to resolve. Supplying the right sources one at a time was different. The guarantee preserved very partial answers, costing 11.74 points against using just the final view. At ten points of permitted loss, a reader with foreknowledge of the last accepted change could have stopped after 2.50 seconds on search. Our rule needed 10.79. Recognizing the *possibility* of a permissible change can be much easier than predicting a useful one.
