# Can we recover the field by increasing precision?

[Protocol](../GROVE.md) · [Integral and error proofs](../THEORY.md#829-a-directional-field-at-a-fractional-word-resolution) · [Access and precision](../results/grove_precision.csv) · [Paired uncertainty](../results/grove_accuracy.csv) · [Storage and timing](../results/grove_space.csv)

**Yes for the numerical field, up to a measurable error.** On 60 books we predicted the most relevant eighth of each candidate region from a new question. Starting with the original whole-region direction, all eight subregions look identical. Storing one layer of corrections per subregion gave 84.42% agreement with full precision. Four gave 96.01%. Certification proved much more expensive. In this experiment we could read the full vectors outright for fewer bytes than recovering the exact choice from the compressed version.

## What the equation knows

Take the sum of the contextual token vectors assigned to each word as the slope across that word. Within each disjoint region of at most 96 words, integrate the slope over 1, 2, 4 or 8 equal parts. A fractional endpoint divides the mass on its word in proportion to overlap. The direction of each resulting vector is normalized separately. The finest comparison uses 384 half-precision numbers per cell. Every one of the 754,328 fine cells on these evaluation books was populated.

During book preparation the model sees the words and their positions. The program constructs all four scales from one set of token states. The [writer](../src/grove.py) does this before receiving any questions. Querying the field uses a dot product of the pooled question with each direction in a selected region. We tested the 32 previously selected regions per question, giving 57,600 region choices and 460,800 individual scores. Each region's answer is a **location**. It need not contain the marked quotation.

## Refining the value at a fixed location

Every correction adds a scalar times a vector of signs to the previous estimate. A sign says which way one coordinate needs to move. The scale is the mean absolute residual, rounded to the closest half-precision number. These choices [minimize immediate squared vector error](../THEORY.md#830-why-one-correction-plane-is-optimal-for-its-immediate-error) under that single-scale constraint. A layer costs 48 bytes of signs and two bytes of scale per cell. Both sides know the existing region direction.

| Corrections | Extra storage on 60 books | RMS vector error | RMS score error | Correct best cells | Agreement |
|---|---:|---:|---:|---:|---:|
| None | 0 | 1.070 | 0.2698 | 9,606 | 16.68% |
| One | 37.72 MB | 0.652 | 0.1041 | 48,626 | 84.42% |
| Two | 75.43 MB | 0.391 | 0.0551 | 52,787 | 91.64% |
| Three | 113.15 MB | 0.262 | 0.0351 | 54,502 | 94.62% |
| Four | 150.87 MB | 0.197 | 0.0260 | 55,303 | 96.01% |
| Direct half precision | 579.32 MB | 0 | 0 | 57,600 | 100% |

These approximate memories omit any proof or fallback data. Storage is decimal and additional to the 91.15 MB for the existing vectors, plus the original words, index and shared weights. A single layer reduces the fine vector payload by 15.36×. Including the base vectors the advantage is 5.20×. The complete system’s reduction is smaller still. Four layers lowered the RMS score error by a factor of 10.38 [10.33, 10.43] over the starting estimate. They raised agreement by 11.59 percentage points [11.05, 12.20] over a single layer. Intervals use 10,000 paired book resamples with seed 201240.

A useful control starts the same one-layer algorithm from the zero vector, without the previous direction. It scored **84.99%**. The first correction from the existing region direction was worse by 0.57 points [−0.96, −0.19]. The existing direction is shared across all parts but often describes none closely. A second caution concerns speed. Gathering the eight direct vectors on this implementation took 0.021 seconds for all requested regions. Decoding the first correction took 0.466 seconds. These are isolated vector operations, excluding neural work. A smaller file is not a timing result.

## Why proving the winner was expensive

For a radius equal to an upward-rounded norm of the remaining error, multiply it by the question norm and add a numerical safety allowance. Every exact score lies inside the resulting interval. A cell cannot win once its upper bound falls strictly below someone else's lower bound. Keep ties and stop a region with a unique survivor. At the final precision retrieve the original vectors of every remaining cell in undecided regions. The [algorithm](../src/grove_code.py) matched all 57,600 first maximizers exactly, including ties. These are simulated data accesses with independent exhaustive verification.

| Last correction | Regions settled before fallback | Full vectors still needed | Total access |
|---|---:|---:|---:|
| One | 0 | 460,800 | 378.78 MB |
| Two | 0 | 460,778 | 402.72 MB |
| Three | 112 | 445,062 | 414.61 MB |
| Four | 1,657 | 377,394 | 385.79 MB |
| Direct scan | All after reading | 460,800 | 353.89 MB |

The four-stage proof read 95.95 MB of signs, scales and bounds and 289.84 MB of full vectors, 9.0% more than the direct scan. It also requires 737.73 MB of persistent fine-index data when all fallbacks are retained. The bound protects every possible query direction, including one aligned with the residual. Most actual questions have much smaller error. The gap between agreement and proof motivates a representation that can refine a number without buying its leading information twice. [Text evaluation](../GROVE-VIEWS.md) separately checks whether these directions help select better words.
