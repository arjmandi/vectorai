# How far can an answer field scale?

**A million positions give 500,000,500,000 possible intervals.** We built an exact index for changing the interval-count forecast and the display price on six synthetic fields of that size. The smallest needed **six rows**. The largest needed **2,999,997 rows** in our construction. The original two endpoint scores per position already form a strong alternative. A reusable index can be smaller or much larger than those scores.

[Question](../CENSUS.md) · [Scaling design](../CENSUS-SCALE.md) · [First improvement](../CENSUS-COMPACT.md) · [Second improvement](../CENSUS-DEFECT.md) · [Proofs](../THEORY.md#516-separating-the-number-of-intervals-from-their-locations) · [Reproduce](../REPRODUCE.md)

## What is actually in a row?

An opening score and a closing score at every source word define the weight of each collection of disjoint intervals. We sum these weights in eight states, tracking whether an interval is open and whether zero, one, two or at least three intervals have finished. The calculation distinguishes the chance of any answer from its location.

Each row contains two source offsets and three numbers. The numbers are the probabilities that this item occurs **given one, two or at least three intervals**. A four-way forecast supplies the weights for a dot product. Its zero-interval probability competes with the leading item. For a fixed forecast, lowering the display charge reveals more items while retaining the earlier ones. Changing the forecast can revise the answer. The index supports all feasible forecasts and all charges at or above 0.20. Changing the neural scores, replacing the question or asking for a lower charge generally requires a new calculation.

If two appearances of a name count as one answer, we compute the probability that a first appearance occurs. If each address counts separately, we can discard more potential leaders by comparing a longer interval with shorter ones. Neither calculation needs a quadratic table of scores as an input. An index that is sufficient for these decisions cannot reproduce the original field or the text by itself.

## What happened on real questions?

We used the [existing MiniLM opening and closing forecasts](ENUMERATION.md) on the 1,574 questions held aside in expanded MultiSpanQA training. They covered 354,771 source words in total. These are **already computed outputs for those questions**, with 512-token input windows. No million-token neural inference was performed here.

| Identity | Possible pairs or rectangles | Retained rows | Two offsets and three probabilities per row |
|---|---:|---:|---:|
| Each distinct normalized name per question | 31,347,917 | 8,782 | 281,024 bytes |
| Each source interval, first search | 51,748,304 | 571,409 | 18,285,088 bytes |
| Each source interval, stronger screen | 51,748,304 | **6,662** | **213,184 bytes** |

The real address screen removed 564,747 possible leaders from the initial output. It still evaluated 576,868 candidate pairs exactly. In [25,184 comparisons](../results/census_compact_real.csv) covering four count forecasts and four prices for every question, the two address methods always agreed. For 64 prespecified questions of at most 192 words we also compared against full enumeration. We found **zero changes across 2,048 decisions** on addresses and names. With the original count weights the greatest probability difference on names present in both menus was below $1.3\times10^{-13}$. Using those weights at the four prices reproduced the original ordinary reader's answers on all 1,574 questions.

We counted 32 bytes per useful row. The [current array implementation](../results/census_search.csv) also keeps one zero column, so the smaller address table used 266,480 bytes of arrays. Both sizes omit per-question boundaries, four class totals, original words, models and working memory. The two original endpoint channels need 2,838,168 bytes at 32 bits per score, before offsets or compression. These counts describe the stored numerical outputs. They are not end-to-end file compression or latency measurements.

## What happened at a million positions?

| Exact-address field | First search | Improved search | Improved row payload |
|---|---:|---:|---:|
| All endpoint scores equal | 1,000,000 | 1,000,000 | 32.00 MB |
| Six isolated peaks | 1,000,000 | **6** | 192 bytes |
| Independent Gaussian scores | 1,662,411 | 770,824 | 24.67 MB |
| Interval score rises with length | 1,999,999 | 1,999,999 | 64.00 MB |
| Final opening perturbed | Quadratic scan | 2,999,997 | 96.00 MB |
| Second opening perturbed | Quadratic scan | 1,999,999 | 64.00 MB |

[First measurements](../results/census_large.csv) · [All measured sizes](../results/census_compact_fields.csv) · [Measured versus derived work](../results/census_compact_growth.csv)

Each original synthetic pair of channels used **16 MB** in binary64. Only the six-peak case gave a smaller row payload here. That case itself has a much simpler description if the generator is known. The two entries marked quadratic describe the original rule's number of contenders analytically. We did not allocate those triangles. The improved output counts are measured. In the first search a perturbation of the final score already forced 524,800 candidates at 1,024 positions.

The first useful shortcut is a conservation law. The sum of the probabilities for all addresses in a class is its expected number of intervals. This limits how many can meet a positive price. The difficulty is that one name can beat silence even below price. We exclude addresses that cannot win that first position and certify others by moving an interval to the front without lowering the weight of any path containing it.

## Where does the saving break?

A local change at the beginning or end of an otherwise regular field can be handled in linear work here. Move the same opening perturbation to the **middle**, and the present certificate still tests $n+n^2/4$ leading candidates for even $n$. At one million positions that is **250,001,000,000**. This figure is calculated, not executed. A second counterexample with unequal slopes leaves all pairs. The algorithm has no general subquadratic guarantee.

We [corrected an endpoint condition](../CLARIFICATIONS.md#closing-a-translated-interval) in the proof and repeated the full second experiment. All three result tables were byte-identical. These controls check the mathematics. Answer quality depends on whether the learned count and endpoint scores describe the right evidence, which is a separate experiment.

A [follow-up using interpolation](CHORD.md) reached a million positions on both the middle change and unequal slopes. A concave example defeats that new test.
