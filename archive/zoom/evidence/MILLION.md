# What happens when fields grow extremely large?

**One million positions can carry almost one million price changes, or just a single jump from nothing to everything.** Both outcomes arose under a structured probability law. In a separate dense problem a proof explains why extra numerical precision alone cannot supply an intermediate explanation.

[Single-topic solver](ANCHORS.md) · [Dense problem](../SHEET-EXTREMES.md) · [Partial credit](../SHEET-WEIGHTS.md) · [Proofs](../THEORY.md#240-a-collapse-in-the-number-of-views-is-sometimes-unavoidable) · [Run the experiment](../REPRODUCE.md#ay-a-million-positions-without-a-neural-download)

## The single-topic test

Generate 1,048,576 positions and known transitions. For the variable-cost settings their combined lengths are 33,006,986 synthetic words. We store an arrival code per position and arrays describing the price changes. The times are medians of three trials for the log scan and probability envelope together. MB uses decimal units. Counts include endpoints.

| [Synthetic case](../results/anchor_scale.csv) | Log views | Probability views | Probability schedule, MB | Seconds |
|---|---:|---:|---:|---:|
| Independent | 1,048,576 | 12 | 4.19 | 0.439 |
| Blocks | 32,696 | 2 | 4.19 | 0.312 |
| Rare events | 638,237 | 55,672 | 5.75 | 0.539 |
| Correlated | 656,534 | 2 | 4.19 | 0.498 |
| Nearly tied | 74,910 | 2 | 4.19 | 0.366 |
| Falling rates | 1,048,577 | 989,994 | 31.91 | 0.677 |
| Unit costs | 1,048,577 | 2 | 4.19 | 0.402 |

An explicit mask byte per position and per possible total word limit would take 34,610,334,400,512 bytes for a variable-cost case. That figure is arithmetic. It does not measure storage savings against a good index. It does not include text, model weights, probabilities, headings or layout. The [compiled method](../src/claim_anchor.py) exploits the chain and the objective. It does not generate an arbitrary billion-pixel image or show the quality of summaries for a million real phrases.

**Precision matters near ties.** Against exhaustive price calculations at 32, 128 and 512 positions, and additionally at 2,048 for unit costs, the largest measured regret was below $4\cdot10^{-16}$. In the falling-rate examples, the lists of enabled positions differed at 538 compared costs, with 85,599 differing bits. Those transition probabilities fall from 0.1 to $10^{-71}$. A tiny reward error can coexist with a very different display. The million-position row was beyond this direct comparison. The table of [limited recursion](../results/anchor_scale_limits.csv) also tests lower search caps. Disagreement and value loss must both be reported.

## The dense 17-topic test

At 17 topics and 1,048,576 positions we supplied 17,825,792 pairs of transition inputs. In a fixed random order, only [2,822 increments](../results/sheet_extremes.csv) survived the original arithmetic. Tracking the logarithms recovered all 1,048,576 positive increments. Real documents did not have this density. The corresponding [123-document audit](../results/sheet_extremes_test.csv) found no underflow of increments with shared or public inputs and 28 absent in ordinary arithmetic for lexical inputs. The general all-or-nothing certificate established no such collapse on those documents.

The synthetic problem rewards complete evidence, given a requirement exists. A hidden position can fail the test. For a set of hidden positions the [integer bound](../THEORY.md#241-an-integer-certificate-for-the-dense-field) controls the probability that none matters, using lower bounds on their individual risks. It applies to every subset, including the best. At half the positions shown the [upper bound](../results/sheet_hard.csv) is below $2^{-30069}$. At any linear price, the optimal choices reduce to the extremes. The numerical repair found positive intermediate increments. It could not make any of those intermediate sets optimal.

## Change the reward

Give weight $a$ to complete evidence, the rest to the fraction of expected required counts displayed. Charge one per position. Both terms are zero at the empty view and one at the full view. The complete-evidence and graded objectives answer different questions.

| [Completeness weight](../results/sheet_weights.csv) | Certified number of intermediate displays | Size of the last jump |
|---:|---:|---:|
| 0 | 1,048,575 | 1 |
| 0.01 | 940,513 | 108,063 |
| 0.05 | 472,272 | 576,304 |
| 0.10 | 175,526 | 873,050 |
| 0.20 | 7,608 | 1,040,968 |
| 0.25 | 523 | 1,048,053 |
| 0.30 | 12 | 1,048,564 |
| 0.33 | 1 | 1,048,575 |
| 0.34 | 0 | 1,048,576 |

The [integer enclosure](../results/sheet_integer.csv) puts the transition between 0.3300967331834802 and 0.33009673318348115 for this input. The [argument](../THEORY.md#243-find-the-final-jump-and-the-critical-weight) bounds the effect of small complete-set probabilities on competing orders and checks the final jump. The same proof method was inconclusive at 0.001 and 0.0025, which are excluded from the certified counts above. No general human-preference threshold follows from this example. The design implication is to display partial coverage and certainty of a complete citation separately.

## Which solver was correct in the 538 disputed cases?

A [follow-up with exact integer comparisons](DYADIC.md) found that the compiled planner agreed with the exact answer in all 538. The all-allowances floating reference lost distinctions. On a separate test near switching prices, even a correct list of views could still return a wrong answer to a particular floating query. The follow-up gives an exact rounded lookup for the independent laws.
