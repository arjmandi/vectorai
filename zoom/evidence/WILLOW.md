# A smaller exact read can still take longer

[Design](../WILLOW.md) · [Test contract](../WILLOW-TEST.md) · [Derivation](../THEORY.md#838-a-lossless-direction-whose-first-bits-give-an-approximation) · [Measurements](../results/willow_summary.csv) · [Paired comparisons](../results/willow_paired.csv)

**All 57,600 winning cells agreed with a full scan.** With a single lossless description in order of precision, deciding which cell won inspected 110.75 MB instead of 353.89 MB. The direct scan inspected 3.20 times as much data [3.17, 3.22]. In memory it took 31 milliseconds, against 359 for the selective calculation. The numerical access target passed. The speed target failed.

## What was recovered?

A question and one of 32 candidate regions from the [eight-cell reader](GROVE.md) define a choice among eight 384-dimensional directions. Return the first cell with greatest dot product. This is a question about a learned field. It does not grade the quotation. In 60 books we verified the exact restoration of **289,661,952 half-precision coordinates**, including the unrequested regions, for each of the five encodings. Direct scalar accumulation in binary64, the original reduction and a faster vectorized reduction agreed on the winner. None of the observed maxima tied. Separate tests include ties and both zeros.

The earlier correction code spent 385.79 MB because unresolved comparisons fetched their full vectors again. Here each further bit narrows the possible magnitude without repurchasing any prefix. We train a shared table on the magnitudes in 24 other books. It places fine boundaries where they reduce the expected squared error. The final suffix distinguishes every value, including any unseen in training. Each candidate has a rounded-up residual length. Combining this bound with the stored squared length of the original direction gives a second valid interval. Intersect all intervals obtained so far. A candidate is safe to remove when its upper bound falls strictly below the best lower bound. If several rivals remain after 11 bits, read the remaining bits of those rivals only.

| Precision reached | Comparisons settled so far | Cells still requiring bits |
|---|---:|---:|
| 4 bits | 13,918 | 197,389 |
| 5 bits | 27,576 | 97,793 |
| 6 bits | 39,330 | 47,100 |
| 7 bits | 47,371 | 23,242 |
| 8 bits | 52,180 | 11,565 |
| 11 bits | 56,882 | 1,448 |
| Exact suffix | 57,600 | 0 |

Only 718 comparisons needed an exact suffix. All 460,800 requested cells were charged for the first four bits. The [stage records](../results/willow_levels.csv) also include a separate audit of 1,920 comparisons that reads everything at every depth. Its root mean squared score error fell from 0.00607 to 0.0000476. Early point estimates can choose the right cell much sooner than we can certify it.

## What helped?

All sizes below are decimal MB. Storage counts the entire bank of 754,328 cells from 94,291 regions, including lengths and offsets specific to the indicated method. The selective calculation physically ran in C++ on resident packed data. Logical reads count each code, bound and required tail byte, excluding cache-line amplification. Median of three timed runs per book, with methods in different orders, summed over all books. Intervals use 10,000 paired whole-book resamples.

| Description and bound | Whole bank | Logical reads | Seconds |
|---|---:|---:|---:|
| Direct, scalar | 579.32 | 353.89 | 0.577 |
| Direct, vectorized | 579.32 | 353.89 | **0.031** |
| Original half bits, norm | 591.39 | 174.33 | 0.905 |
| Rank among half values, norm | 555.19 | 150.19 | 0.700 |
| Fixed-width remapping, norm | 591.39 | 118.22 | 0.421 |
| Uniform spacing, norm | 623.31 | 171.42 | 0.885 |
| Fitted spacing, norm | 526.70 | **109.93** | 0.350 |
| Fitted spacing, norm and projection | 529.72 | 110.75 | 0.359 |

The last row was the primary design. The projection removed more rivals but required lengths on every query. It cost 821,623 extra bytes overall and about 9 ms. The norm alone was better. The primary method took 3.45 seconds to write after computing the vectors, with 1.32 more for a separate full restoration check. Charging its 11,264-byte dictionary once leaves a 3.195× payload ratio. The expanded lookup occupies 35,840 bytes. Neither the 3.2× payload ratio nor the 8.6% reduction in whole-bank storage describes the storage of the entire book reader.

## When would a slower calculation make sense?

Under the [serial transfer model](../THEORY.md#841-stop-after-the-last-possible-rival), add the same transfer charge per logical byte to each local time. At the measured values, selective access wins below **740 MB/s** [717, 763] and would reach a doubling only below **192 MB/s**. This assumes zero request overhead and full use of the bandwidth. No storage or network device was measured. On the resident data the optimized direct scan was 11.74× faster. As a fraction of whole-book service these cells are a small cost, and earlier experiments found no reliable improvement in the delivered excerpts from keeping them.
