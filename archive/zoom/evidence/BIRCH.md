# Can a smaller answer model point to the right quotation?

[Plan](../BIRCH.md) · [Frozen choices](../output/birch-choice.json) · [Validation](../results/birch_validation.csv) · [Test counts](../results/birch_summary.csv) · [Paired changes](../results/birch_matched.csv) · [Cost derivation](../THEORY.md#837-what-a-prefix-tells-us-about-changing-neural-costs)

**The strongest compressed reader still needed the teacher.** On the same 9,040 reads, training an eight-layer model on intermediate changes as well as final answers improved the result from 2,611 to 2,651 complete quotations. The 12-layer teacher found 2,735. A 40-hit gain over a matched student left 84 missing relative to the teacher and 31 below the quality floor. All three used the same 1,412,973 unpadded joint tokens.

## What was held constant?

The book was encoded once, passage first, with Bekko. We kept the same 32 regions per question and the same prior before reading. We replaced the joint question and region model and the three estimators that consume its reply. Those estimators were trained separately on replies from each frozen model on the same 24 fitting books. Across 100 books each neural reader saw exactly the same 96,000 pairs, accounting for 14,950,365 input tokens each. The 1,248,000 paid observations were collected to test counterfactual choices. An adaptive decision sees only observations it has bought. At zero reads every reader returned identical excerpts.

The [rule for model selection](../BIRCH-VIEWS.md) required 700 of 1,440 validation views. **None of 4,407 settings reached 700.** As specified, we selected the highest count first in that case, then used cost to break the tie. Both the teacher and the eight-layer trajectory student reached 695. The latter was cheaper. Its rule used the initial scores to call between two and eight regions in a single batch, before seeing the replies. The evaluation counts below use 60 other books, 30 questions per book, with 48, 112 and 224 words per view. This is exploratory on a familiar collection.

## Was there a benefit from learning intermediate changes?

Each entry below is the number of successes on 5,400 views, with the trajectory student’s difference from the same-size endpoint-only student in parentheses. Both bought precisely the same regions at every fixed depth. The work within each pair is equal.

| Student depth | One read | Three reads | Seven reads | All 32 reads |
|---|---:|---:|---:|---:|
| 4 layers | 2,411 (−22) | 2,467 (0) | 2,495 (+25) | 2,493 (+22) |
| 6 layers | 2,463 (−6) | 2,549 (−24) | 2,560 (−31) | 2,556 (−38) |
| 8 layers | 2,490 (+6) | 2,610 (+35) | 2,648 (+36) | 2,646 (+33) |
| 12-layer teacher | 2,559 | 2,679 | 2,731 | 2,734 |

At three reads the eight-layer student repaired 109 outcomes and spoiled 74, a net +0.65 point [0.02, 1.26]. With all reads the six-layer version lost 0.70 point [−1.35, −0.06]. On the primary eight-layer schedule there were 123 gains and 83 losses against its endpoint counterpart, +0.74 point [0.02, 1.44]. Against the teacher on the same schedule there were 171 gains and 255 losses, −1.56 points [−2.69, −0.44]. Intervals resample whole books together 10,000 times and are unadjusted for the many choices. This is evidence for one depth on a particular task. The sign of the effect depends on depth.

Even allowing the best test result among the recorded choices, no compressed system passed. The highest was 2,652 for the eight-layer trajectory student in two rounds. The best released reader results were 2,540 for each of the six-layer MRQA and 12-layer narrow ELECTRA readers. The most efficient two-layer reader peaked at 2,384, only 20 above using no joint model. Reading more cannot compensate for a weak observation in this comparison.

## Timing the same calls on all evaluation books

These [times and intervals](../results/birch_timing.csv) include input preparation, neural calls and postprocessing for all 57,600 region pairs per model. The scanned cells are fixed. They exclude finding the candidates, fitting the trees and delivering text. The columns on arithmetic count dense products at the actual unpadded lengths and compare with the 12-layer teacher.

| Reader | Parameters in half precision, MB | Seconds | Speed | Arithmetic reduction |
|---|---:|---:|---:|---:|
| Teacher | 66.72 | 169.78 | 1.00× | 1.00× |
| Four-layer trajectory | 38.03 | 71.55 | 2.37× | 3.00× |
| Six-layer trajectory | 45.13 | 95.94 | 1.77× | 2.00× |
| Eight-layer trajectory | 52.23 | 121.46 | 1.40× | 1.50× |
| Two-layer MRQA | 8.74 | 23.32 | 7.28× | 47.80× |
| Four-layer Mini | 22.21 | 44.25 | 3.84× | 6.54× |
| ELECTRA | 26.97 | 85.00 | 2.00× | 2.17× |

The two-layer model spent just 6.25 of its 23.32 seconds on neural work. A smaller network exposes the time needed to prepare the next request. The [live comparison](../BIRCH-LIVE.md) charges for the rest of the prepared service as well.

## The cost of reaching a given quality

Count a trillion dense multiply-accumulates as one unit. The primary method spent **21.38** units for 2,651 matches. It was 1.57 points behind the original exhaustive reference [−2.93, −0.28]. The [mixture of fixed choices](../results/birch_mixtures.csv) among just these 429 settings needed 20.01 units to reach 2,682. The fixed control could use the teacher three times on 85% of requests and four times on the others. Even this narrower panel contained a better point in both dimensions.

When we included the earlier 989 fixed plans, reaching 2,682 cost 15.26 units. At the primary method’s cost the best expanded mixture achieved 2,706.38 expected hits, an advantage of 1.03 points [0.38, 2.23]. The old one-pass adaptive choice from the previous study used 15.41 units for 2,717 hits. The [intervals and missing comparisons](../results/birch_prices.csv) include cases where a fixed panel cannot meet the required count. There was no supported doubling.

## A change in the teacher

The original and repeated teacher runs used the same weights. Changing the batches affected 4,049 of 96,000 margins and seven leading endpoint pairs. Refitting on these newly computed replies changed the downstream trees. At 32 reads there were 452 different starts in 5,400 displays, 12 additional matches and 27 lost. The [separate comparison](../BIRCH-CROSS.md) swaps the replies and trees independently. It is important to establish which step changed the apparent standard before drawing conclusions about smaller networks.
