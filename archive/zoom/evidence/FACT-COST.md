# When should the reader write down an answer?

[Service design](../FLOWS-SERVE.md) · [Accuracy on all 12,576 questions](PREDICATES.md) · [Index without a model](ARCHIVE.md) · [Test records](../PREDICATES-LIVE.sha256)

**The strongest practical result here is the price of changing the display.** Once 10,000 questions had answers, quoting their sources in full took 51.52 milliseconds in total with the sources ready. Processing all candidate articles in advance was much more expensive than answering the same 10,000 questions on request. The arrival pattern determines whether a prepared answer earns its cost.

These are exploratory measurements on a specialized system for the first 10,000 distinct April 2Wiki development questions in the predetermined order. Each request includes ten candidate articles. Known article facts from training can answer part of the question. We timed two interleaved passes on a local M1 Pro, two neural CPU threads, blocks of 512 questions or fewer and sub-batches up to 128. Times start at decoded unordered inputs in memory and include selection, inference, any new article writes, formatting and serialization. Network, initial data acquisition, training and grading are outside. We give local loading separately. A batch divided by its size estimates throughput, not latency of a single arrival.

## A familiar relationship, one phrase per role

All first six policies below return the same grades. The writer projects a sentence into starts and ends of a phrase for each of 34 known properties. These decisions can be retained as a pair of addresses. The requests present 100,000 articles with 45,940 distinct title and body pairs. In the 24,402 requested roles, previously observed facts cover 12,859. The remaining 11,543 calls contain only 574 repeated source–role addresses.

| [One phrase](../results/fact_apr_dev_live_peak.csv) | Seconds including writes | With loading | Writer calls to new inputs | Answer F1 | Joint exact |
|---|---:|---:|---:|---:|---:|
| Read even for previously observed facts | 14.21 | 14.74 | 24,402 | 90.28 | 79.51 |
| Check prior, then always read | 9.07 | 9.61 | 11,543 | 90.28 | 79.51 |
| Retain requested property only | 8.75 | 9.32 | 10,969 | 90.28 | 79.51 |
| Retain all 34 winning phrases per new source | 9.03 | 9.55 | 10,648 | 90.28 | 79.51 |
| Retain raw scores for all properties | 8.72 | 9.25 | 10,648 | 90.28 | 79.51 |
| Encode every candidate in advance | 20.28 | 20.80 | 45,940 | 90.28 | 79.51 |
| Use observations alone | 3.81 | 4.20 | 0 | 40.55 | 25.87 |
| Remove all observations, use writer | 12.33 | 12.86 | 21,165 | 85.88 | 72.07 |
| Local control, observations allowed | 8.73 | 9.25 | 10,969 | 89.55 | 78.48 |

The [prepaid system](../results/fact_apr_dev_live_peak_prepay.csv) spent 16.41 seconds building 1,561,960 addresses. Once ready, the same service cost 3.87 seconds, a [2.26× advantage](../results/fact_apr_dev_live_peak_timing.csv) [1.96, 2.48] over retaining requested properties from scratch. Charging the write reversed that to 0.43×. A repeated workload also warms the on-demand alternative. Dividing the build cost by this first-pass difference cannot identify a break-even number of future questions.

For the compact alternative, a new writer call creates an eight-byte position record. During this run those records took 87,752 bytes. Retaining full numerical scores took 442,819,890 bytes. These are payloads and exclude the source, keys and runtime allocations. The [separate archive](ARCHIVE.md) tests packing the whole library and removing the writer.

### Following an existing answer

The [display experiment](../results/fact_apr_dev_live_peak_zoom.csv) used the requested-property system. Preparing the unordered inputs again took 584.26 ms once. After that, reloading the serialized answers and writing 10,000 sets of phrases took 20.95 ms, supporting sentences 44.48 ms and full cited articles 51.52 ms. The two larger views validate the positions against the text. Output sizes were 2.84, 4.16 and 15.75 MB. These operations do not change any selection or improve a wrong answer. They expose its evidence to a reader.

## The cost of allowing several facts

| [Reader](../results/fact_apr_dev_live_many.csv) | Seconds | With loading | Answer F1 | Exact sentences | Exact claims | All together |
|---|---:|---:|---:|---:|---:|---:|
| One phrase | 8.75 | 9.38 | 90.28 | 91.05 | 81.18 | 79.51 |
| Four proposals | 10.97 | 11.50 | 91.57 | 91.52 | 85.22 | 83.48 |
| Sixteen proposals | 14.12 | 14.65 | 91.59 | 91.68 | 85.71 | 83.97 |
| Local model, sixteen | 14.08 | 14.61 | 90.97 | 91.32 | 84.89 | 83.14 |
| Sixteen, no early prior check | 23.38 | 23.92 | 91.59 | 91.68 | 85.71 | 83.97 |
| Sixteen, full routing graph | 27.85 | 28.38 | 91.61 | 91.71 | 85.65 | 83.92 |
| Full graph, no early check | 36.22 | 36.75 | 91.61 | 91.71 | 85.65 | 83.92 |

Replacing one phrase with sixteen candidates gained [4.46 joint points](../results/fact_apr_dev_live_many_effects.csv) [3.59, 5.62]. Four instead of sixteen saved [1.29×](../results/fact_apr_dev_live_many_timing.csv) [1.27, 1.32] and lost 49 complete answers on net [0.26, 0.84] points. The flow beat the comparable local model by 0.83 points [0.38, 1.46] at almost exactly the same cost. The 3.30× difference between the slowest configuration and the four-option reader includes two avoidable costs. It is not a twofold advance over the cheapest comparable reader.

## Selective extra reading

The following arms all use the full routing graph and one phrase per role. This holds the output requirement fixed. The more expensive reader is a six-layer attention model. The observed group of 10,000 differs from the complete development set.

| [Extra reader policy](../results/fact_apr_dev_live_switch.csv) | Seconds | With loading | New deep reads | Answer F1 | Sentences | Claims | Joint |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cheap alone with screening | 21.79 | 22.43 | 0 | 90.30 | 91.07 | 81.12 | 79.46 |
| Cheap, no upgrade | 27.61 | 28.15 | 0 | 90.30 | 91.07 | 81.12 | 79.46 |
| Confidence | 52.03 | 52.72 | 891 | 90.81 | 91.59 | 82.17 | 80.56 |
| Risk | 44.85 | 45.54 | 1,510 | 90.76 | 91.42 | 82.48 | 80.83 |
| Joint decision | 49.69 | 50.40 | 1,182 | 90.96 | 91.77 | 82.76 | 81.20 |
| Deep immediately | 127.01 | 127.77 | 10,972 | 91.35 | 92.20 | 83.33 | 81.75 |
| Always upgrade | 137.25 | 137.93 | 10,972 | 91.35 | 92.20 | 83.33 | 81.75 |

The joint policy ran [2.56× faster](../results/fact_apr_dev_live_switch_timing.csv) [2.46, 2.63] than deep immediately and lost [0.55 joint points](../results/fact_apr_dev_live_switch_effects.csv) [0.18, 1.08]. The simpler risk policy finished 1.11× faster than joint while losing 0.37 joint points [0.10, 0.76]. Buying fewer articles did not guarantee shorter elapsed time. The [width experiment](../results/fact_apr_dev_live_size.csv) with cheaper routing also reached 80.51 joint at 12.45 seconds. Its exact claim score was 1.32 points below the matching deep reader. Choice of quality constraint matters.

**Checks.** All 31 method-by-group runs reproduced the recorded predictions on 10,000 cases each. Both passes agreed byte for byte within a method. Intervals are descriptive, unadjusted 95% paired resamples of 20 timing blocks (10,000 draws, fixed loading and build) or 5,865 connected title groups (2,500 draws, largest group 2,270). These are correlated comparisons, not independent replications. See the [clock](../experiments/fact_clock.py), [verification](../experiments/fact_times.py) and [earlier controls](PREDICATES.md).
