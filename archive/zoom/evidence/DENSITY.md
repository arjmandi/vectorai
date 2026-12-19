# How many different questions make reuse worthwhile?

**On this workload, about two per source to save time and three for a twofold gain over recomputing.** The higher the demand, the greater the benefit of storing the writer's work. The simplest cache was faster at high demand. A compact representation had a clear advantage in payload size.

[Plan](../DENSITY.md) · [Service](../src/density.py) · [Timing table](../results/density_test_report.csv) · [Crossings](../results/density_test_cross.csv) · [Memory](../results/density_test_memory.csv) · [Replication](../REPRODUCE.md#ct-vary-the-number-of-questions-about-one-source)

## What a distinct question means

Take a title and sentence, then ask for one of 25 named properties. A person might ask where the subject was born and later ask who their children are. The initial reading can store a decision for both. We never requested the same title, sentence and property twice. All 9,812 sources first appeared in the original 10,000 requests. In each subsequent round, bring each source up to at least one more distinct requested property until every property has been asked about every source. This setup measures repeated use with a fixed vocabulary of questions. Serving an arbitrary new question about a novel is harder.

All methods start with their files on disk and no encoded input. The first request for a source pays for the source read. Even a direct reader can share work across questions for the same source within a batch. We time loading, tokenization, model work, extraction and serialization of actual text and addresses in local batches of at most 512. Data preparation and network transfer are outside the clock. Each column gives the mean total seconds on two CPU threads over three different orders.

| Different calls so far | On demand, optimized | Keep scores | Compact addresses | Expanded addresses | Keep strings and addresses |
|---:|---:|---:|---:|---:|---:|
| 10,000 | **1.527** | 1.619 | 1.549 | 1.586 | 1.622 |
| 19,631 | 2.858 | 1.644 | **1.567** | 1.594 | 1.627 |
| 29,436 | 4.222 | 1.667 | **1.584** | 1.601 | 1.630 |
| 39,248 | 5.577 | 1.691 | **1.601** | 1.608 | 1.634 |
| 78,496 | 11.008 | 1.782 | 1.667 | **1.634** | 1.647 |
| 156,992 | 21.880 | 1.964 | 1.799 | 1.687 | **1.672** |
| 245,300 | 34.278 | 2.165 | 1.949 | 1.751 | **1.701** |

The earlier, unoptimized on-demand implementation took 36.906 seconds for the last row. All six methods returned byte-identical results at every recorded block, in every run. Only the original 10,000 questions have independently marked answers, on which the [same set reader](ABSENCE-COST.md) reached 82.24 F1. The other 235,300 requests test cost and consistency. They tell us nothing new about the accuracy of the writer.

## Two different comparisons

**Against reading the source again.** The compact representation took less time from round two onward in all three orders. Its speed ratio at three questions per source was **2.67×** with a range of 2.60–2.71. The final ratio was **17.59×**, ranging from 17.23 to 17.82. These are observed crossings at specific rounds. They depend on the mix of new sources and return visits. They are not universal break-even constants.

**Against keeping the answers.** At maximum demand, keeping the complete strings saved another 0.248 seconds compared with compact addresses. Its ratio against recomputing was **20.16×**. At the beginning the compact version was slightly faster than an expanded table. It never reached double the speed of the best alternative allowed to remember the output.

## What a smaller record buys

For all 245,300 possible decisions, the per-source compact records totaled **221,635 bytes** in binary. The expanded addresses took 1,198,176 bytes as JSON, and the complete replies 3,142,229 bytes as JSON. Keeping the original numerical scores and positions took 90,704,848 bytes, allowing the rule to be revisited. The price of the compact representation is that one fixed decision has already been made. Changing its refusal threshold can require another read.

These sizes are measured payloads in the stated formats, excluding keys, input text, model weights and runtime objects. They do not measure memory residency or an optimal compression ratio. The [separate portable file](ABSENCE-COST.md#what-can-be-thrown-away) also compresses the text and decisions together.

[Order of questions and answer hashes](../results/density_test_input.csv) · [Individual passes](../results/density_test_times.csv) · [Writer and clock](../experiments/density_clock.py)
