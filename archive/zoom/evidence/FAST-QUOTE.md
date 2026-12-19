# Can we compute uncertainty without listing every span?

**Yes, for this reader.** The new calculation took 32.85 ms for all 3,072 design questions. The original arrays needed 571.80 ms. A compiled implementation that still evaluates every legal span took 203.98 ms. The speed advantage over the compiled control was **6.21× for this step**. All three produced the same trained prices, purchases and final answers.

[Design](../FAST-QUOTE.md) · [Derivation](../THEORY.md#738-uncertainty-around-the-best-span-without-the-full-table) · [Numerical code](../native/quote_stats.cpp) · [Earlier reader](CONDUIT.md)

## Why it works

The model scores a phrase by adding the scores of its first and last tokens. The exponential of that sum is a product. For each possible start, we can sum the weights of the next 30 possible endings with just two pieces of a running sum. The same calculation in the opposite direction gives the probability of each end. From these two lists the reader recovers the uncertainty of the whole proposal and the chance that its words might shift. Only phrases touching the winner need an explicit overlap comparison.

We regenerated 476,532 token positions with the trained model and required the original measurements to match the archived answers. We shuffled three implementations five times, with the same model scores, 64-request batches and two temperatures. The table covers the choice of a span and its 24 uncertainty measurements. The compiled enumeration shares the efficient maximum calculation.

| Method | Median | Range | Changed measurements | Changed prices |
|---|---:|---:|---:|---:|
| Original arrays | 571.80 ms | 570.35–620.44 | 0 | 0 |
| Compiled enumeration | 203.98 ms | 203.70–210.16 | 0 | 0 |
| Moving sums | **32.85 ms** | 32.30–34.77 | 7 | 0 |

Only 7 of 73,728 binary32 measurements differed, by at most $4.77\times10^{-7}$. In exact arithmetic the expressions agree. The implementation uses different rounding orders. A threshold could fall between two computed values on another example.

[Inputs and reader digest](../results/fast_quote_source.csv) · [All repetitions](../results/fast_quote_time.csv) · [Changes](../results/fast_quote_statistics.csv)

## How much remains?

The original neural calculation alone took **4.67 seconds** in the measurement that produced those scores. At that price, even eliminating the 0.572 seconds entirely would give only about **1.12×** for the proposal as a whole. Retrieval, reading full passages and formatting still remain.

Before device timing we tested a separate full-precision implementation with the same positive path solve on the host. Of 1,429,596 scores after conversion to binary16, 416 changed. We saw one changed price, no changed purchase and no changed span. This CPU implementation was **slower**, taking 14.97 seconds against 4.74 for PyTorch. Both include the fast numerical readout, after loading and a warmup. These design measurements ran with a book experiment on the same machine. They do not measure throughput for a new collection.

[Processor timings](../results/fast_quote_cpu_times.csv) · [Sensitivity](../results/fast_quote_cpu_impact.csv) · [Path checks](../results/fast_quote_cpu_solves.csv) · [Parallel elimination](../THEORY.md#739-sharing-the-question-table-and-solving-the-path-in-parallel)

## Can the equation itself be evaluated faster?

**Yes. Moving only the path solve to the GPU improved proposal time by 1.32×.** The earlier one-thread implementation took 8.64 times as long as the new GPU implementation. This larger ratio includes a new model implementation and different hardware. Both include the fast numerical readout described above. Neither includes obtaining the documents or deciding which full paragraphs to buy.

The small model assigns a positive mass to each passage position and a conductance to each link between neighbors. Each of four groups exchanges one signal with the question. We stored the common attention once and multiplied by each group's scale. On the passage, substitute every other equation into the equations left behind. The result is a shorter path with the same sign guarantees. Repeat to a single position and reconstruct values in reverse. The active operations grow linearly and dependency depth grows logarithmically with the path length. Barriers and idle threads still have a cost.

| Method | Median, s | Changed scores | Changed spans | Changed prices | Changed purchases | Changed final choices |
|---|---:|---:|---:|---:|---:|---:|
| Original PyTorch, one CPU thread | 4.250 | 0 | 0 | 0 | 0 | 0 |
| MLX, 32-bit, path on CPU | 0.651 | 585 | 0 | 1 | 0 | 0 |
| **MLX, 32-bit, path on GPU** | **0.492** | **591** | **0** | **1** | **0** | **0** |
| MLX, mixed, path on CPU | 0.549 | 465,706 | 4 | 554 | 4 | 3 |
| MLX, mixed, path on GPU | 0.382 | 465,735 | 4 | 555 | 4 | 3 |

Same 193,134 parameters and frozen batches. All MLX rows in this table run the network on the M1 Pro GPU. The host alternatives transfer the intermediate path to the processor. The comparison used three synchronized shuffled rounds after warmup. Timing the original neural computation again gave a slightly different time from the separate readout experiment. The path arithmetic uses binary32 even for the mixed calculations. Score changes are counted among 1,429,596 actual token scores after rounding to the original binary16 format. Span changes were also checked using original source coordinates. A final choice compares the address and the location of a returned proposal. Two different addresses may contain identical words.

The 32-bit GPU calculation changed 5,400 uncertainty measurements, by at most 0.00547. Its single changed offer moved by 0.00112. No purchase, its order, or final choice changed. On the 872 requests where the original reader and its replacement both returned the proposal without a full read, none of the five implementations moved the source coordinates. The mixed-precision results still demonstrate why a small arithmetic error cannot certify identical actions.

The comparison tested 20 lengths from one to 512 and 192 scalar systems per length. Against the 64-bit solution the maximum state error was below $10^{-6}$ across serial, parallel reference and GPU solutions. The [residual bound](../THEORY.md#739-sharing-the-question-table-and-solving-the-path-in-parallel) was also checked for every path. As specified before timing, the faster 32-bit solution on these design inputs was used in the [live queue](../QUEUE-LIVE.md). Even halving proposal time again might leave the complete service too slow.

[Device results](../results/fast_quote_gpu_impact.csv) · [Timings](../results/fast_quote_gpu_times.csv) · [Path checks](../results/fast_quote_gpu_solves.csv) · [Setup](../results/fast_quote_gpu_setup.csv) · [Public replay](../experiments/fast_quote_replay.py) · [GPU code](../native/quote_path.metal)
