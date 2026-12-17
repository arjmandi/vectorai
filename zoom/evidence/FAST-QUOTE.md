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
