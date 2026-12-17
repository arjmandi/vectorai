# The price of checking a chapter

**We still missed 2× after compiling the entire reading loop.** On 949 descriptions the full order model took 60.15 ms and its adaptive counterpart 33.55 ms, a ratio of **1.793×**. Both were substantially quicker than in the previous trial. The previous word index also benefited and took only 18.28 ms. It got 23 fewer requests right than the adaptive model.

[Earlier experiment](GLIDE.md) · [Measurement plan](../GLIDE-FAST.md) · [Every result](../results/glide_fast_clock.csv) · [Breakdown](../results/glide_fast_pieces.csv) · [Rebuild](../REPRODUCE.md#is-time-the-compiled-string-to-chapter-service)

## How much reached the user?

Start with a description and a book already open. Keep the same word recognition, postings, features, classifier and stop decisions. Fuse processing of the request into one C++ call. The implementation skips disabled checks and interleaves four chapters while preserving the original order of each floating-point sum. Only individual spellings can be cached. A match compares the entire spelling even on a hash collision. The service never caches a sequence, a question or its answer.

| Reader | Correct of 949 | Book-weighted | Words read | Warm total, ms | Per request, µs |
|---|---:|---:|---:|---:|---:|
| Prior index, full | 833 | 92.86% | 243,064 | 18.28 | 19.26 |
| Order model, full | 861 | 94.18% | 243,064 | 60.15 | 63.38 |
| Repair the original end signal | 859 | 94.82% | 127,783 | 39.50 | 41.62 |
| One gap for every length | 850 | 93.82% | 94,078 | 35.01 | 36.90 |
| **A gap for each length** | **856** | **94.70%** | **86,899** | **33.55** | **35.35** |

The full order model took 57.92 to 62.92 ms over seven shuffled rounds. The adaptive reader took 33.12 to 34.34 ms. Even the slowest full round divided by the fastest adaptive one falls short of two. The comparison between 126.23 ms in the [earlier implementation](GLIDE.md) and 33.55 ms here would unfairly restrict the full reader's access to exactly the same implementation improvements.

Across eight methods and four services, all 30,368 decisions, stages, word counts, posting visits and check counts reproduced the frozen calculations. The greatest absolute confidence gap discrepancy was below 0.000000000000025. Every repeated call reproduced its own first answer including the margin. The primary quality result and the comparison with fixed mixtures are the previous observations. This is a timing study on familiar questions.

## Where did 64% fewer words save only 44% of time?

| Separate instrumented pass | Reset, ms | Spellings, ms | Process chapter matches, ms | Score, ms |
|---|---:|---:|---:|---:|
| Prior index, full | 0.08 | 10.53 | 7.74 | 0.19 |
| Order model, full | 0.27 | 10.95 | 45.34 | 2.68 |
| Order model, adaptive | 0.24 | 4.68 | 22.04 | 6.97 |

The adaptive reader scored 2,499 times versus 949 for full reading. The 4.29 ms difference is larger than the distance to the twofold goal. However, the extra scoring determines when it can stop. Erasing that charge from the bill would confer free information. Processing matches is still the largest item. The reader visited 41.0% of the postings, at 48.6% of the full matching time. The internal counters omit some call overhead and add their own instrumentation. They explain the scale of these costs. We use only the separately timed service for the speed test.

When starting with empty spelling caches on each title, the three readers took 127.76, 168.20 and 84.93 ms respectively in one descriptive pass. The order model ratio was 1.98×. The book, code and stemmer were already loaded in both conditions. All prices are for one CPU thread on a shared machine with GPU work running. They exclude opening the book, preparing its features and fitting the reader. These measurements cannot establish a speed advantage over the faster simple index at equal quality.

[Phase counters per title](../results/glide_fast_phases.csv) · [Seven rounds](../results/glide_fast_costs.csv) · [Decision checks](../results/glide_fast_answers.csv) · [Service setup](../results/glide_fast_setup.csv) · [Program](../native/glide_fast.cpp)
