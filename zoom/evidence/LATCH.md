# Can we price a quotation while reading it?

**Yes. For one price the reader needs only one undecided boundary.** Each new score either replaces the pending boundary, leaves it alone or commits it permanently. It can write completed boundaries as it goes. The [proof](../THEORY.md#465-a-one-price-solution-with-no-traceback) derives the exact comparison and tie rule. The [timed implementation](../native/latch.cpp) does not store a traceback.

[Question](../LATCH.md) · [Earlier experiment](RATES.md) · [Algorithm](../src/latch.py) · [Tests](../tests/test_latch.py) · [Cost by number of prices](../results/latch_test_results.csv) · [Individual passes](../results/latch_test_totals.csv) · [Reproduction](../REPRODUCE.md)

## Which work is worth reusing?

A neural writer supplied 4,418,932 token positions in 120,000 question occurrences. At a given price most rows return either nothing or one quotation. For several prices it can be worth keeping the first two critical prices for each row and the first pair of addresses. If the answer requires two or more quotations, either read a complete field of critical prices or solve just that row at the new price. With a declared minimum price of −2 we can first discard all events that will never be active in the allowed range. Both procedures get that option.

The clock includes construction and writing a row directory and every active endpoint to memory at each price. Neural work precedes the clock. Each entry below is the median total in milliseconds for **all** rows across five passes, with the methods run in varied orders on one thread. In the first schedule everyone receives the same price at each step. The second uses a separately permuted order in each row. Neither method sees the future prices. Output verification and constructing the external workload are outside the clock.

| Method | Minimum price | 1 common | 3 common | 65 common | 257 common | 257 individual | Retained MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Solve each row online | None | **11.80** | 34.66 | 728.62 | 2,870.49 | 2,863.77 | 35.83 |
| Earlier two checks | None | 22.25 | **24.57** | 61.07 | 170.87 | — | 39.67 |
| Two checks, solve hard rows | None | 27.36 | 29.15 | **56.48** | **140.66** | **158.00** | 39.67 |
| Two checks, read hard rows | None | 56.03 | 57.14 | 78.93 | 146.15 | 162.70 | 75.02 |
| Discard, solve hard rows | −2 | 13.27 | **13.97** | 33.30 | 92.56 | **109.24** | 4.17 |
| Discard, read hard rows | −2 | 13.42 | 14.11 | **33.28** | **92.35** | 109.49 | 4.33 |

The reader had to go past two checks on just 341,345 of 30,840,000 row and price combinations. Each complete schedule wrote 14,946,588 endpoints plus the row directories, totaling 183,156,632 bytes. Retained space sums useful arrays across the ten input groups. It excludes returned output and can differ from allocated capacity. The online algorithm uses constant extra working space for each row in addition to the incoming scores and the output stream.

## Did compilation win?

The restricted field was 31.08× faster than solving every row afresh at every common price. It was **1.002×** as fast as the matched direct method. Their five-run ranges overlapped, 91.78–93.25 and 92.27–93.13 milliseconds respectively. With individual prices the direct method was slightly faster. The unrestricted direct shortcut was 1.21× as fast as the earlier leader at 257 common prices. Reading the complete field on the hard cases saved time at each step but cost more to prepare. The **2×** goal against the best equivalent alternative failed on both schedules.

For each pass every output digest matched the previous computations on common prices or the full critical-price scan on individual prices. The [154 numerical tests](../tests/test_latch.py) include critical values, near ties and empty rows. They concern the exact decisions implied by the supplied weights. A correct answer to the underlying natural-language question is a different test. See the [distinct-string reader](ENUMERATION.md) for what happens to actual names and their source positions.
