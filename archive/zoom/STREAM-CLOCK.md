# Time the reader from an actual question

[Contract](STREAM.md) · [Time by implementation](results/stream_times.csv) · [Choices](results/stream_pick.csv) · [Exact comparison](WATER-LIVE.md)

**15 December.** In two passes through the four familiar titles with both representations, the best full scan processed eight directions together. It took 1.891 seconds. The fastest adaptive rule used one weighted mean per passage, opened the eight greatest upper bounds, then checked every remaining bound against the evolving threshold. It took 1.179 seconds. The four-type method took 1.623 seconds. All 29,232 returns agreed on addresses and score bits. The shared input preparation across those 1,624 calls per method took 8.547 seconds. These workloads use saved query vectors or codes. They were measured with other work present. This limited advantage motivates the next comparison.

## What will be measured?

Use every question on the 16 remaining titles, following the original title and passage mapping. Include all 1,547 requests, including ones without usable gold evidence. Run two passes in opposite order on one CPU thread after the long training runs finish. The comparisons are paired within question. Randomize method order separately for each question in the first pass, then reverse that order as well. Use three implementations in each mode, plus a lexical retrieval control.

| Method | Required input | Output |
|---|---|---|
| BM25 | Raw source and question | Eight paragraph addresses and scores |
| Direct, eight terms together | Packed reader, shared table and question | Same finite contract as the pilot |
| Adaptive, mean plus initial eight | Same | Same |
| Adaptive, four revealed types | Same | Same |

For the contextual mode, tokenize each fresh question. Use the same frozen MiniLM. We can omit the last transformer block as the value projection depends only on the previous hidden state. Project and round the results like the earlier experiment. The second mode directly uses the shared table on each question code. It is a different scoring rule. Use the same question strings for all runs. No reuse of an answer, question vector, type response or passage score between requests in this experiment. Keep the initialized model, token vocabulary, source index and shared coefficients resident. Warm each path on a fixed unrelated string before timing.

Record total time from string to ordered addresses, projection including tokenization, type lookup including the correction and selection including finite checks. The lexical control needs no encoder. Include its tokenization and top eight. Record setup of the model, tokenizer, dictionary, compact package and count index and the cost of building BM25 from the same raw source. Use internally verified implementation paths. Account for the deployed numerical arrays separately from persisted bytes. Exclude source display, writing the experiment output, bootstrapping, model fitting, time downloading assets and compilation of the native code. These are warm retrieval times. Report the cost to write the source beside them. Fitting every candidate on two development titles does not have to run for each deployed question.

## What makes the outcome credible?

For each search confirm the selected addresses and the exact binary64 scores against the paired direct implementation and between repeats. Compare with the **original batched** address lists separately. For any discrepancy report how often the top set and order change and recompute actual relevance. Include the lexical control's measured output in that check. No use of labels during timing. Report time of the three variants for each input, stage shares, p50, p95 and fraction of fully scored passages. Compare the two adaptive implementations to the selected direct reader on both selection time and complete request time. For each of these eight ratios use 20,000 paired whole-title bootstrap draws (seed 128704), summing both repeats and the requests of every chosen title. Give two-sided Bonferroni intervals for the eight comparisons. These intervals describe title variation, with limited independent replications of machine state.

The goal remains a twofold speed advantage with intact quality. We will distinguish the certified scan speed from retrieval including query inference. Changing the query representation requires a fresh quality comparison. Compare each input's actual evidence at three and completion at eight to BM25 and the earlier trained retrieval control. A fast function that misses more evidence is not a twofold gain on the same task. Matching a direct implementation on the same input does not establish a state-of-the-art result.

Exercise the instrumentation before the larger test with the first six requests per mode and title on the four familiar books. Include the same one-thread settings on that exercise. Treat them as a software check only.
