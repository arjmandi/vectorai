# How much of the opening bill belongs to the device?

[Writer comparison](../SPARSE-WRITE.md) · [Per-book measurements](../results/sparse_write.csv) · [Earlier timing](DEFER-LIVE.md) · [BGE inputs](../results/guten_bge.csv)

The earlier reader spent **3,720.75 seconds** computing book embeddings before it answered the first question. That cost came from a single CPU thread. Applying the same frozen weights on the GPU with half-precision arithmetic reduced the encoding time to **464.24 seconds** for the same 60 books. With the book layout included on both sides, the measured totals were 3,722.96 and 466.48 seconds. The encoder alone ran 8.01× as fast. This is a hardware and numerical implementation gain available to the competing dense reader.

| Part of the book | Vectors | Input tokens | Model batches | Seconds on GPU including preparation |
|---|---:|---:|---:|---:|
| Original passages | 24,396 | 10,594,517 | 2,800 | 225.97 |
| Local regions | 94,291 | 12,950,357 | 3,439 | 238.27 |
| Total | 118,687 | 23,544,874 | 6,239 | 464.24 |

The same sequences were split at the same lengths, with the same padded and unpadded input counts. Every vector had 384 coordinates. The [writer](../experiments/sparse_write.py) received only the passages. Questions, answer keys and candidate rankings did not enter the calculation. An initial run on the first fitting book warmed the GPU before the 60 evaluation books. File loading, saving, the model's own startup, comparison with the earlier files and checking the output are separate. One run per book on one machine and earlier CPU measurements do not identify a general hardware ratio.

**What changed?** Every stored vector differed in at least one coordinate. The mean cosine distances to the previous vectors were 0.000000644 for full passages and 0.000000793 for local regions. The largest distance was 0.000004336. Tiny errors can reverse close rankings. The earlier CPU-based choices cannot simply be assigned this new cost. The next comparison must rerun retrieval and grade the words returned using these new vectors.

An initial training-book diagnostic exposed a non-serializable count type in the file receipt. We converted both counts to ordinary integers and reran the training pilot before any of the 60 book measurements. A separate pilot of the candidate collector had two fields named `model`. Its weight fingerprint is now called `weights`. No scored request had to be discarded.

[The fresh service comparison](SPARSE-LIVE.md) has now checked the actual words. The two-round policy changed ten display positions, gaining three matches while losing none.
