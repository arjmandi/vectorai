# At 448 bytes, twenty header bytes determined four complete reconstructions

**All twenty versions now reconstruct exactly with either the field or a single direct update.** Both recovered 6,400/6,400 pieces, 40/40 verified bindings and 32/40 literal windows at 224 words. This tests five development quartets that have already guided design. The header change eliminates the preceding loss on these data and leaves no advantage to attribute to evolution.

[Format](compact.md) · [Required length](compact-price.md) · [Writer](compact-writes.json) · [Isolated reads](compact-dev/) · [Totals](compact-summary.csv) · [By source](compact-sources.csv) · [Paired limits](compact-comparisons.csv) · [Resources](compact-costs.csv) · [Audit](compact-audit.json)

## The prediction and the check

The [earlier replay](refresh-results.md) localized the remaining failure to the third source. Both readers reconstructed this source when given the complete observations. At 448 bytes with a 32-byte header both ran out of payload. A 12-byte header frees 160 bits per record, enough for every required observation by the [independent price calculation](compact-price.md). A shorter header cannot restore a distinction that was never measured.

For each of 20 versions, each policy pays exactly 448 bytes, totaling 8,960. There are 240 header bytes, 5,070 region bytes, and 29,200 bits to choose interval points over conditional sign sequences. There is no separate prefix or padding. The field and a single update both transported all 36,240 expanded signs. All 160 independently serialized packets passed checks in the isolated worker.

| Reader and header | Complete sign paths / 20 | Exact states / 20 | Relative error | Correct pieces / 6,400 | Verified / 40 | Exact 48 · 112 · 224 |
|---|---:|---:|---:|---:|---:|---:|
| Field, 32 B | 16 | 16 | 18.298% | 6,237 | 40 | 32 · 32 · 24 |
| Field, 12 B | 20 | 20 | 0% | 6,400 | 40 | 40 · 40 · 32 |
| Single update, 12 B | 20 | 20 | 0% | 6,400 | 40 | 40 · 40 · 32 |
| Direct selector, 12 B | 20 | 20 | 0% | 6,400 | 40 | 40 · 40 · 32 |
| Four updates, 12 B | 18 | 20 | 0% | 6,400 | 40 | 40 · 40 · 32 |
| Local prior, 12 B | 13 | 13 | 22.475% | 6,195 | 40 | 32 · 32 · 18 |

Four updates reconstructed the original states even with two incomplete streams, a reminder that matching every sign is sufficient here and can be unnecessary. Six direct programs and the field achieved zero state error. The selector chose the prior 13 times and a single update seven times. No binding was exclusive to the field. The binding reader has a known four-word grammar. On the first question the separate neural reader answered “video” for “rendition” even when every state was exact. It verified 0/40 for the field, 0 for the single update and 1 for the prior. One source was shorter than 224 words, so exact states still leave eight literal failures.

## Uncertainty and resources

Resample five complete quartets 10,000 times, seed 966024, reselecting the best direct method for each measure in each draw. Paired and simultaneous limits across 44 contrasts for state, pieces, bindings and literal levels are all 0 [0, 0] against the strongest direct rival. Comparing the new field to the previous field, the state improvement was 18.298 points [0, 31.782], simultaneously [0, 36.744]. All of the state gain comes from one source. No comparison passes a strict positive simultaneous lower bound.

The common encoder took 1.28 s. The field took 53.96 s to write and 49.61 s to read. A single update took 39.59 and 40.33 s. Direct selection took 162.65 and 40.11 s. Peak RSS was 1,112,342,528 B for writing, 1,604,534,272 for the reader and 559,939,584 for the grader. Same [shared assets](scope-registered.md), no additional training. Timings are accumulated during concurrent jobs, with the [interrupted reads](restart.md) rechecked on restart.

**Decision.** The 448-byte comparison saturates. [Compare stronger direct forecasts](feed.md) at the actual minimum packet lengths and at 416 bytes. Keep the 448-byte result and the independent registered test unchanged.
