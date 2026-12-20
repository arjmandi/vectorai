# Does evolving the forecast recover a relationship?

**A better forecast recovered four longer windows. It did not recover an additional binding.** On five development sources in four versions each at 448 bytes, both the field and the best direct method preserved all 40 bindings, 32 exact 48-word windows, 32 at 112 and 24 at 224. The earlier entropy-coded field preserved 20 at 224. The new field still had higher error than one direct update.

[Law and numerical checks](sign-refresh.md) · [Earlier coding experiment](sign-results.md) · [Writer records](refresh-writes.json) · [160 isolated reads](refresh-dev/) · [Totals](refresh-summary.csv) · [Quartets](refresh-sources.csv) · [Uncertainty](refresh-comparisons.csv) · [Cost](refresh-costs.csv) · [Checks](refresh-audit.json)

## Which information made it across?

The new log-prior equation and seven direct programs each forecast all the measured signs with a 256-observation refresh interval. They received the same 512-byte temporary measurement stream, then wrote their own fixed 448-byte records. The field changed the initial queries, state variables, likelihood and timing of feedback compared with the earlier method. The paired comparison with the earlier version measures their combined effect. The matched direct competitors use the same representation and changing observations. A direct selector also minimizes state error across all seven direct fits before any questions are opened.

| Policy | Signs read / 36,240 | Exact states / 20 | Relative error | First choices / 6,400 | Final pieces / 6,400 | Verified binding |
|---|---:|---:|---:|---:|---:|---:|
| Previous field | 34,160 | 12 | 22.668% | 6,176 | 6,148 | 40/40 |
| Updated field | 35,144 | 16 | 18.298% | 6,261 | 6,237 | 40/40 |
| Eight phase steps | 35,152 | 16 | 18.266% | 6,262 | 6,238 | 40/40 |
| One update | 35,160 | 16 | 18.174% | 6,265 | 6,241 | 40/40 |
| Direct selector | 34,760 | 16 | 18.174% | 6,265 | 6,241 | 40/40 |
| Public prior only | 27,984 | 3 | 39.452% | 5,764 | 5,764 | 38/40 |

Relative to the earlier field, eight versions improved in state error and twelve tied. Matching the direct method to the new observations was decisive. The field tied the lowest direct error on 18 versions, lost on two, and strictly won on zero. No new method ever verified a binding missed by every earlier method. The neural reader still verified zero answers on every new method. Even on exact states it chose “video” for “rendition” on the first question.

## Paired limits and resources

Keep all four versions together for each of five seen source groups. Across 10,000 draws with seed 408153 reselect the strongest direct rival for each outcome. The field's signed state advantage was −0.124 points [−0.215, 0], simultaneously [−0.248, 0] across 44 comparisons. Its advantage against the earlier field was 4.370 points [0, 7.243]. Against the single update it had a piece deficit of 0.063 points [0, 0.188]. The paired margin for verified bindings and each literal level was 0 [0, 0]. The increase over the old field at 224 was 10 points [0, 30]. These intervals are descriptive. No positive lower bound survived adjustment.

Twenty records cost 8,960 bytes per policy, with 640 header bytes, 5,070 ordered region bytes and 26,000 bits selecting interval points. No literal prefix and no padding. The target encoder took 1.28 s. The field took 53.91 s for the twenty writes and 66.71 s to read. A single update took 39.05 and 57.76 s. The direct selector took 158.45 and 57.93 s. Writer, reader and grader peaked at 1,221,525,504, 1,312,768,000 and 548,012,032 resident bytes respectively. Same [public assets](scope-registered.md), no additional training. Timings include contention and exclude the failed attempts in other runs.

## Why did one update keep four more pieces?

[Controlled intervention](refresh_cross.py) · [24 combinations](refresh-cross.json) · [Original record](refresh-dev/2-original.json)

Only the third source had residual state error. For each of its four versions, restore the exact paid observations from both records. Run both laws on both sequences, then repeat on the complete untruncated measurements. Reproduce the two deployed results including their final lexical digests before interpreting the other runs. Crossed readings and the full reference need not fit the original record cap. They are diagnostic only.

| Version | Field signs | Direct signs | Final pieces using field signs, field / direct | Final pieces using direct signs, field / direct |
|---|---:|---:|---:|---:|
| Original | 1,320 | 1,320 | 281 / 281 | 281 / 281 |
| Left words exchanged | 1,304 | 1,312 | 277 / 277 | 278 / 278 |
| Adverbs exchanged | 1,320 | 1,320 | 281 / 281 | 281 / 281 |
| Both changes | 1,312 | 1,320 | 278 / 279 | 281 / 281 |

At the original positions [0, 6), “the regime’s genuine” became “the regimeÙs genuine”. A single-piece rendering printed a replacement character for both alternatives. Decoding the surrounding pieces exposes the actual error. At position 10 a full stop became a closing bracket. Each program initially got 287/320 pieces on that original. The shared lexical projection introduced six additional net misses. The proposed correction failed to re-encode to the supplied states, so the prior projection remained in use.

On identical signs the laws differed at exactly one position across ten distinct version and path combinations, including the complete paths. On the field's shorter streams, changing to one direct update recovered one piece. Then switching to the longer direct streams recovered another three. In the other order, length alone recovered all four and the law contributed zero. The decomposition depends on order. All complete paths gave exact states and words with both laws. The [exact per-record price](compact-price.md) tests whether the common format can carry them.
