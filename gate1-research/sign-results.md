# A smaller sign stream fixed five missed bindings

**All forty bindings survived the 448-byte cap.** A field and several direct readers tied on this outcome. The best direct policy gave lower contextual state error and four additional exact 224-word windows. None of the matched methods recovered an answer with evidence through the generic neural reader. This is exploratory work on the same five development sources.

[Packet and proof](sign-code.md) · [800 writer trials](sign-writes.json) · [160 isolated reads](sign-dev/) · [Totals](sign-summary.csv) · [Source quartets](sign-sources.csv) · [Uncertainty](sign-comparisons.csv) · [Costs](sign-costs.csv) · [Checks](sign-audit.json)

## The changed word and the remaining loss

In the [first original](sign-dev/0-original.json) the [previous read](state-results.md) changed “not” to “never” in “his rendition was not released until 1992”. The new field, a single direct step and a direct eight-step cascade all recovered the exact contextual states. The binding reader located “rendition”. Even now the generic question reader chose “video” at [285, 286) in place of “rendition” at [65, 66). This failure is downstream of representation.

The [next original](sign-dev/1-original.json) still lost “via” at position 296. The field and a single update both chose “that” and recovered 319/320 pieces. Eight direct phase steps recovered all 320. Both bindings survived the error. On the full set, every field recovery was also made by a direct arm. On 12 versions the field tied the best measured direct state error. It strictly won on zero.

## Same bytes and independent fits

Each version had its own [checked writer](front.md), one [packet](sign_packet.py) per policy, a [valid byte path](string.md), and a [forward-checked state projection](state-results.md). Each policy tried five settings using the same continuous measurements. For the fixed cap, try a literal packet or pay for a dyadic interval of 256, 512, 768 or all remaining bits. Minimize contextual squared error on the writer side. The selector additionally minimizes error across the seven direct predictors, including all their trials in its time. No test questions enter selection. Its chosen tag already occupies the header. Each isolated worker receives the single chosen packet and fresh prompts.

| Method | Error | Exact states / 20 | Pieces / 6,400 | Binding / 40 | Exact 48 / 112 / 224 words out of 40 |
|---|---:|---:|---:|---:|---:|
| Literal field, earlier | 41.594% | — | 5,705 | 35 | 0 / 0 / 0 |
| Coded field | 22.668% | 12 | 6,148 | 40 | 32 / 28 / 20 |
| Single direct update | 22.475% | 12 | 6,154 | 40 | 32 / 28 / 20 |
| Direct phase cascade | 22.097% | 16 | 6,157 | 40 | 32 / 32 / 24 |
| Selected direct | 21.818% | 16 | 6,165 | 40 | 32 / 32 / 24 |

Each rate is independent across documents. The number of all-512-byte measurement sets transported at 448 bytes happened to match the exact-state count for the field, single update and phase program. The independent prior carried only two complete sets and recovered four exact states. So a shortened prefix can suffice.

## What earned the gain?

The field improved on its literal counterpart by 18.926 error points [12.191, 36.045] and on the strongest earlier direct coder by 6.207 [2.113, 18.029]. Sharing the new code with direct methods reversed that advantage to −0.850 [−6.329, 0]. The margin on verified bindings was 0 [0, 0], on pieces −0.266 [−0.672, 0] and on 224-word windows −10 [−30, 0]. The generic neural head got zero, while a previous direct method got 1/40. Five quartets were the paired units, seed 915051, 10,000 resamples. Reselect the best measured direct for each outcome and draw. Across 44 comparisons a simultaneous lower limit on the field's error advantage was 0.833 against the old direct set and −7.417 after adding the matched direct set. No test against the matched or complete direct set passed. None of these limits estimates generalization to new sources.

## Budget and time

Twenty records per policy cost 8,960 B. The common 640 header bytes and 5,070 region bytes left 26,000 bits and no padding. The field used 13,368 literal bits and 12,632 interval bits for 34,160 measured signs. The direct selector used 13,056 and 12,944 for 34,760 signs. No new weights were fitted. Shared assets are the [scope assets](scope-registered.md) and public byte transitions.

The common target encoder took 1.28 s. Field write and read took 111.83 and 55.56 s, one direct update 67.85 and 48.52 s, eight phase steps 77.64 and 48.20 s. The direct selector spent 386.57 s writing and 52.02 s reading. Its separate fit cost would be 546.45 s if recomputing the shared initial measurements per rival. Peak resident sizes were 1,023,082,496 B for writing, 1,353,367,552 B for reading and 543,473,664 B for grading. Timings include contention. These are development totals, with one warm reconstruction per packet and two prompts.

[Next experiment](sign-refresh.md) updates the contextual probabilities as charged observations arrive. This tests whether information already recovered can reduce the price of later observations enough to overcome the limit on the hardest source.
