# Can the reader track two independent swaps?

**The literal reader followed both changes. A direct update did too.** On the first [development excerpt](scope-data.md), the negative question asks for the word immediately before “was not”. It needs four different combinations of answer and position. Both methods recovered both four-word fragments across all four independently written versions at 448 bytes each.

[Registered design](scope-registered.md) · [448-byte totals](scope-dev-448-summary.csv) · [Questions and fits](scope-dev/00-448.json) · [Costs](scope-dev-448-costs.csv) · [Checks](scope-dev-448-audit.json)

## The negative question, 448 bytes per version

| Version | Correct word and piece index | Coupled, literal | Best direct by state error, literal | Neural on full states |
|---|---|---|---|---|
| Original | rendition, 65 | rendition, 65 | rendition, 65 | video, 285 |
| Swap left words | song, 65 | song, 65 | song, 65 | video, 285 |
| Swap adverbs | song, 48 | song, 48 | song, 48 | Roy Orbison, 53–55 |
| Swap both | rendition, 48 | rendition, 48 | rendition, 48 | Roy Orbison, 53–55 |

On the positive question the required word is the other member of the pair at the other location. A histogram of the pieces cannot solve either set. The [literal reader](scope_bind.py) receives the question and restored sequence. It identifies the anchor at the position of the unique requested phrase and abstains if ambiguous. This is a narrow adjacency test with an explicit question grammar. It supplies no semantic interpretation of a negation.

The separately tested [neural reader](counter_head.py) failed all eight prompts even with full contextual states and exact recovered pieces. On the original version it answered “video” for the negative prompt and “Roy Orbison” for the other. The field changed the first response to “1992” at 448 bytes. In all four versions both target fragments were present. The failure survives even when reconstruction error is zero. Increasing integration accuracy cannot make this particular fixed readout succeed by restoring those same states more accurately.

## One source, four versions, eight prompts

The [independent fits](scope_fit.py) use the application objective before seeing either prompt. The primary field excludes the immediate return edge in each count message. There are 34 stored methods per version and 32 direct policies including the selector. That selector is chosen without any reference answers. Scores below take the strongest eligible direct method separately by outcome. One selected source cannot supply a population interval.

| Cap | Metric | Coupled | Strongest direct |
|---|---|---:|---:|
| 448 B | Centered state error | 28.328% | 27.090% |
| 448 B | Correct pieces | 1,186/1,280 | 1,199/1,280 |
| 448 B | Verified literal answers | 8/8 | 8/8 |
| 448 B | Verified neural answers | 0/8 | 0/8 |
| 448 B | Nested literal 48, 112 and 224 | 0, 0, 0 | 0, 0, 0 |
| 512 B | Centered state error | 0% | 0% |
| 512 B | Correct pieces | 1,280/1,280 | 1,280/1,280 |
| 512 B | Verified literal answers | 8/8 | 8/8 |
| 512 B | Verified neural answers | 0/8 | 0/8 |
| 512 B | Nested literal 48, 112 and 224 | 8, 8, 8 | 8, 8, 8 |

At 448 bytes the selector chose the direct eight-update phase schedule with return exclusion on all four versions. The field used a weighted lift on all four, the constant 0.35 attention strength once and 0.7 three times. It redirected two signs on two versions. On every version the field changed the first piece from a left square bracket to a left parenthesis. This error is outside both supports. The literal answer and the longer literal views are separate tests. On the full states the literal reader reproduced all eight views at every level.

The 136 packets at this rate passed the byte, search and read checks. One policy paid 1,792 bytes, including 128 header bytes, 1,010 region bytes and 5,232 sign bits. Source size was 5,312 UTF-8 bytes over the four versions. Shared encoding took 0.17 seconds. Field writing took 23.88 seconds and reading 3.44, including 1.11 for state reconstruction with 128 derivative calls. The direct phase map took 14.62 and 3.09 seconds, including 0.70 with 32 updates. The selector cost 142.32 seconds to write with shared setup and 282.60 without reuse. Peak writer and reader RSS reached 2,101,182,464 and 1,380,089,856 bytes separately. MLX peaks were 1,185,740,636 and 1,185,742,860 bytes respectively and can overlap with RSS. Total elapsed time was 292.61 seconds on the shared machine.

## The larger record

[512-byte totals](scope-dev-512-summary.csv) · [Four independent fits](scope-dev/00-512.json) · [Costs](scope-dev-512-costs.csv) · [Checks](scope-dev-512-audit.json)

At 512 bytes, both reconstructed all 1,280 positions with zero squared error. The selector chose one ordinary direct update each time. The field chose a hard lift and no redirected signs every time. The gain in literal spans came from the larger budget. The neural reader still failed all eight prompts.

All 136 packets at the second rate passed. Across the four versions, a policy spent 128 header bytes, 1,010 region bytes and 7,280 sign bits for a total of 2,048 bytes. Shared encoding took 0.19 seconds. The field took 25.45 seconds to write and 3.76 to read, including 1.21 for state reconstruction. The direct update took 9.62 and 3.71 seconds, including 0.71 for reconstruction. The selector spent 125.90 seconds writing with setup shared and 294.00 without reuse. Writer and reader peak RSS reached 1,872,543,744 and 1,846,673,408 bytes. Peak MLX allocations were the same as in the smaller run. The comparison took 280.77 seconds.

The [frozen protocol](scope-lock.json) covers both rates on 20 reserved quartets, with 22 primary contrasts across the two rates. Its SHA-256 is `322486bb6c82ef548cbeca4901c1403ddb1c57ae81cfb424109030e6f608bfb8`. The [region exclusions](cone.md) on other development sources warn against generalizing this one exact recovery.
