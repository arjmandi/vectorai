# Which word did the denial modify?

**The writer removed every marker insertion and deletion in the development sample. The field still changed “not” to “never”.** On the first [web excerpt](scope-data.md), the source said “rendition was not released”. The field read “rendition was never released”. The simpler recurrence reader kept the original. A test of binary polarity alone misses this change in meaning.

[Paid fits](scope-dev-writes.json) · [Per-record observations](scope-dev-stage.csv) · [Counts](scope-dev-summary.csv) · [Paired uncertainty](scope-dev-checks.csv) · [Examples](scope-dev-examples.json) · [Measured score components](scope-signal.json)

## The 448-byte comparison

Each of five excerpts was encoded four times with the left words and adverbs independently exchanged. The 20 versions each contain 320 pieces. Both allocations use the same angular probes and the same hard choices before a final contextual lift. The second allocation uses the [paid repair](polarity.md), replacing up to four signs inside the cap. A fragment success requires all pieces from the left word through the word immediately after the adverb, at both positions, including the two auxiliary verbs. All four must succeed for a source to pass. The grader sees the locations after reading. These results concern first choices only. No individual prompt or question score enters the fit or this evaluation.

| Outcome | Field | Strongest direct | Paired gain in points | Simultaneous 95% |
|---|---:|---:|---:|---:|
| Original allocation, both fragments | 14/20 | 20/20 recurrence | −30 [−70, 0] | [−90, 0] |
| Polarity allocation, both fragments | 16/20 | 20/20 recurrence | −20 [−40, 0] | [−50, 0] |
| All four versions, either allocation | 3/5 | 5/5 recurrence | −40 [−80, 0] | [−100, 0] |
| Original allocation, all pieces | 5,656/6,400 | 5,740/6,400 single | −1.313 [−2.438, −0.375] | [−2.953, −0.281] |
| Polarity allocation, all pieces | 5,663/6,400 | 5,736/6,400 single | −1.141 [−2.313, −0.375] | [−2.891, −0.125] |

At **512 bytes**, both allocations yielded 20/20 fragments, 5/5 complete sets of four and 6,340/6,400 pieces for both the field and the best direct method. All intervals were [0, 0]. The view of an entire document still contains errors. The intervals use 10,000 paired resamples of the five sources with direct reselection for every outcome. The 16 checks include both caps, both allocations, all-piece accuracy, binding through the adverb, both complete fragments and complete sets of four. This is a small, exploratory sample.

## Why the first repair stopped working

All 20 versions together contained 36 pieces on the marker list. At 448 bytes the unmodified field dropped four with no new insertions. Six recurrence exchanges also dropped four, outside the two scored fragments. On the new allocation all six methods had zero insertions or deletions of a marker. Two failure mechanisms remain.

1. In excerpt 0, position 67, both *not* and *never* fit the two signs. The local log odds are +1.524 for *not* versus *never*. The first attention contribution is −1.925 and the initial joint target gives −0.401. The single update already moves to the incorrect word. The binary repair treats both as markers and leaves this distinction unresolved.
2. In excerpt 1 at position 97, the original field changed *not* to *usual*. The polarity allocation restored *not*. After exchanging the adverbs, the required word became *also*. The field read *plenty* under both allocations. Both choices fit the three signs and both are outside the marker list. The local log odds of *also* over *plenty* were +2.761. The first joint target still gave +0.237. A single update chose the right word, while repeated updates and evolution lost it.

The [term audit](scope_signal.py) evaluates each comparison at the same initial state. The [examples](scope-dev-examples.json) include every failed fragment from every method. A new measurement should distinguish individual operators and test the cost paid in other words. A time-dependent attenuation of the content term might protect *also*. The *not* versus *never* error occurs at the first update, making it a test of whether any such correction is sufficient.

## Accounting and limits

The [writer](scope_pilot.py) independently generated 480 packets. The [isolated reader and grader](scope_stage.py) replayed them after integrity and length checks. Each method at 448 bytes spent 640 bytes on headers, 5,078 on regions and 25,936 sign bits across 20 records. The repair reassigned 58 bits. Opposite-class candidate pairs fell from 798 to 48. At 512 bytes the headers and regions were unchanged, with 36,176 signs, four reassigned, and eight candidate conflicts fell to zero. At both rates 56 inverse choices already differed from the true input among 6,400 positions.

Encoding took 1.37 seconds and the common inverse 10.64. Writing observations took 2.20 and 3.16 seconds for the two rates. The polarity pass added 5.62 and 2.46 seconds. At 448 bytes the repaired reads took 2.86 seconds for the field, 2.00 for recurrence and 1.91 for one attention update. At 512 the corresponding times were 3.29, 2.44 and 2.35. Writer and reader peak RSS reached 1,070,432,256 and 766,918,656 bytes separately. These times stop before downstream QA. The 20 reserved sources remain separate.
