# Exact recovery of two linked passages still misses the answer

**A natural 20-paragraph example, one source only.** At 2,048 bytes the field and all ten direct readers using the same measurements reproduced every contextual state and all 1,454 pieces. The reader answered the original question incorrectly and verified neither of the two intermediate steps. At 1,850 bytes a static stack had lower error than the field. There is no source-level uncertainty estimate from one illustrative item.

[Input and grading](hop-data.md) · [Uncompressed reference](hop-teacher.json) · [2,048 B records](hop-write.json) and [reads](hop-pilot.json) · [1,850 B records](hop-lean-write.json) and [reads](hop-lean.json) · [Diagnostic](hop-lesion.json)

## The relationship

The [MuSiQue-Ans](https://github.com/StonyBrookNLP/musique) item at zero-based index 7 asks for the goal of the group to which European Movement Germany belongs. The intermediate answer is **European Movement International** and the goal is **European integration**. The first support occupies positions [276, 319) and the second [1,287, 1,323). Both are in the document along with 18 distractors. Its 6,223 UTF-8 bytes produce 1,454 × 768 floating-point states in 128-position windows. The field can exchange messages across windows.

The unchanged question elicited *European People's Party*. In the separate structured reading the first prediction was *Union for a Popular Movement*. The second therefore started with the wrong organization. The [full wording reference](hop_teacher.py) makes the same mistakes without any compression.

## What the two records contain

The [writer](hop_packet.py) received only the contextual matrix, public assets and cap. Its initial estimate already re-encoded to the full target, so the [checked inverse](front.md) made no changes. Both records have a 32-byte header, 1,030 bytes of ordered coarse regions and no padding. One holds 7,888 signs, the other 6,304. They cost 32.91% and 29.73% of source text bytes respectively, without counting shared assets. The second rate is the [ten-bit floor](hop_lean.py) of the smallest mixed-rate layout common to all these controls, rounded up to bytes plus the header. Each method pays the full cap.

An [isolated CPU reader](hop_reader.py) got a single verified packet and fresh question text. These are the [same public calibration assets](scope-registered.md) and [path constraint](string.md) with no new training. One method header selects the directed message field, a direct computation or a separately fitted state codec. Each conditional method uses the same fixed angular observations, hard endpoint and UTF-8 path rule. Five state controls fit their own packets. The [grader](hop_pilot.py) verifies the target digest and restores every method independently.

| Bytes | Method | Centered relative state error | Correct pieces | Exact answer neighborhoods | Full support paragraphs both exact | Verified original and steps |
|---:|---|---:|---:|---:|---:|---:|
| 2,048 | Field | 0% | 1,454 | 2/2 | Yes | 0/1 and 0/2 |
| 2,048 | Local prior plus path rule | 0% | 1,454 | 2/2 | Yes | 0/1 and 0/2 |
| 2,048 | Best state-only codec, neural | 83.843% | 532 | 0/2 | No | 0/1 and 0/2 |
| 1,850 | Field | 15.436% | 1,436 | 2/2 | No | 0/1 and 0/2 |
| 1,850 | Four-update direct stack | 14.924% | 1,437 | 2/2 | No | 0/1 and 0/2 |
| 1,850 | Local prior plus path rule | 18.157% | 1,430 | 2/2 | No | 0/1 and 0/2 |
| 1,850 | Best state-only codec, neural | 85.505% | 487 | 0/2 | No | 0/1 and 0/2 |

The high-rate field has no room to improve reconstruction against a zero-error direct competitor. For a fixed deterministic question reader receiving the same reconstructed states and question, the outputs must also be identical. This statement concerns the reader interface. Another question reader could answer differently. At the lower rate all 11 lexical methods still preserve both answer neighborhoods. The full supporting paragraphs are no longer both exact. One direct update also recovered 1,437 pieces with 15.185% centered error. The strongest state-only comparison cannot be used to claim a field advantage since the other direct programs are eligible.

For this run, conditional writes took 3.13 and 2.82 s, excluding the common target encoding. At 2,048 bytes reading took 8.49 s for the field and 6.21 s for the local prior. The lower-rate reads took 8.74 s for the field and 5.92 s for the stack. The field used 32 derivative evaluations. Writer peak RSS reached 1,507,885,056 bytes and reader peak 1,747,828,736 bytes. These are single shared-host measurements. The question model scans all windows. Answers are generated independently from the reconstructed pieces. [Storage interruptions](restart.md) affected other running projects on this machine.

## Can the reader use the evidence if it is identified for it?

The [oracle diagnostic](hop_lesion.py) supplies information unavailable to eligible methods. Restricting the first step to its gold paragraph fixed it. On the second step even the correct bridge and the correct paragraph led to *lobbying association*. On the original question the correct final paragraph gave *promoting European integration*, containing the answer but failing the exact interval test. Keep all these failures. A perfect reconstruction did not entail a correct answer. The next comparison needs both reconstruction and answer scores, plus the full-state reference, without altering the head on reserved documents.

## Does endpoint selection close the lower-rate gap?

**Yes on this one development item.** The [matched writer](hop_choice.py) tries each of four public endpoint rules on the same prefix before committing one packet per method. At [1,850 bytes](hop-dev/0007-floor.json) the field chose the forcing average. Its squared error fell from 5,828.661 to 5,448.279. The four-update direct stack reached the same squared error without changing its endpoint. The 16- and 32-update direct cascades tied as well. Both the selected field and direct stack gave 14.924% centered error, 1,437/1,454 correct pieces, both exact local answer neighborhoods and no verified original or intermediate answers. The first structured answer still named Union for a Popular Movement. These are descriptive [single-source totals](hop-dev-floor-summary.csv).

[Costs](hop-dev-floor-costs.csv) including endpoint choice were 6.36 s writing and 7.92 s reading for the field, 3.93 s and 6.09 s for the stack. Writer and reader peak RSS reached 1,634,844,672 and 1,201,766,400 bytes. Selection uses the error against the full matrix at write time. It cannot use these answer scores.

At [2,048 bytes with the same selection opportunity](hop-dev-fixed-summary.csv), the field and the best direct readers tied at zero state error and all 1,454 pieces. Both kept both complete supports and verified zero original or structured answers. [Times](hop-dev-fixed-costs.csv) were 6.43 s writing and 8.24 s reading for the field, 4.38 and 5.96 s for one update. [All 16 receipts](hop-dev/0007-fixed.json) passed packet and replay checks. This is the same single development source at two budgets.

The [sixth protocol lock](hop-lock.json) was created at 00:55 UTC on 20 December 2026 with SHA-256 `242e127dfa1464e5a6f6311c458ed085c0a8bfb39e541a8401999b22880d80f5`. A [fresh restoration](hop-restored.json) from the existing calibration archives reproduced both development records for all 16 programs. All 32 packet digests, targets, selections, candidate losses, state errors, piece counts and answer traces matched. No reserved score was needed for this check.
