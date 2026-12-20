# Spending more bits per disputed position

**At 448 bytes, the coupled field recovered more words but lost a denial.** With 64 adaptive comparisons the field answered 38/40 binding questions, versus 40/40 for one direct update. The field changed “not” to “easy” at position 97 in the second original excerpt. The binding reader could no longer locate “airports” as the subject of that denial. At the higher allocation of 128 comparisons it retrieved only 34 of 40 supports, despite reducing its embedding error.

[Mechanism](contrast-pilot.md) · [Ceiling](contrast-plan.md) · [All writes](contrast-writes.json) · [Raw receipts](contrast-dev/) · [Totals](contrast-summary.csv) · [Paired limits](contrast-comparisons.csv) · [Source totals](contrast-sources.csv) · [Audit](contrast-audit.json)

## Scope and comparison

These are the same five previously inspected TriviaQA Web sources in four versions each. Independently fit and serialize the 20 versions, 320 positions apiece. At each of two allocations of the final 448 B record, one evolving [cavity field](cavity.md) and seven direct alternatives determine the common type of public shortlist and how to distribute up to two contextual signs per position. Different programs may choose different positions, directions and signs. Write all 320 packets before querying. Restore in the [isolated reader](contrast_reader.py), measure the full contextual states and then grade the reprojected words and the two prompt heads. This is exploratory. The 40 questions provide only five independent resampling units.

| Allocation | Field error | Strongest direct error | Gain, paired 95% | Field verified | Best direct verified | Gain, paired 95% |
|---|---:|---:|---:|---:|---:|---:|
| 64 bits, same allocation | 32.913% | 31.389% single | −1.524 [−4.591, −0.066] | 38 | 40 | −5 [−15, 0] |
| 128 bits, same allocation | 30.439% | 29.521% frozen | −0.918 [−2.116, −0.312] | 34 | 35 | −2.5 [−7.5, 0] |
| Select by state error, all rivals | 30.246% | 28.875% selector | −1.371 [−3.442, −0.617] | 38 | 40 | −5 [−15, 0] |

In the last row select the field width separately on each version by reconstruction loss. The direct competitors include all 14 new fixed programs, their selector, the 18 [earlier](sketch-results.md) fixed direct programs and their selector. No selection uses an answer. The new direct selector itself verified only 37/40. A fixed direct method reached 40. Recompute the best rival in every one of 10,000 paired source draws, seed 423012. No simultaneous field win in 55 comparisons. The simultaneous limits for the selected field are [−5.494, −0.391] points on error and [−20, 0] on verification. No version had a field state error as low as the best direct method for that individual version. That last count is descriptive and uses a different rival on each version.

The selected field recovered six, zero and zero nested spans at 48, 112 and 224 words. The new direct selector got 12, eight and zero. The open neural readout verified zero of 40, even on [the full wording](contrast-teacher.json). Only the syntax-specific reader succeeded. In the 128-bit field, “rendition” became “climax” at the correct location in source zero with anchors swapped. An exact answer can also lack evidence. In source two the selected field retrieved “spending” at the right position, but changed “targeted” to “motivated” in its support.

## Which errors can a better plane fix?

| Policy | True candidate absent | In set, wrong side | Correct first choice | Correct after projection |
|---|---:|---:|---:|---:|
| Field, 64 | 455 | 0 | 5,945 | 5,937 |
| Single, 64 | 420 | 0 | 5,980 | 5,972 |
| Field, 128 | 402 | 4 | 5,994 | 5,982 |
| Frozen, 128 | 380 | 0 | 6,020 | 6,008 |
| Selected field | 405 | 2 | 5,993 | 5,983 |
| Selected direct | 358 | 2 | 6,040 | 6,030 |

All counts use 6,400 positions. If an algorithm keeps the same public shortlists and always chooses a member at each site, a new plane can recover at most the middle column of mistakes. For the selected field that is two, leaving a gap of at least 45 first choices to the observed direct selector. This is a finite-sample restriction on the first choice, before contextual lifting and re-projection. It gives no general lower bound on semantic error.

[Reversal audit](contrast-crossing.json) · [Recomputation](contrast_crossing.py) · [Tests](test_contrast_crossing.py)

Across the 16 physical programs, 22 reversals occurred at six distinct version-position combinations. All were at the first split among four candidates. For the correct trial at position $i$, orient the failed plane toward that trial. Call its predicted response $c$, the exact forward response after inserting only its own correct candidate into the provisional sequence $f$, and the true state $H$. Write the signed distance as

$$
u^\top H-d=(u^\top c-d)+u^\top(f-c)+u^\top(H-f).
$$

The first term is at least the nominal half gap. The next measures the effect of letting this position change its neighbors and receive their response in later attention layers. The last measures the remaining change when all surrounding positions become correct. The intermediate sequence is a diagnostic after grading. The contributions depend on this order of substitution.

For example, the 128-bit field in the original third source substituted “G” for “B” at position 177. The signed distance was $0.14286-0.18077-0.03559=-0.07349$. Allowing the candidate to affect its own context was sufficient to explain 20 of the 22 reversals. In one other case the final term was sufficient on its own. One required their combination. Test a wider balanced separation, then change which candidates get measurements. Improving the separation alone cannot fix the denial lost by the 64-bit field.

## Cost

[Full cost table](contrast-costs.csv) · [Calibration](relation-law.md) · [Restart record](restart.md)

Both fixed allocations cost 8,960 B over the 20 records, including 640 header bytes and 5,070 region bytes. The two tails use 24,720 angular plus 1,280 contextual bits or 23,440 angular plus 2,560 contextual bits. There is no padding. The method and allocation identifiers are inside the header. Each comparison sign measures a continuous state, but together they can identify a lexical alternative on a finite shortlist. Treat this as a strong quantizer.

| Method | Serial write estimate s | Read s | State s |
|---|---:|---:|---:|
| 64 field | 40.44 | 34.80 | 13.84 |
| 64 single | 33.20 | 29.17 | 7.70 |
| 128 field | 40.44 | 34.00 | 13.23 |
| 128 frozen | 33.40 | 28.69 | 7.64 |
| Selected field | 107.94 | 33.92 | 13.28 |
| Selected direct | 616.10 | 29.30 | 8.27 |

Selection is reconstructed after the reads from state errors. The estimate charges separate writes and state evaluations of every attempted candidate. Shared encoder time was 1.28 s. Peak RSS was 957,562,880 B for writing, 1,652,228,096 B for isolated reading and 591,790,080 B for the grader. No new training. The timings include concurrent work.
