# Can the same question get a worse answer from better evidence?

[Task](../FREESIA.md) · [Reader](../FREESIA-RECORD.md) · [Grading plan](../FREESIA-GRADE.md) · [Generated answers by method](../results/freesia_summary.csv) · [Diagnostic ceilings](PEONY.md)

**Yes.** Expanding the current reader's evidence from 48 to 224 words added 538 complete target phrases and removed no earlier words. Answer F1 went from 15.16 to 14.90. This small average change hides 625 questions where F1 fell on at least one expansion. There were 102 where the answer worsened at exactly the step where the required source phrase first became complete.

## What we measured

The same 1,800 questions on 60 familiar GutenQA books appear at every level. The existing MAGNOLIA integrated and coupled method was selected earlier for its **source phrases**. We kept that decision fixed. A frozen small FLAN-T5 model answered from each physical display in source order using a fixed instruction, the question and at most 48 new model tokens. Separate pieces were marked. No reference, future text or earlier reply entered the prompt. We graded the generated reply separately against the released answer. These are additional paid reads. The generated words are outside the evidence allowance, so this is not yet a joint answer-and-evidence screen.

| Evidence limit | Complete phrases | Answer F1 | Exact answers | No passage F1 | Other question's passage F1 |
|---|---:|---:|---:|---:|---:|
| 48 words | 696 | 15.16 | 3 | 9.48 | 6.14 |
| 112 words | 1,047 | 15.20 | 5 | 9.48 | 5.92 |
| 224 words | 1,234 | 14.90 | 3 | 9.48 | 5.74 |

F1 measures normalized token overlap, including repeated words. Empty normalized answers score zero. Both F1 and exact match can penalize a correct paraphrase and reward shared words in an incorrect answer. The displaced control cycles questions within each book and keeps the original question for grading. It had 0, 1 and 1 accidental source hits. The mean advantage of the selected reader was +5.61 F1 points (95% interval +4.19 to +7.04) over no passage and +9.15 (+8.00 to +10.34) over displacement. Correctly directed context is useful. Increasing its length alone is unreliable.

## Comparisons using the same evidence budgets

| Reference | 48 | 112 | 224 | Mean | Chosen minus reference, 95% limits |
|---|---:|---:|---:|---:|---:|
| Chosen integrated reader | 15.165 | 15.196 | 14.897 | 15.086 | — |
| Matched ordinary attention | 15.137 | 15.428 | 14.970 | 15.179 | −0.093 (−0.324, +0.130) |
| Best per width among 181 comparisons | 15.313 | 15.702 | 15.273 | 15.429 | −0.343 (−0.701, −0.243) |
| Best per width among every other option | 15.644 | 15.702 | 15.273 | 15.540 | −0.454 (−0.796, −0.346) |

The 181 include the earlier protected choices, ordinary and raw readers, and endpoint derivatives. The 145 nested decisions within that pool attain the same three best scores. The gaps to the larger 181-method pool are −0.148 (−0.662, +0.055), −0.506 (−0.995, −0.324) and −0.376 (−0.865, −0.073). The single strongest mean policy scores 15.276. Replacing integration by the endpoint derivative at identical settings changes the chosen advantage to +0.012 (−0.272, +0.301). We resampled entire books together 10,000 times and reselected the best competitor each time. The simultaneous limits for the average against the 181 are −0.777 to −0.180. These comparisons concern the fixed short-answer model. [Paired results by width, metric and comparison](../results/freesia_paired.csv)

## Where the answer moves

| Expansion | First complete support | Better answer | Same F1 | Worse answer | Worse with support complete both times |
|---|---:|---:|---:|---:|---:|
| 48 to 112 | 351 | 99 | 177 | 75 | 122 of 696 |
| 112 to 224 | 187 | 53 | 107 | 27 | 179 of 1,047 |

The three central outcome columns concern **newly complete** examples. In all, 152 of 538 improved, 284 tied and 102 worsened. Of all 1,800 requests, 58 worsened twice and 599 improved at least once. Improvement and deterioration are not mutually exclusive. Exactly 582 had identical normalized answers at all widths. A polarity cue appeared or disappeared somewhere in 147. At 48, 112 and 224 words respectively, 646, 567 and 495 generated replies included a normalized token absent from both question and visible source. This includes paraphrases. It cannot be used as a hallucination count. [Transitions](../results/freesia_changes.csv) · [Complete paths](../results/freesia_paths.csv)

## What it cost to find out

The [earlier run](../results/freesia_legacy_reads.csv) generated 67,803 distinct replies for 480,600 logical invocations. The [combined run](../results/freesia_combined_reads.csv) covers 226 alternatives and 1,220,400 logical invocations. Matching identical prompts for the very same question yielded 125,998 distinct inputs. Of these 63,524 matched the earlier run exactly, leaving 62,474 to generate. The 4,279 earlier inputs absent from the combined run remain charged. We verified all prompt hashes, answers, source coordinates, book order and digests before comparison.

Both rounds together generated 130,277 replies over 33,267,693 unpadded input tokens and 1,166,625 output tokens. Generation took 5,311.47 and 4,119.07 seconds of overlapping offline work. Two new inputs exceeded 512 subwords and were kept intact. Of the distinct generations, 1,992 reached the output cap. The smallest measured winning margin was about $3.2\cdot10^{-6}$. The [pilot](../results/freesia_schedule.csv) cannot rule out small hardware-dependent changes. No savings from repeated questions in this offline study qualify as a 10,000-request service advantage.

## Consequence

The reference phrases and the actual answers are distinct targets. Only 14 complete reference answers occur literally in the supplied books under the [earlier rule](CAMELLIA.md). Related experiments also use different budgets and readers. [ChronoRAG, Tables 1 and 2](https://www.sciencedirect.com/org/science/article/pii/S1546221826006764) reports a stronger direct chunk baseline than its relational method on full GutenQA, 0.166 versus 0.159 ROUGE-L with 1,500 context tokens and UnifiedQA. Those raw numbers cannot be compared to 48–224 source words and answer F1. The [current test](../GOALS-UPDATE.md) remains open.
