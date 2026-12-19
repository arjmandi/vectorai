# Let the reader finish before deciding what it has seen

**A book reader found the chapter from 35.75% of the description words.** At that cost the best mixture of fixed limits reached 89.21% accuracy. The adaptive reader reached 94.70%, with a paired difference of **+5.48 percentage points [2.51, 10.13]**. It passed the quality and word criteria. It ran 1.69× faster than the same model reading to the end. The time target remains 2×.

[Original reader](GLIMPSE.md) · [Follow-up design](../GLIDE.md) · [Proof and selection algorithm](../THEORY.md#774-seeing-the-end-is-a-distinct-observation) · [Rebuild](../REPRODUCE.md#io-replay-early-decisions)

## A one-line design change

Imagine a reader who has received a description of 53 words. At 48 it wanted more. At the next planned check at 96, the description has ended. The reader used to apply the model trained on the first 96 words. We now tell it to use the model for whole descriptions. Whatever the right answer, this removes every disagreement with full reading on such cases. [The proof](../THEORY.md#774-seeing-the-end-is-a-distinct-observation) also shows why improvements in truth are conditional.

With this change alone, the earlier order reader went from **846 to 859 correct on 949 descriptions**, with exactly the same 127,783 words. Its 559 voluntary stops were unchanged. It still consumed 52.57% of words. We then let the model stop as early as 24 words. It had to be more confident when it had less evidence.

## What we measured

The inputs are the same 15 test books of [the previous study](GLIMPSE.md). The reader is given a book and a human-written summary of one chapter within it. It must identify which chapter the summary describes. All 128-book fits were unchanged. We chose the schedule using 1,312 descriptions from 19 validation books. We knew the earlier test results when we designed the follow-up. Neither these data nor the new rule establish a result for ordinary questions, new text collections or general summarization.

| Order reader | Words used | Book-weighted accuracy | Correct of 949 | Time for 949 |
|---|---:|---:|---:|---:|
| Read all | 100% | 94.18% | 861 | 126.23 ms |
| Fix the final decision | 52.57% | 94.82% | 859 | 90.82 ms |
| One confidence threshold | 38.70% | 93.82% | 850 | 76.12 ms |
| Different thresholds by stage | **35.75%** | **94.70%** | **856** | **74.60 ms** |
| Earlier word index, full | 100% | 92.86% | 833 | 84.54 ms |

The accuracy column averages descriptions per chapter, chapters per book, then books equally. Ties split credit. Single-request answers choose the earliest tied chapter. Full reading won five more requests overall. Against full reading, the new rule gained on three titles, lost on five and tied on seven. The estimated change in equally weighted accuracy was +0.52 points [−0.53, +2.08]. This clears the tolerances of −0.5 points in the estimate and −1 at the lower end. The data support maintaining the original quality under that definition. They do not establish greater accuracy than reading everything.

## How early did it stop?

The reader carries forward the word counts, locations and [order equation](../THEORY.md#770-reading-the-order-of-hints-through-a-differential-equation). It checks the gap between the top two chapter scores. Stop if that gap reaches the threshold at this stage. A completed description always receives the full model. No further words are observed after an early exit.

| Received words | Threshold | Voluntary stops | Correct lost | Correct gained |
|---|---:|---:|---:|---:|
| 24 | 4 | 199 | 2 | 2 |
| 48 | 3 | 216 | 2 | 2 |
| 96 | 2.5 | 190 | 5 | 0 |
| 192 | 1 | 98 | 1 | 1 |
| Total | | **703** | **10** | **5** |

The 246 remaining requests were read to the end. All their answers agreed exactly with full reading. In all we consumed 86,899 of 243,064 words and 3,049,764 of 7,439,793 word-to-chapter matches. The rule tried a decision on 2,253 incomplete descriptions, including repeated checks on the same request. The [validation search](../results/glide_val_menu.csv) evaluated 20,736 settings per reader by adding the contribution of a single prompt to an entire range of possible policies.

## What else could we have bought?

A fixed reader may choose any of eight methods and five length limits. It receives the same terminal correction. The best mixture for this budget, chosen after seeing all test outcomes, uses the 96-word order reader about 98.38% of the time and the 48-word position reader for the remainder. We recomputed that competition at the actual word bill in each of 10,000 paired book resamples. Its observed 89.21% trails by 5.48 points. This is the advantage of choosing *when* to decide at this word cost. It is not a wall-clock comparison.

Against the prior full word index, the new reader gained 1.84 points [0.78, 3.04]. A position-only reader given its own tuned stopping schedule managed 92.29% on just 31.69% of words in 66.49 ms. It missed the full-reader quality limits. Different stopping policies spend different amounts and use different predictors. The [original order comparison](GLIMPSE.md#what-accounts-for-the-difference) remains inconclusive.

[All fixed readers](../results/glide_test_fixed.csv) · [Adaptive summaries](../results/glide_test_summary.csv) · [Paired uncertainty](../results/glide_test_paired.csv) · [Where the changes occurred](../results/glide_test_stages.csv) · [By title](../results/glide_test_books.csv)

## Why words and time disagree

The adaptive reader took 78.60 microseconds per request versus 133.01 for the same full reader. All 32 services reproduced the decisions, exits, confidence-check counts, word and posting charges. Maximum gap error was below $2.49\times10^{-14}$. On one thread on a shared machine, the seven rounds after warmup ranged from 72.68 to 77.20 ms for adaptive and 122.07 to 136.43 ms for full, with methods shuffled per title. These are elapsed times with the title index open and a warm tokenizer. Initializing the order reader separately took 5.79 ms across all titles. [Building and storing the index](GLIMPSE.md#was-the-new-calculation-cheaper) is an earlier, additional cost.

The service has to locate the next word boundary, look up each stem, update the state, normalize features and compare chapters at each check. It scored 2,499 sets of chapters including terminal decisions, versus 949 for full reading. The 64.25% reduction in input translated into a 40.91% reduction in elapsed time. Only a separate timed breakdown can assign the loss to individual operations.

[Run times](../results/glide_live_clock.csv) · [All rounds](../results/glide_live_costs.csv) · [Parity checks](../results/glide_live_answers.csv) · [Serving code](../src/glide_live.py) · [Chosen schedules](../output/glide-choice.json)
