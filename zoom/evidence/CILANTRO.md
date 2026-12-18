# Only 36 of the 1,800 reference answers occur in the stored books

[Question](../CILANTRO.md) · [Proof](../THEORY.md#958-exact-reachability-of-a-literal-answer) · [Counts](../results/cilantro_summary.csv) · [Book sums](../results/cilantro_books.csv) · [Paired changes](../results/cilantro_paired.csv)

We searched **7,891,523 physical words across 60 complete stored books**, always within the book paired with the question. We used the answer key. With no length limit and even allowing chunk boundaries to disappear, **36 of 1,800** reference answers occur as a contiguous sequence of normalized tokens. The protected 48-word, single-chunk rule permits 33. [The trained reader](MARIGOLD.md) found six. Those are six successes on 1,800 questions and 27 remaining opportunities for literal equality under this rule. This is an exploratory diagnostic of a fixed dataset and answer format. An accurate paraphrase can have different wording.

## Separate what the book contains from what a reader can select

| Necessary or sufficient condition | Questions satisfying it |
|---|---:|
| Every normalized reference word type occurs in the paired book | 684 |
| Enough copies of every type occur | 681 |
| All tokens occur in order, allowing unlimited gaps | 352 |
| All occur consecutively, allowing any chunk boundary and length | 36 |
| A contiguous copy starts and ends at physical word boundaries | 36 |
| A protected, single-chunk copy fits 48 words | 33 |

There are 35,814 normalized reference tokens. Of these, 2,474 have types absent from their respective books. In **1,116 questions** at least one such token is missing. Ten further occurrences lack enough copies. Removing all question terms still leaves 1,949 missing occurrences and enough copies in only 857 questions. These are counts after the project's [fixed normalization](../experiments/common.py), which lowercases and removes ASCII punctuation and English articles. They do not measure whether the stated facts appear under another wording.

## Where the F1 loss occurs

The table gives mean original word F1. All columns use a 48-word maximum for **the answer itself** and retain the cue guard. The first three columns use the corresponding screen allowance. Only the first uses a deployable choice. The three ceilings receive the reference.

| Screen | Chosen highlight | Best on that display | Best in the available displays | Best anywhere in the book |
|---:|---:|---:|---:|---:|
| 48 | 33.29 | 43.25 | 47.52 | 54.61 |
| 112 | 33.70 | 47.44 | 50.43 | 54.61 |
| 224 | 33.69 | 49.68 | 51.25 | 54.61 |

By the widest screen, selection inside a known view accounts for 15.99 points between the first two columns. Choosing another available screen offers 1.57 more. Exhaustive access contributes another 3.36. The latter is a relaxation of the display task. Each cell optimizes independently and the same answers need not attain more than one ceiling. The [earlier selections](../results/marigold_summary.csv) and [available displays](../results/marigold_supply.csv) are unchanged.

Increasing the **highlight** allowance from 48 to 112 or 224 raises the whole-book ceiling to 55.05, a 0.44-point gain [0.30, 0.61] with exactly the same 33 possible exact answers. The 48-word ceiling ignoring question terms is 60.05. Dropping both the chunk and cue constraints raises original F1 at 48 words by 3.72 points [3.25, 4.24] and permits 36 exact answers. We retain the protection. A higher score does not justify removing a negation.

## What if the source pieces need not touch?

This relaxation allows the answer key to splice protected quotations in any order, even reusing a word. We count the fewest extra normalized tokens needed to reproduce the reference in sequence. Extra tokens are free of the 48-word quotation budget. Another column lets those tokens come from the question at zero penalty, even repeatedly.

| Maximum pieces | Exact from source | Extra tokens needed, total | Exact with free question words |
|---:|---:|---:|---:|
| 1 | 33 | 28,312 | 169 |
| 2 | 70 | 23,921 | 295 |
| 4 | 177 | 17,869 | 438 |
| 8 | 365 | 10,800 | 586 |
| Unlimited | 480 | 3,779 | 656 |

With four pieces, exact feasibility rises by 8.00 percentage points [6.05, 10.17] from one. With unlimited pieces, increasing the budget to 224 takes 480 to 482. Even that generous model is unable to reconstruct 1,318 answers by copying alone. A sequence of disconnected words can misrepresent the book. The splicing result never enters the reader's score.

## What changes in the design?

Keep exact evidence and a succinct interpretation as distinct outputs. The citation must remain a literal, verifiable address as the screen expands. A paraphrase needs separate checks for unsupported claims, polarity and whether it answers the question. The [full-page panel](../CARAWAY.md) uses human answer addresses. The [negation panel](BLUEBELL.md) forces some answers to change. Keep the 1,800-book denominator and the six observed successes in all comparisons.

The [native search](../native/cilantro.cpp) and [reference implementation](../src/cilantro.py) recomputed all 60 books. A separate rare-token search verified the unconstrained counts for each question. We tested the ceilings and minimum supply against exhaustive enumeration on 80 randomized and several constructed examples. Intervals use 10,000 paired whole-book draws. They describe variation over books. Counts for these particular books are exact under the stated rules.
