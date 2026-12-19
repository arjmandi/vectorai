# The best answer can already be on the screen

[Study design](../DILL.md) · [Expected overlap](../THEORY.md#955-expected-answer-overlap-inside-a-legal-source-interval) · [All comparisons](../results/dill_paired.csv) · [Ceilings](../results/dill_bounds.csv) · [Positions by method](../results/dill_profiles.csv)

**One pointer into the existing excerpt raised mean answer F1 from 15.09 to 20.35.** The paired difference was +5.26 points [4.52, 6.05]. After removing all words in the question from both answer and reference, the gain was +1.11 [0.38, 1.86]. This controlled comparison used the same earlier MAGNOLIA screens. Stronger simple rules and earlier answer selectors still won. All 1,800 familiar requests in 60 books count. This is exploratory.

## Where the answer can hide

The reader chose a single literal interval of at most 48 whitespace words **inside** one already displayed source piece. A highlighted passage uses no extra words. The screen preserves earlier words as it grows. The highlight may move. At each display we used the earlier reader's responses along every legal path through that display to forecast the value of each possible interval. We chose the interval maximizing predicted F1 after excluding question words. We kept both the original and the question-excluded scores.

| On the original nested displays | 48 words | 112 words | 224 words |
|---|---:|---:|---:|
| Complete target quotations on screen | 696 | 1,047 | 1,234 |
| Complete target quotations inside highlight | 151 | 92 | 72 |
| Exact answers from highlight | 7 | 6 | 6 |
| Generated answer F1 | 15.16 | 15.20 | 14.90 |
| Highlight F1 | 21.12 | 20.14 | 19.79 |
| Best possible highlight F1 **given the answer key** | 42.05 | 46.83 | 49.37 |
| Highlight F1 excluding question words | 21.38 | 21.12 | 21.34 |
| Best possible excluding question words **given the key** | 39.87 | 46.92 | 50.84 |

The available answer improves substantially with display width under a perfect choice. The actual choice does not. Even allowing the oracle to switch to **any** display at each level raises the last row only to 46.85, 51.80 and 53.59. Much of the missing credit can be recovered without changing the later evidence at all, if the reader learns to recognize it. The oracle can choose different intervals for different metrics. It cannot be used to serve a request.

All nonempty first highlights remained visible in both larger views. The identical focus stayed selected on 1,065 of those 1,799 requests at 112 words and on 873 at 224. No new or old focus cut a protected sentence. A sentence may still be misleading out of context. Keeping only whole sentences raised original mean F1 to 24.11 but reduced the question-excluded score to 19.39. Marked quotations and short answers serve different purposes.

## Strong comparisons

| Comparison, best at each width | Mean F1 | Excluding question words |
|---|---:|---:|
| Chosen pointer | 20.35 | 21.28 |
| Evidence-only rules with no new reply | 25.57 | 15.29 |
| All direct highlight controls on nested displays | 25.57 | 22.68 |
| All earlier eligible generated answers, including independent alternatives | 20.72 | 23.92 |
| Both sets of alternatives together | 25.57 | 24.20 |

The original-score gap to the combined controls was −5.22 [−6.49, −4.34]. On words outside the question, the gap was −2.92 [−3.68, −2.37]. On that second measure the three gaps were −1.74 [−2.47, −1.20], −3.93 [−4.92, −3.19] and −3.09 [−4.14, −2.26]. Choosing one policy for all three levels still gave the competitors 25.10 and 23.72 on the respective measures. The two columns permit different leaders. Even the best direct highlights restricted to the same original display and width reached 25.24 and 21.92 on average.

The [full comparison](../results/dill_paired.csv) includes per-level and simultaneous intervals from 10,000 paired whole-book draws, selecting the strongest control again per draw. The [envelope](../results/dill_envelope.csv) and [anonymous numerical archive](../results/dill_books.npz) retain all 226 display names and 72 pointer rules. One of the six earlier named choices coincides with an original display. Repeated alternatives have no effect on a maximum. An additional diagnostic treated the entire visible text as an answer with breaks, even above 48. We excluded it and artificial question-copy probes from the main comparison.

## What this cost

The complete vote used **110,861 distinct generated prompts** across 112,165 display vertices. A single local vote on these original displays would need 5,399 prompts after reuse within each request. The simple position, length and question overlap controls need zero additional answer prompts once their displays exist. A POPPY display still pays for choosing its location. All approaches inherit their source writing, retrieval and display costs. This experiment provides no service speedup.

The [selection record](../results/dill_choices.csv) was recomputed and verified before grading. Every vertex lay on a complete legal path. On three nodes per book, independent path enumeration verified the conditional probabilities and resulting expected scores. Substring enumeration checked the native maximizer on small examples. The first grade attempt stopped when a tuple of policy names was compared to a list. We corrected the container type before grading, with no change to the recorded addresses or evaluation rules.

The next test is [a predicted contribution for each word occurrence](../MARIGOLD.md). It asks whether the reader can learn which words actually belong in the answer, even when the popular generated responses omit them.
