# Repeating a question can score higher than answering it

[Exploratory plan](../SALVIA.md) · [Proof and counterexample](../THEORY.md#954-separating-overlap-with-a-question-from-words-contributed-by-its-reply) · [Source check](../results/salvia_copy.csv) · [Full accounting](../results/salvia_summary.csv) · [Paired uncertainty](../results/salvia_paired.csv)

**Simply returning each input question earned 37.87 F1 and zero exact answers.** The text came entirely from the request. There was no read of a book. Putting the question in front of our adaptive reply raised its F1 from 16.00 to 42.09, a change of +26.09 points [24.86, 27.30] with no added answer content. Neither string is a valid candidate for the service.

## Why this matters

The [GutenQA generation prompt in Appendix D](https://aclanthology.org/2024.findings-emnlp.377.pdf#page=11) asks for a self-contained answer to a specific question. The reference can therefore share many words with the input. The [independent check](../experiments/salvia_copy.py) opened the original 1,800 paired question and answer records directly and removed one matching word at a time. It reproduced every book total. Just 21 questions shared no normalized words with their references. One shared the entire bag of words despite a different sequence. None was an exact answer.

As a small example, suppose the question is “Which port did Mara reach?” and the reference is “Mara reached the port of Riva.” A response giving just “Riva” has the correct new fact. An answer copying “port” and “Mara” can collect lexical credit while failing to supply the destination. Word overlap gives credit for context, which may be useful to a reader. Our evaluation also needs to ask what the reader learned.

## Hold the original measure fixed and inspect its components

For each word shared by reply and reference, allocate as many occurrences as possible to the question, then as many of the remaining occurrences as possible to the displayed evidence. Anything left goes in the last category. All three terms use the original denominator and sum to the original F1 up to rounding. These are counts of matching words. Finding a word in a quotation cannot establish why the model emitted it.

| Method | Original F1 | Already in question | Also found in evidence after removing question counts | Other | F1 excluding all question words |
|---|---:|---:|---:|---:|---:|
| Copy the question | 37.87 | 37.87 | 0 | 0 | 0 |
| Reader without evidence | 9.48 | 6.54 | 0 | 2.93 | 4.23 |
| Earlier MAGNOLIA choice | 15.09 | 2.90 | 11.35 | 0.83 | 20.17 |
| POPPY joint | 18.82 | 4.53 | 13.44 | 0.85 | 22.89 |
| POPPY answer specialist | 19.94 | 5.11 | 13.93 | 0.90 | 23.54 |
| Length only, capped at 24 | 19.79 | 4.80 | 14.16 | 0.84 | 23.34 |
| CRESS joint | 16.00 | 3.21 | 12.01 | 0.77 | 20.93 |
| Question plus CRESS reply | 42.09 | 33.74 | 7.85 | 0.50 | 20.93 |

The last column is a separate calculation that deletes **all occurrences** of each word in the question from both the answer and the reference, then recomputes F1 on the remaining words. It cannot change when words from the question are prefixed to the reply. A less stringent check subtracts the number of occurrences in the question. That score can be inflated by another repetition. Four reference answers contain no remaining words by either rule and still count, with score zero. The actual generated answers, citations, displayed words and charges are unchanged. The last column also excludes some genuine names, numbers and negation markers. It cannot replace the original measure or human checks.

## Which results survived?

All 913 entries were evaluated at every width, including 772 previous choices, 128 length and repetition controls, seven selected acquisition policies and six diagnostic controls. We reproduced the original answer F1, lengths and exact counts before calculating the new outcomes. We retained each book's 30 questions and their three views in every one of 10,000 paired draws. For a mean comparison the strongest single competing policy by mean is reselected inside every draw. This differs from combining three different winners across widths.

* The [joint selector](POPPY.md) gained **2.72** points [2.23, 3.23] over the earlier choice after removing the question words. Its 22.89 still trailed the best of 472 equally informed direct alternatives at 23.58, a difference of −0.69 [−1.05, −0.47]. The answer specialist's 23.54 was indistinguishable from that direct result [−0.37, +0.11] for the difference.
* The [adaptive rule](CRESS.md) gained 0.76 points [0.39, 1.11] over the earlier choice on the new measure. It still trailed even simple decisions on **all** the generated alternatives. Their larger input bill rules out treating that comparison as a cost test.
* The joint POPPY method contained at least one correct word absent from the question on 61.72% of displays. A correct additional word also appeared in the corresponding evidence on 58.44%. On 74 questions a single expansion **raised** ordinary answer F1 while **lowering** F1 on the additional words. This also occurred on 44 for the adaptive rule.

The earlier overlap gain has a genuine component beyond the question. We still need to learn whether the right new details are present, connected correctly and retained during expansion. The [human-edited negation benchmark](BLUEBELL.md) is a separate guard against a reply with the expected words but the wrong meaning.
