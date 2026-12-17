# Why do complete quotations still go missing?

**Most affordable misses were about the wrong location.** At 48 words the reader could afford a complete protected phrase on 1,185 of 1,800 requests. It recovered 700. Of the 485 remaining, it showed **none of the words at any affordable target location** on 376 requests. It was within five words on only 22. Sweeping the edges of an existing quote cannot solve the larger problem.

[Post hoc diagnostic](../CAMELLIA.md) · [Frozen choices](AZALEA.md) · [Counts per book](../results/camellia_misses.csv) · [Repair argument](../THEORY.md#921-when-can-a-fixed-quotation-be-repaired)

## A complete accounting of the same 1,800 questions

| First applicable outcome | 48 | 112 | 224 |
|---|---:|---:|---:|
| Complete literal support in one piece | 700 | 1,024 | 1,211 |
| No extractable reference in the supplied text | 299 | 299 | 299 |
| Every occurrence exceeds this width | 230 | 7 | 0 |
| Every otherwise eligible occurrence breaks the protection budget | 86 | 15 | 3 |
| **A protected occurrence fits but was missed** | **485** | **455** | **287** |

| Inside affordable misses only | 48 | 112 | 224 |
|---|---:|---:|---:|
| No word at any eligible location shown | 376 | 336 | 212 |
| Partial intersection | 109 | 119 | 75 |
| Missing at most five required words, including short phrases | 22 | 13 | 9 |
| Missing precisely one | 1 | 0 | 0 |
| No eligible midpoint in the 32 nominated cores | 67 | 83 | 82 |
| Eligible midpoint in a core used by either component of the fitted mixture | 400 | 339 | 171 |
| Could be shown while keeping the previous, shorter view | 485 | 398 | 282 |
| Could be added to this view without erasing any displayed words | 1 | 0 | 0 |

The second table describes overlapping properties. A midpoint can be in a proposed region even if the precise span was never offered. The reader can also choose words outside a core. These are diagnostics of the candidate locations. No question has been removed from the first table.

At 112 words, 57 of the 455 affordable misses could no longer be fixed after the short choice was committed. At 224 words only five of 287 were blocked by the earlier choice. Every affordable miss at the first two widths could have been repaired at the next width while retaining the current display. This last result follows even from the lengths alone, since each limit at least doubles. Only 178 of the 485 and 177 of the 455 were actually repaired at those next steps. Of the original 485, 300 were repaired by 224 words.

## Is an extract a good measure of an answer?

Only **14** released answers appear verbatim, ignoring case, in even one of their book's complete supplied passages. A case-insensitive search of the selected excerpts finds 13, 13 and 14 complete answers. This metric cannot test the ability to paraphrase. The supporting-phrase requirement is useful for grounding, but it does not measure whether the system can formulate the answer.

Matching lowercased lexical tokens with repetitions gives average reference token recall of 51.62%, 67.94% and 75.84%. Whole-book token recall is 94.41%. The selected screens contain every answer token in only 94, 148 and 188 cases. Word order and relations do not enter this metric. Against the ordinary fit the recall differences were +0.03 [−0.30, 0.38], −0.11 [−0.33, 0.12] and −0.02 [−0.18, 0.13] points. These intervals use 10,000 paired whole-book draws, as do the [other fixed comparisons](../results/camellia_contrasts.csv). A new system needs a separate answer generator and a test of claims against the actual quotations.

## Which negation guarantee survived?

Removing protection from the same forecast gave 730, 1,024 and 1,205 complete phrases. In return, 528, 666 and 713 respective screens showed part of a marked sentence while omitting at least one of its cues. The protected reader did this **zero** times. It retained every previously shown position. The detector is deliberately broad. Dropping a weak limiter and reversing an assertion have different consequences. The counts measure exposure to possible mistakes.

The protected reader still cut through 258, 334 and 377 sentences containing a contrast marker such as “but” or “however”. Insisting on entire sentences removed all such cuts and gave 669, 1,012 and 1,212 complete phrases. Counts include the same sentence at different widths or across requests. [Book-level checks](../results/camellia_books.csv)

Seven [controlled cases](../results/camellia_examples.csv) test the scope rule on a stipulated phrase. An explicit negation, a contraction, a passage break and a marked contrast were closed correctly. A marked sentence too long for the view was withheld. The same guard can omit a later contradiction or an implicit denial. These are counterexamples to a universal meaning guarantee. The test addresses the display rule alone. It does not show that a model understands the contradiction.

**Priority for a new experiment.** Model the likelihood of each word of the question given a passage. Test whether changes in that likelihood locate a useful source better than the existing relevance score, direct cross-attention and the best ordinary fit. [New experiment](../MAGNOLIA.md)
