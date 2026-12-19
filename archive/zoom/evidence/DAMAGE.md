# Can we keep a guarantee while improving the answer?

**Yes for an abstention, with a severe limit for a real answer.** On 1,366 new search questions from the [prior experiment](FINISH.md), a guarantee of zero loss under every possible F1 reference increased the average from 29.97 to 30.65. Just retaining the first non-abstention scored the same. Always replacing the answer scored 30.66. It improved 435 answers compared with the first and damaged 402. The guarantee improved only 28 and harmed none.

[Fixed comparison](../DAMAGE.md) · [Proof](../THEORY.md#546-an-exact-limit-on-answer-damage-without-the-reference) · [Tables](../results/damage_summary.csv) · [Uncertainty](../results/damage_effect.csv) · [By book](../results/damage_books.csv) · [All one-step comparisons](../results/damage_edges.csv)

## An example you can check by hand

A short answer says “June Monday.” A replacement says “June Tuesday.” Taking the old answer itself as the reference gives a loss of 50 points. Taking just “Monday” gives a loss of **66.67**. No possible reference can give a larger loss for this pair.

We proved that some worst reference is always a submultiset of the old answer. We can therefore throw away the full vocabulary, lengths greater than the old answer and any unknown details of the source. We compute the best witness at each remaining length by finding the smallest overlap with the proposed answer. For repeated words we need just two comparisons per update in a [small table](../src/damage.py). All decisions compare exact fractions. The [tests](../tests/test_damage.py) independently enumerate references with repeats, extra words and greater lengths.

Across 17,580 possible one-step changes, the answer-to-answer distance underestimated the worst loss 9,619 times. The loss against the actual reference exceeded that simple estimate 60 times. A count-only upper bound was conservative for 692 changes. The sharp bound was never violated. **Word order is invisible to the guarantee.** “Mira lent Jo money” and “Jo lent Mira money” count as identical. A claim about truth or role preservation would require additional evidence.

## What should remain on the screen?

Keep revealing evidence. Replace the displayed answer only if it cannot cost more than the chosen number of points relative to any previously displayed answer. Check every earlier answer because two individually tolerable losses can add up. Comparing only to the last answer at 75 points lost more than 75 relative to an earlier one on an actual search question. The rule using the entire history never exceeded any tested limit.

The following table averages the final F1 over questions. “Any decline” is the share of paths with a decrease somewhere along the way. With supplied sources there were four calls per path, adding one source at a time. We averaged all 24 orders within each of 464 questions. The search experiment used three calls at 256, 512 and 1,536 words per question.

| Which answer to show | Search F1 | Any decline | Supplied sources F1 | Any decline |
|---|---:|---:|---:|---:|
| First | 29.97 | 0% | 13.25 | 0% |
| First non-abstention | 30.65 | 0% | 18.42 | 0% |
| Guarantee zero loss | 30.65 | 0% | 18.42 | 0% |
| Allow 10 points | 30.65 | 0.95% | 18.44 | 0.41% |
| Allow 25 points | 30.55 | 2.86% | 18.45 | 1.75% |
| Allow 50 points | 30.03 | 10.76% | 18.79 | 7.27% |
| Always latest | 30.66 | 47.07% | 30.16 | 54.01% |
| Highest average agreement | **32.30** | 35.14% | 27.46 | 39.52% |
| Best seen using the reference | 39.67 | 0% | 37.18 | 0% |

For the zero-loss rule against the first answer, the increase was **0.68** [0.28, 1.31] points on search and **5.17** [3.74, 6.71] on supplied sources. Against the last answer it changed by −0.01 [−1.84, 1.81] and **−11.74** [−14.39, −9.44], respectively. These 95% limits adjust for four comparisons using 20,000 paired resamples by work. The two sets of questions can overlap.

When the earlier answer had at least one normalized token, an absolute guarantee allowed only changes with the very same bag of tokens. The improvements came from moving beyond responses worth zero, without needing to know which new answer would be right. With all four known passages, that restriction surrendered many real repairs. Starting in book order gave 11.07, then 17.38 with the guarantee and 30.16 when always updating.

## What to do when revisions matter

On search questions, selecting an existing reply by highest mean F1 agreement gained 1.64 points [0.50, 2.71] over always updating. With the marked passages supplied, it lost 2.70 [1.75, 3.71]. These are exploratory per-comparison intervals. Giving the same vote to a very partial answer and a complete one can be expensive. The results motivate distinguishing what can be learned from earlier answers from how much new evidence has appeared.

This experiment replayed 11,522 checked answers. It used the same independently generated subset response each time a reading path visited that subset. The model was never told its earlier answer. The rule of what to show used all the replies in each path, costing an average of 14.48 recorded model seconds per search question and 10.12 with supplied sources. It makes no claim of faster generation. The scores describe this particular reader on already studied books.
