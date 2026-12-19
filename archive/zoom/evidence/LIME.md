# Can we tell when the two words together are best?

[Design](../LIME.md) · [Proof](../THEORY.md#895-how-much-evidence-is-enough-to-prove-the-best-phrase) · [Calculation](../src/lime.py) · [Complete counts](../results/lime_counts.csv) · [Larger laws](../results/lime_laws.csv)

**Sometimes the unique best answer has probability zero.** Suppose a reader gives “red” and “apple” equal chances. The allowed answer “red apple” scores 2/3 in expected word F1 while either singleton scores 1/2. If we know only that each reference contains one of the proposed words, the law might instead always return “red”. The proposed phrase would still score 2/3 but “red” would score one. Keeping the separate probabilities of the proposed words settles this example. In the first law the phrase is the unique winning bag.

## A sharper question

Given compressed information about possible answers, how high **could** a different word bag score? A bound suffices to stop if the proposed phrase scores more. We found the exact worst alternative at each of four information levels. Observing only how many words overlap the proposal already helps. Storing the identities of all other words can be unnecessary.

| Information | Unique wins proved on 13,063 small cases | On 1,024 larger cases |
|---|---:|---:|
| Original 80% peak test | 155 | 6 |
| Earlier length distribution and proposal mass | 575 | 385 |
| Mean shared count at each length | 497 | 538 |
| Full distribution of shared counts by length | 575 | 618 |
| Also the identities and probabilities of shared occurrences | 599 | 624 |
| All individual occurrence probabilities by length | 638 | 718 |

The mean alone discards the probability of the proposal. In 191 of the larger examples it settled a decision the earlier length test could not, but in 38 examples the reverse happened. The full overlap distribution contains both. The last three rows can only increase the number of provable decisions. These are counts on constructed examples, without any estimate of frequency in natural text. All rows address a proposed bag, which need not be the most probable one.

## Why these bounds are sharp

When only the count shared with the proposal is known, imagine that the shared occurrences always come first in one fixed order. Complete each reference with copies of a single fresh word. A competing phrase uses as many of those same first words and extra copies as its length allows. This one construction maximizes overlap for every competitor size and shared count simultaneously. With only a mean, mix the neighboring integers around the mean. The bound still holds with equality because the relevant changes of slope are all at integers.

If probabilities for words of the proposal are known, keep the actual shared part of each reference and replace the rest by that same fresh word. Select the most useful known occurrences first. Finally, with every marginal known, sorting gives the highest possible expected overlap at each length. At equal length a change of one word suffices to find the nearest competing score if the proposal is already first. An occurrence can only be removed or added in a way that keeps earlier copies present.

The unrestricted converse assumes a word outside the proposal is available. If actual quotations are restricted by a source, the test can be conservative. It still guarantees the winner when it succeeds, conditional on the given distribution.

## What was checked

At lengths one through three, we used proposals over three words and mixtures on every pair of outcomes, including the empty result. We enumerated competing answers over four words to allow the fresh word. All four completions reproduced their required information and attained the predicted bound. The audit compared 1,603,356 distinct-rival scores across the four types of records. In 63 of the 13,063 cases the proposal had no mass but was uniquely best under the true law. Additional synthetic laws at caps 4, 8, 16 and 30 checked all constructions, inequalities and agreement with the earlier length test whenever it succeeded.

These tests certify what a model's probability law implies. For the decision to be useful, the probability estimates must also be faithful and the tests inexpensive to run.
