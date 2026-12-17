# Can we choose a better quotation from the same uncertain reader?

[Optimal memory for expected word overlap](WALNUT.md) · [Real intervals](ACORN.md) · [Early stopping](OLIVE.md) · [Paragraph data](YEW.md)

The earlier [position calculation](evidence/DICE.md) treated a word at a different location as a miss. Human F1 gives partial credit for the same normalized words, including copies found at different locations. A quotation can have the most likely endpoints and still lose on average to another interval. Test whether the word field matters to that decision.

## Hold the source and computation fixed

Use the two [development sets](YEW.md) with 2,048 questions each and the pilot. For each new question choose just one of the eight passages using the maximum source probability of the already fitted rich estimator, as in the one-purchase control. Each variant keeps that paragraph. No source or answer key may influence the choices. Read the five forecasts below on that passage alone. The scored endpoint arrays are from the larger archive of all eight passages, so this is a replay and cannot establish delivery time.

- Endpoint probabilities from the small model, with no joint read. Convert to log scores in its original temperature units of 0.8, clamping each predicted probability below $10^{-20}$ before taking its log.
- The full original reader and the full adapted reader separately.
- The adapted reader with the heat priority at a quarter of passage work, and its matched attention control at the same quarter. Keep the original retained endpoints. Neither reader has access to another reader's scores.

At the chosen paragraph allow any original span of up to 30 wordpieces with both endpoints retained. An interval includes its original interior words. Normalize it by the human answer rule, retaining repetitions. Define the probability of a span to be proportional to the exponential of its start plus end score divided by temperature. Only legal intervals enter the normalization. Compute the sum of endpoint scores in binary32 as in the original reader. Try temperatures 0.25, 0.5, 0.75, 1, 1.5, 2 and 3. Round cumulative probability in increasing start order, then increasing end, to $2^{25}$ integer tickets. Measure the variation introduced. Use the resulting distribution for the exact decision.

## Four choices

1. **Endpoint mode.** The previous maximum start plus end. Recover its original coordinates with no exceptions on the four paid forecasts.
2. **Bag mode.** The most probable nonempty normalized bag, pooling repeats. The answer remains a contiguous original substring.
3. **Expected position F1.** Maximize the expected overlap with a random interval counting matching positions, even if a different position contains the same word.
4. **Expected word F1.** Maximize the expected normalized multiset F1 against the same law, using the new field. Empty normalizations contribute zero. Break score ties with the highest original endpoint sum, then the earliest start and end. Use the original mode when every candidate has zero word utility.

For each reader and each of the last three rules select its own temperature by the highest human F1 on *tune*, with ties to lower temperature. Retain the entire grid. Seal the choices before evaluating the scores on *check*. The primary test compares the selected word rule for the quarter heat reader against the original endpoint choice and separately against the selected position rule. Require positive lower 95% limits for both F1 differences on 10,000 paired article resamples. Report the other comparisons even when unfavorable. Expose shifts in exact match, answer length, address changes, selection errors and effects on each of the two collections. These are familiar development articles. A model's own expected score is distinct from performance on the human references.

## Adaptive numerical work

Independently verify the exact integer calculation against enumeration on small cases. Check ordered source spans, repeated terms, empty normalized answers and changing availability. On each distribution record which of the four peak tests succeeds. For each success require the proposed answer bag to attain the full maximum. At the selected temperatures repeat the decision with $2^6$ and $2^{12}$ tickets, compare with $2^{25}$ and measure any change in actual answer F1. Measure the cost of the maximum, grouping, exact decoding, the simple early exits and the sharper tests separately with all required steps. The question and neural scores are held fixed in this measurement. Do not equate any improvement here to a speedup for the entire reading service.

The approach relates to [minimum Bayes risk in question answering](https://aclanthology.org/P13-2075/) and [confidence-based pruning](https://aclanthology.org/2023.emnlp-main.767/). The product assumption can distort the answer law, as discussed in [Rethinking the Objectives of Extractive Question Answering](https://aclanthology.org/2021.mrqa-1.2/). We test this explicit distribution and make no decoding guarantee against another model.
