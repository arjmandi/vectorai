# Can an entire distribution help decide which words to show?

[Question](MIMOSA.md) · [Models and controls](MIMOSA-FIT.md) · [Choice of pass](MIMOSA-CHOICE.md) · [Previous closed views](SYCAMORE-DECISION.md)

Exploratory plan before any grade or display with these probabilities. The primary answer is the entire nested path selected from the **extended transport model**, with all available sentence mass, whole sentences, and the coupled solver. Use the same distribution at all three widths. Do not select separately for 48, 112 and 224 words. Report judgments of the meaning separately. Exact inclusion does not establish a correct short answer.

## Why integration before truncation?

If a sentence has 200 possible quotations, each can be individually unlikely while their combined evidence makes the sentence worth retaining. Taking the best few word pairs first can miss that sentence. Let each candidate transfer all of its probability to its smallest legal enclosing interval. Use every eligible pair from the retrieved passages. Merge identical destinations, which may arise even from different passages. Remove intervals longer than 224 words only after accounting for their mass. The empty event pays zero. Retain the original probability scale.

Two closure rules are available. One keeps the complete sentences touching a quotation. One protects sentences containing the [registered negation and exception markers](src/azalea_scope.py) while permitting partial views elsewhere. The sentence inventory is constructed on the whole stored book, independent of the question. A closure may include context across a passage boundary. The original quotation must be present in one actual source passage. Literal text and any break come from the original source record. A fixed splitter is not a guarantee of correct human scope.

## Comparisons

Apply these policies independently to **every** one of the 16 readers chosen on development by log loss. No placement choices use reference marks.

- **Entire sentences.** Keep all distinct affordable closures, summing every posterior contribution before rounding.
- **Cue protection.** Keep at most the 1,024 greatest-mass distinct affordable closures after summing all contributions. Break ties with earlier source position then earlier end. Report discarded probability.
- **Reduced resolution.** Additionally take the highest 16 and highest 1,024 original nonempty spans *before* closure for each protection rule. Retain their original probabilities. Keep their empty and removed probability in the accounting. This directly compares scoring uncertainty at different resolutions at identical word limits.

For each distribution and closure, round nonnegative masses to the nearest multiple of $2^{-40}$ after merging. Record and bound the rounding discrepancy. Run independent, small-first, large-first, middle-first and coupled solvers on every menu. Use the pre-existing capacity solver with a limit of 128 branch expansions for the coupled search. Record bounds on the best attainable sum of weighted gains and check the returned coverage directly against the uncompressed coordinates. Require containment at every label for all but independent policies. Inspect every displayed sentence under the registered rule, check all exact word and character addresses and score every occurrence. Keep empty screens. Report the work of scoring and placement separately. A smaller output is not evidence that the underlying inference ran faster.

## Decision and uncertainty

On 16 development books also choose one direct alternative among all other score families and one variant of the primary reader that keeps the coupled solver, maximizing the **minimum** deficit-adjusted count across widths and then total count and earlier name. Use as reference maxima the strongest new direct results at each width, and report these two selections only as secondary diagnostics. The primary remains fixed. Lock the choices before unsealing any new comparison scores.

The main direct pool includes both supervision variants of every non-transport method including independent decisions. Include protected prior methods through TULIP, POPPY and MARIGOLD. Include SYCAMORE in the final panel when available. Compare separately to a direct display optimized independently at each level on the **identical** primary probabilities, to the strongest other variant of any method, and to prior results with no protection as a diagnostic. Report the maximum fixed policy and the level-wise envelope, with selection inside 10,000 paired whole-book draws, seed 72568341 as in [the previous comparison](SYCAMORE-DECISION.md). Give ordinary paired 95% limits at each level and on average and conservative simultaneous limits with tail probability 0.025/4 per endpoint. Require positive lower limits at all levels and on the mean, including the independent display challenge, before claiming the semantic zoom objective. The denominator is all 1,800 questions on all 60 comparison books. A result on these repeatedly examined books is exploratory. The same integral can also be evaluated directly. Numerical identity is a useful control and cannot establish superiority for a particular implementation.
