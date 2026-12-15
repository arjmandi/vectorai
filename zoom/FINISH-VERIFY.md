# Can we rule out a better selection of text?

This follows the [frozen development choices](FINISH-FIT.md), with unchanged [coefficients](output/finish-plans.json). There are three different questions.

1. Can we trust the arithmetic that compares the proposed display with every rival?
2. How much does an exact solution improve the score we optimized?
3. Does it recover better source evidence or improve the answer?

A proof for the first two cannot answer the third. The [derivation](THEORY.md#343-a-proof-about-finite-coefficients) and [checker](src/finish_proof.py) treat every saved binary64 coefficient and activation as an exact dyadic rational. Exactness concerns the finite menus at these prices. Anyone with the release can check an item's optimum without installing a generative model or obtaining a book. A separate reconstruction against the actual edition is needed to verify the menu itself.

## Development

On the eight tuning titles, [two integer tangent bounds](results/finish_certify_val.csv) proved that the deployed policy was optimal for 341 of 683 initial displays and 529 of 683 expansions. They proved regret no worse than 0.5% of the full-catalog value on 610 and 676. These are counts with a proof. The remaining choices need not be wrong.

[Partitioning the rivals](results/finish_proof_val.csv) gave an exact optimum for all 1,366 menus in 16.44 seconds of search, excluding setup, menu creation, serialization and replay. Of 683 compact displays, 79 changed and 76 gained more than $10^{-9}$ utility. The mean gain was 0.000615 utility units on a scale where the maximum possible value is four. The largest gain was 0.03719. On expansion, 32 changed, 30 improved by that criterion and the mean gain was 0.000046. This is a reason to challenge the scoring function. Improving the optimizer alone leaves little room for the mean score to rise.

## Locked check on the remaining questions

- Compare one tangent and up to two, including a positive perturbation of the proposed plan. The native solver uses a 16-step cap and a 0.005 stopping tolerance. Keep its actual decision as the deployed one even if the integer check fails.
- Attempt an exact comparison on both menus for all 1,366 reserved questions. Start at 40 bits with 128 leaves. If the remaining regret cannot exceed one millionth of the full utility, try replay at 80 and 128 bits. If the leaf limit binds with unresolved work, try limits of 512, 2,048 and 8,192. Retain all unresolved cases with their numerical bounds. Save the tree, recheck all advertised results and hash the release.
- Expansion in both checks preserves the deployed initial page. The alternative initial choice can be different. The two independent alternatives are counterfactuals at their respective stages and may not form a nested pair. Reconstruct the menu before connecting decisions to source text. Compare exact and deployed source coverage descriptively. The full language test always uses the deployed choice.
- Record search and verification separately. A verified optimum is an optional additional service. A controller that claims to *provide* it must pay for it.
