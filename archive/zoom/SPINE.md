# Can we keep working on the answer while stopping work on most of the question?

## Why a second intervention is needed

With a ready story, the [dense arithmetic ceiling](evidence/PREFIX.md) is about 1.5× for the current panel. The remaining expense comes largely from processing **new** words through every layer. For a single multiple-choice decision the model consumes a question, four alternatives and instructions. Only its last state determines the answer. Many other words can still be important to that state.

The question is whether a small part of the computation can continue consulting a memory of the other tokens **inside the upper layers**. One hypothesis is that a layer's current state and recent change predict what the layer above will need. The writer can observe these changes for the entire story without seeing the question. We will fit a cheap equation to those changes and see whether it transfers to incoming text.

## Methods to compare

1. **Keep the full calculation.** Use every layer, both with the full story and with a compact one. This separates mistakes made in writing from those made in processing new words. Compare a native cache where possible.
2. **Read out early.** Apply the model's final normalization and output projection to an intermediate last token. [Modern early-exit tests](https://arxiv.org/abs/2603.23701) caution that the apparent redundancy of intermediate layers can be misleading.
3. **Continue on two positions.** Following [SimLens](https://arxiv.org/abs/2507.17618), retain only the very first and final prompt positions and run the upper blocks. Use the already computed first-token cache, possible by causality. Distinguish renumbering the two positions from preserving absolute locations. A constrained four-letter decision may agree with the reader even if a different token has the largest vocabulary logit.
4. **Continue with the story.** In upper layers let the last few new words attend to the story, themselves and one another. Keep the original positions. Evaluate omitting the earlier question states and also making them available by recomputing their upper keys and values from copied states, drawing on the [state copying method of CALM](https://arxiv.org/pdf/2207.07061#page=4). No additional updates of those early question states take place.
5. **Predict the missing states.** Fit a small per-channel linear model on the document tokens. Compare an estimate using only the stopped state with one that also uses its recent change. In both, recompute the layer's own keys and values for the inactive positions. Every transformation of an active position runs as usual. Compare against the cheap copy. [ADEPT](https://arxiv.org/abs/2601.03700) is a related approach to predicting states for early exits.

## Tests that can rule out a gain

- The final layer never needs the outputs of the other tokens for a single next-token decision. Stopping those tokens immediately before the final layer and using their **exact** keys and values should match all four full logits up to ordinary arithmetic error. Stopping earlier should be held to a measured standard.
- When the active set contains the whole question, all continuations using the original context should agree with the usual reader. Check separately that applying the first-position cache gives the same answer as a two-token continuation when positions are renumbered.
- Fit on prefix states only. Show whether the recent change improves the predicted states, attention response and choice over a direct fit from the same history, as well as over a copy. Improving an average across the story is insufficient evidence about the answer decision.
- Charge the fit, extra state projections, the remaining upper blocks, the selection of which path to use and every fallback. A speedup over an uncached read is informative about reuse. The standing target is against the best comparably accurate simple alternative on a ready memory. Treat reductions in dense arithmetic, observed time, stored memory and error as separate outcomes.
- The evaluation decides one letter. A generative answer would require a separate test of the approximation's effect on all following words.

This is a proposal for a physical reader. Plans for a timing or quality trial must name depths, tail widths, exact competitors and the rule used to select them before seeing validation outcomes.
