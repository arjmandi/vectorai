# Can a reader change the question without running the network again?

[Open the offline reader](../output/Vectorai-Quotations.html) · [What the model learned](ABSENCE.md) · [Price proof](RATES.md) · [Full article test](EDGES.md)

Give this reader a sentence and a subject. It calculates the opening and closing rates for 25 supported questions in one pass. The interface contains the vocabulary, projected embeddings, learned weights, original answer threshold and solver. You can open the HTML file directly in a modern browser. It works offline and makes no network requests.

## Three ways to test the idea

1. **Change the question.** Pick *Two directors* and inspect the proposed names in the original sentence. Open the list of all predictions. Switch from director to another property. The same stored rates produce the new answer without calling the original model. Some of these other guesses are plainly wrong.
2. **Change the price.** Lower the charge per quotation. New pieces can appear between old endpoints or split a phrase. Shaded context indicates text shown earlier on this path. A fragment can be part of a name, and a negative price can encourage the reader to guess.
3. **Change numerical resolution.** Move the solver from one implicit step to 4,096 steps or its analytic value. This **reruns** the four layers with different arithmetic to test the effect of resolution. Every component follows $z'=r(v-z)$ on each token. The weight retained from the previous token is $e^{-r}$ analytically and $(1+r/m)^{-m}$ after $m$ implicit steps. Convergence concerns the arithmetic. It need not correct a mistaken interpretation of the text.

Try *A director credit* and *A negated credit*. Both can return Peter Green even though one sentence says he did **not** direct the film. Exact addressing, a converged calculation and a true statement are different requirements. This failure motivated a [separate test of every property](EDGES.md) on new documents. The small reader is a demonstration of reuse with a fixed vocabulary of questions. Do not rely on its unsupported claims as a factual source.

## What was checked

The [JavaScript implementation](../lab/quotation-core.js) uses a projected word table adapted from [MS MARCO MiniLM](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a) and includes its [Apache 2.0 terms](../lab/Apache-2.0.txt). Only the fixed network and lookup table are embedded. The browser does not call Python. Replacing the sentence or its subject requires another pass. Switching the named property after that pass does not.

On 244 constructed inputs, [6,100 role decisions](../output/quotation_checks.json) agreed between Python and JavaScript both at zero and the calibrated fee, with maximum observed endpoint logit discrepancy of $7.63×10^{-6}$. The 161,610 additional price checks include exact boundaries and nearby prices. This is numerical verification on examples, not a guarantee of matching every possible input. [Browser checks](../output/quotation_browser.json) exercise the local reader in two color schemes across seven widths from 320 to 1,440 pixels.
