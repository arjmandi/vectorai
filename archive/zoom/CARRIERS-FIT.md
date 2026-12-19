# Can we change the dictionary and the fitting directions separately?

[Input construction](CARRIERS.md) · [First compact reader](evidence/COMPASS.md) · [Storage contract](COMPASS-FIT.md)

**15 December.** The first compact reader has been graded. Its selected fit gave 18.38% centered error, 68.13% address retention and 30.30% complete evidence. The analytic slope match achieved 75.31% retention and the curvature match achieved 34.24% complete evidence with 74.38% retention. New carrier vectors are being created. No new dictionary has been evaluated.

## Isolating a scientific effect

The first study rewarded a low average error over the score of every paragraph. The rank of the eighth passage depends on a few competing addresses. We will give selection more reason to preserve the ranking, and use **one global choice per family from two books**, always within 399,360 bytes per book. Use the same full contextual V reference, normalized query rows, source ranges, inverse document frequencies, question weights, storage format, basis, quantization and strength as the earlier trial. Compare to the earlier selected field and both analytic corrections on all 406 questions. This is exploratory use of a known panel.

### Dictionaries

All new alternatives use at most one 384-wide binary16 row per vocabulary item. Preserve the same binary32 analysis and synthesis matrices for comparability.

1. The original table, regressing an unseen WordPiece from its lexical input.
2. The unit V response with the target isolated.
3. The normalized mean of eight V responses at the target inside the two other books.
4. The empirical sum from those books plus eight copies of the mean carrier response, normalized.
5. The same mixture divided by the combined count rather than rescaled to unit norm.
6. Only for tokens with **no** empirical occurrence, replace the prior's response by the unit carrier mean. This isolates the missing types while holding all other rows fixed.

Use the same material for these comparisons. In particular no book-dependent query vector or dictionary is supplied to the reader for free. Construct the six tables independently and compare only deployment of one table at a time. At each deployment the encoder receives the new question, without the book. Fresh inference on the original book is forbidden.

### Probes

For a fixed source, compare the ordinary 2,048 directions with a new set of 2,048. Keep the first 1,024 *Wild* directions. Draw 1,024 positions without replacement in the volume to be encoded with weights equal to the inverse document frequencies used at read time. Use their contextual V out of the original source. Use random seed 41714 separately per book. This creates a strong self-match that a real question may not have. It is an upper-pressure test on how much the writer can learn from the book's own vocabulary. Declare the cost of the new teacher evaluations. We can reuse directions between competing fits, but every distinct direction's projection must be computed. Neither selection rule sees target test probes.

### Fit the price of changing the initial slope

Retain the mean shift and variance correction and the previous fitted correction at ridge 0.001. Additionally keep the initial slope exact before projection while fitting just the scalar. For each probe $u$ subtract from the reference and the lexical forecast their respective initial linear scores, obtaining $y_*$ and $l_*$. Fit on all 2,048 probes by minimizing the mean of $w(y_*-\lambda l_*)^2$ plus $10^{-5}(\lambda-1)^2$ over $[0,2]$. Try $w=1$ and $w=1+31\,1_{\{g\ \text{is among the eight highest-scoring sources for this probe}\}}$. Both price all omitted addresses. Also test a further correction that fits a **small deviation** from the initial slope. Keep that scalar from the weighted rule fixed. Regress the residual after both moment terms on the standardized projected coordinates and the intercept with ridge 0.05, adding this correction before quantization. Compare a raw, uncorrected type-only reader and allow each bit depth of the original menu. Repeat every fitted rule for the maximum control with the same directions, target, lexical table and budget, using the arithmetic word mean as its centering point. Include pure vector regression on either probe list, with both old ridge values. Include an uncorrected maximum.

## Selection, grading and accounting

Score all alternatives on the 72 questions of *Alice* and *Oz*, on their original scores without human labels. Compute each book's retention at eight minus **one quarter** of its centered error. Maximize the average of this value across both books, breaking ties by alphabetical name. Resolve the name to a deterministic packet independently for each remaining book. Never use an evaluation question to choose the width or fitting method. The book can determine how many coordinates fit at the selected bit depth.

Choose independently among all corrected finite-strength alternatives, the same search limited to the old table, finite-strength alternatives using only ordinary probes or no probe, finite-strength alternatives fitted using the new probes, maxima with correction and pure vectors. For the primary choice also keep the exact matched settings with the original table and with the other probe list if applicable. To isolate changes in the dictionary, report the initial slope and variance correction with each table at eight bits. Retain the best uncorrected dictionary separately. If two policies select identical outputs, count and disclose that agreement.

The primary target is still 20% centered error, 80% address retention, and completion within one point at eight. Compare the chosen reader to the earlier selected fit, the analytically shifted reader and the new maximum in both centered error and retention. Also compare the two probe families on retention. Compare against full V on hits at three and completion at eight. Use 20,000 whole-question resamples within book with seed 41718 and two-sided Bonferroni intervals for these nine comparisons. Report four-source performance and actual words. A later analysis may condition on the frequency of missing vocabulary without changing this list.

Any gains here concern fitting the function and serving it from a finite record. We are not claiming to be the first to query a lookup table. Evidence of efficiency requires projecting fresh questions and comparing the resulting service on the same machine.
