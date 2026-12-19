# Can we infer where evidence starts and ends from the shape of the response?

[Problem](TULIP.md) · [Numerical test](evidence/PETAL.md) · [Sampling schedule](TULIP-DEVICE.md) · [Existing book reader](evidence/MAGNOLIA.md)

The field can change direction within a cell. On the first two fitting questions the largest coarse slope alone never selected the exact word with the largest increase using the first maximizing location. More fundamentally, a quotation may contribute over an entire clause, and a model can start answering correctly even before its last word. A sentence may also reveal only at the end that an apparent match was false. Test a family of predicted response *shapes*, keeping negative evidence.

## Signal model

For one question in one observed region let $s(t)$ be the score at a measured word boundary. A candidate quotation in absolute addresses $[a,b)$ contributes a constant unit-total forcing while its words become visible. Let the response satisfy

$$
u'(t)=\frac{\mathbf 1_{[a,b)}(t)}{b-a}-\rho u(t),\qquad u(-\infty)=0 .
$$

Treat the zero-decay case as having zero state before the start. Use both permanent change and exponential decay with time constant 16 words. Also consider abrupt onset after the first or the last word. Evaluate the exact solution at every sampled point. A decaying response can lose strength as later words compete with it. These are models of a reader's response, not recoverable facts about the source.

A high final score on its own can be caused by background content. Fit $s(t)=\alpha+\beta u(t)+e(t)$ by least squares with a free intercept. Also remove a linear trend in length as a sensitivity to generic drift. Project each proposed shape and observed response away from these nuisance columns. Retain the signed fitted direction, the size of the projected shape, the reduction in squared error and a normalized agreement. Include a flag for an invisible shape. Never infer a precise onset when two proposed causes produce identical sampled curves. Derive and check exact equivalence with a dense regression, including singular and truncated shapes. Compute scores from every layer by the identical tied projection as the earlier checks. Use predefined layers and averages for the larger span tables.

## What additional information is allowed?

Use the earlier matching, cross-fitted word predictions, question likelihood, location proposals and sentence protection. The shortlist of eight measured locations remains fixed. No targeted rereads of the other 24 are allowed. The prior can still place evidence in any original location. Compare whole-passage measurements, direct observations of the prefix curves at the 16-word and eight-word schedules, signed increments from those same observations, and the profiled response fits. A direct reader gets the raw sampled logits and locations, including local boundary values and variation in the direct controls. It may learn a nonlinear relation with candidate intervals. It must see the same visible inputs, the same training supervision and the same candidate geometry as the proposed reader. Include both level-specific and shared-model controls. Separately test against strongest earlier displays. Finer readings require more prompts. The primary evidence comparison only matches the displayed word limit. Speed and adaptive work must have their own tests.

## Measurement before fitting

On every eight-word grid, drop the middle samples between the retained sixteen-word observations. Compare the interpolated and real hidden scores for the final layer and the last four-layer mean. Keep all questions including those with no decisive change. Report measured sign discrepancies, total hidden variation, per-passage errors and physical positions. Compare response designs on synthetic permanent, transient, linear, constant and negative cases, on translated and clipped intervals, and on fitting data. In separate later decisions freeze estimation and adaptive querying before fitting. Only 24 training books are eligible for supervision, and test grades are reserved until after development choice. Everything here is exploratory.
