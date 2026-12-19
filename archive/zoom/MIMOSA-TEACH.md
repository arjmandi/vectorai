# Can training labels teach a frozen reader to identify both ends of a quotation?

[Source inputs](MIMOSA.md) · [Earlier supervised features](SYCAMORE-FIT.md) · [Alignment audit](evidence/YARROW.md)

## Two sets of training labels

Use the 720 questions on the 24 fitting books. Inject no passage. In both sets a candidate must be in the precommitted five passages. If several exact matches are present, assign them equal fractions summing to one per question. If there are none on the shortlist the local response is zero. In the literal set require the exact original marks. In the extended set allow only the additional contiguous token alignments from the source audit, and only if the literal label is missing from the **entire** book. Keep all occurrences within one passage. Report fits with zero local labels and context crossings. No labels from development, evaluation or other questions may enter an input window.

## A finite set of spatial measurements

For an interval $[a,b)$ in word addresses, use impulses at $a$ and $b-1$ and the binary interior indicator. Add the centroid split, using fractional progress from zero to one across the interval and zero elsewhere. For each endpoint and scales 4, 16 and 64 words add the two-sided solution of $u'=-u/L$ in outward distance from its impulse with $u(0)=1$. Add the probability that a phrase exists somewhere in the passage. These eleven targets are linear in the mixture over training occurrences. There is no source at the edge of a model window. Do not truncate at such edges.

Keep each word's first and last subword hidden states averaged separately at each of layers 6, 9 and 12 of the frozen answer reader. Also preserve the two original start and end logits at the outermost subwords relative to their null logits. For a single-piece word the average is its own vector. Teacher signals enter **only** after states have been computed.

For a training set of words with vectors $X$ and targets $Y$, minimize the mean squared residual with a separate intercept, and ridge penalty on the coefficients equal to 0.01 times the mean diagonal of the centered feature covariance. Compute the normal equations from per-book moments in double precision. For every fitting book leave **its complete contribution out** before producing its projected inputs. For all other books use the one pooled training fit. Give both the literal-only and extended heads the same underlying reader data.

This is supervised compression to a small number of coordinates. The absolute outputs can be negative and are features for the next estimator. They are not calibrated probabilities. Direct readers may use the same features. Isolate the contribution of the teaching signal, and separately that of the equation used to score a candidate.

## Checks

Keep word order and every overlapping read on a reproducible CPU path. Compare against singleton and explicit attention on a fitting-only rehearsal, including padding changes and unrelated rows. Set an absolute tolerance of 0.003 in float32 for those numerical challenges. Require a zero difference on a fixed repeated input, fixed parameters and repeated archives. Test the moment calculation against direct regularized least squares and leave-book-out invariance under changes to the omitted targets. Hash all input identities, fitting targets, sufficient statistics and projected features. Use no book-specific parameters made from an evaluation label.
