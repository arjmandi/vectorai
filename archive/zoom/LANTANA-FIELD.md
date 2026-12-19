# Can we compress the readings without losing the interaction signal?

[Equation](LANTANA.md) · [Reading plan](LANTANA-READ.md) · [What the shortcut preserves](THEORY.md#1032-can-two-readings-per-sentence-suffice)

**Exploratory plan before opening new model scores.** Consider only the sentences in the present display. For each of the three answers use its softmax probability and its centered logit divided by four, supplying both to every method. At each context size use the mean score with a particular sentence forced in and with it forced out, averaging over subsets of the *other* sentences of that size. The difference is one Bernstein coefficient of the field. Empty displays have no sentences and receive zero effects.

## Primary experiment

Integrate the marginal effect for each sentence exactly, calculate the root mean square of the effect along the diagonal and the standard deviation about its integral. For each of these three quantities and each score, pool over sentences by mean, minimum, maximum, standard deviation, cue contribution, lexical contribution and value at the strongest question match. The cue contribution is the mean of the values multiplied by a binary negation or exception indicator. The lexical contribution uses the fraction of different non-stop question words matched. For the last pool take the first sentence at maximum overlap. If the question has no content words all overlaps are zero. No edit annotation enters a feature. Give the same basic display descriptors to the controls.

## Alternatives with the same observations

- Use the ordinary history of earlier observations and word counts. Include another version with sentence count, number of sentences with cues, number with overlap, mean and maximum overlap, and overlap on cued sentences.
- Use only the empty and full readings, each singleton and each omission. Pool the singleton and omission scores by the same seven statistics. Include a second direct version with the differences from empty and full scores.
- Read every subset. A direct decoder receives the mean, standard deviation, minimum, maximum and mean absolute change from the empty and from the full reading over all subsets. Another pools each size's mean, minimum and maximum, first across subsets and then over sizes. A stronger control uses the conditional means before subtraction, summarizing each sentence's two response curves by mean, standard deviation and final minus initial. Apply the same seven statistics across sentences. Also give direct models the complete list of average scores by size in ascending order, padded with zeros after the last visible size. Another direct control gets both the leading and trailing changes and the spread of conditional differences over sizes.
- Use just the signed integral. Use the same integral, root mean square and standard deviation with only the smaller menu, using the correction in Section 1032. Include that approximation both trained separately and substituted into the already fitted primary model. For at most three sentences require agreement. Compare exact and reconstructed coefficient, integral and energy errors and the actual decision changes. Measure the effect on all requests, including easy cases.

The main comparison uses the full field with the grouped reader and the previously available eleven streams in the shared history. Also test the grouped reader alone with the same features. Exclude only the signed integral and its two energy variants from the direct menu. Include prior studies as rivals. Auxiliary histories and expensive full sets are charged whenever used. The direct controls have the same right to every observation. An algebraic expression for a field is not new information.

## Numerical checks

On constructed examples verify the sum of the signed integrals, compare exact energy to independent quadrature, show identical endpoints with different derivatives, and confirm the exactness and limitations of the shortcut. For the actual panels check the reconstruction identities, estimate deviations by number of visible sentences and ensure that an earlier result sees only its local subset scores. Re-run construction and compare fingerprints before any fitting. Precommit training choices and statistical rules separately.
