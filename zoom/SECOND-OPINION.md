# Can we buy the second reading only where the evidence can still help?

**Additional test of the three goals in one interface.** After verifying all the broad-first development scores of the lexical and public readers, optimizing their predicted scores on the three-level shared display left little improvement in the observed grades. The new shared reader is in its final training epoch. Its final logits, final calibrations and outcome on these views are unknown. All test grades are still closed. Keep all earlier plans intact. No new training on the test set. Use the fixed 17 statements in [ContractNLI](CLAUSES.md), with one expandable view per statement and the same three caps of 48, 112 and 224 words. This study tests a specific mechanism for cheap repeated statements. It cannot settle the target for arbitrary questions on a book.

## The missing quantity

For a fixed prediction, reward a correct unmentioned decision if the reference is silent. If mentioned require the right polarity and every marked span. Average the three rewards equally for that statement. A predicted affirmation on a silent case gets zero. This measure charges a false alarm and a missing qualification. Retain the mentioned-only score, class accuracy, F1 for contradictions and entailments, mAP, P@R80, nestedness, source costs, multi-span, contradiction and cue-bearing subsets. The expensive reader can be wrong.

The first view is the shared twelve-layer pass over each pack and the lexical reader. Both see the full menu. Optionally pay for the public specialized BERT using all of its windows for one statement. It must not be evaluated at unpaid statements in the live test. The complete reference is a separate baseline. All displays have the broadest-first chain rule chosen after the earlier development study, unless a control is explicitly marked.

Let $m$ be the estimated probability of a mention, $s$ the probability of the chosen polarity given a mention, $F_b$ the chance that a nonempty requirement set is contained in the present display and $K_b$ the probability that a nonempty requirement set **could fit at all**. Compute $K_b$ from the distribution of total marked word count implied by the predicted chain. Before seeing any new scores, value the best possible correction as
$$
V=(1-m)+m\overline K-
\begin{cases}
1-m & \text{if the first judgment is silence},\\
ms\overline F & \text{otherwise}.
\end{cases}
$$
This is the advantage of knowing the truth under the assumed law. The same nested masks can attain the clairvoyant ceiling, since a given requirement set fits at all budgets from its first fit onwards. Actual specialized gains may be smaller or negative. Simply buying for uncertain signs, high mention probability or the largest omitted mass can overspend on sources that will never fit.

## Prior and posterior

Combine positive, calibrated forecasts by a geometric path between **whole Markov distributions**, normalizing after multiplying their initial and transition factors. A backward recursion restores the Markov form. First use the shared model alone or mix in the lexical reader. On paid pairs interpolate the resulting law with the external specialist. Mix the two binary probabilities of mention and conditional polarity by the same log-odds interpolation, before thresholding. Compare the pooled law to treating positions as independent at identical marginals, and to separately mixing already normalized local transitions. Include original calibrated endpoint decisions. Preserve exact original source addresses. The number of topics is known to every method.

## Selection and falsification

* Freeze the detailed menu of blends, comparators and selection rules before evaluation of its development outcomes. Select the first and paid model using out-of-fold development inputs. Respect the earlier calibration choices. The selection objective must give both the inspection score and ordinary classification a role. No access to expensive outputs in the primary priority. Report development choices even if an endpoint is selected. Keep a fixed nontrivial blend as a secondary comparison.
* Use groups of four documents ordered by normalized text hash. Include the last partial group. Spend at most 1/32, 1/16, 1/8, 1/4 and 1/2 of the full public reader's **padded windows** within each group. Specialist windows cost 512 input positions. Compute available window counts by preparing the original documents before inference. No question can be partly purchased. Maximize summed $V$ at the cap by integral knapsack. **The primary point is 1/8.** Include a direct sign uncertainty control, the same method ignoring whether the evidence can fit, simple policies, static mixtures and a direct learned predictor trained on development gains. Estimate a ceiling using actual outcomes separately. Measure sensitivity to varying the precision of the law.
* Compare to reading none, reading every statement with the same fusion, separately running the public reader and using raw shared and lexical controls, and a random choice independent of outcomes. Show the strongest development-selected control at the same spend. A meaningful adaptive result requires positive paired lower limits on the inspection score versus the matched direct choice and the random control, adjusting the two primary contrasts together. The noninferiority target against all paid and against the calibrated public specialist is one absolute point for inspection score and classification accuracy. Report other losses including hard subgroups even if these thresholds pass. Resample whole document groups 5,000 times, seed 4807. No post-test budget or comparator changes.
* Time a fresh primary service including both first readers, all preparation, assignment, paid windows, fusion, source-linked masks and emission. Count changes from replay due to padding and rounding. Report warm throughput, all one-time costs and actual composition. Account for the cheaper first reading alone. A twofold saving against reviewing everything can coexist with a failure against a cheap competitive reader.

This is an empirical test of decision value. A positive perfect-information bound gives no guarantee that a second model resolves a mistake. The active timing is restricted to this fixed menu.
