# Can an unread answer still win?

[Forecasts available before payment](evidence/NEARBY.md) · [Limits of the old decisions](evidence/SWEEP.md) · [Hindsight](evidence/LEVER.md) · [Original experiment](evidence/TILT.md)

## An observation has to change the final answer

With an existing quotation in hand, the mere possibility that another paragraph is the correct source can overstate the benefit of reading it. Even at that source, the next answer has to beat the incumbent's score. It could also replace a good answer by accident. Use the actual stopping rule's score to estimate these events as the incumbent changes. This allows the order in which the reader asks for evidence to change during a search. The earlier order remained fixed.

These decisions follow the recent training-side calibration results and precede the new policy selection and service evaluation. The 3,072 design questions and all five evaluation sets have been used for earlier studies. No estimates are fitted on them. A new success on these collections would be exploratory.

## Rule

Use the [five fitted views](NEARBY.md). Before any paid observation, let $p_j$ be the eight independent source forecasts divided by the greater of one and their sum. Leave the remaining probability for an absent source. A rank weight $w_j$ adds the two usual premiums for a passage initially ranked fourth or below in retrieval and in the locator. The initial candidate $f$ is the existing locator vote. If we have not read anything, charge against the estimate
$$
p_f w_f r_f+\sum_{j\ne f}p_jw_j.
$$
Here $r_f$ is the conditional predicted shortfall of the original quotation. Test the positive repair forecast as an alternative. If allowed to start, buy the highest $p_jw_j$. Use the paid score $M_j=b_j+1.5 s_j+\gamma\log w_j$, where $b_j$ is the original retrieval prior and $s_j$ is the full reply peak minus half its null score. Return the largest paid score with ties favoring the lower retrieval index.

For a reply already bought, estimate the probability $q_j$ that this paragraph is the source. Replace the unnormalized mass of this location by $e_j=(1-p_j)q_j/(1-q_j)$. Use $D$ for the sum of the updated masses, including the absent-source mass. If the present incumbent is $h$, estimate the following quantities for each unread $j$.

1. The probability $C^+_j$ that the new score would beat the incumbent if the new paragraph were the source. Use the empirical distribution of $s$ for **all true addresses** in the 3,072 paid training rows. Compare scores after adding each candidate's current offset, with the actual tie rule. Hold this distribution fixed across views and all evaluations.
2. The corresponding probability $C^-_j$ using all wrong training addresses.
3. The next bid is $(w_jp_jC^+_j-w_he_hC^-_j)/D$. If the highest bid is at most the continuation price, stop. Otherwise buy that passage and repeat. Keep the missing source in the denominator even though it cannot earn a reward.

The bid is the exact one-step expected change in weighted correct-source credit under a stated local model. It does not include subsequent opportunities, identify the correct wording or guarantee calibration. We will check its derivation, direct evaluation, ties and purchase records. In the first control ignore displacement of a correct answer. In the second make every correct answer win and every wrong answer lose. A third uses the earlier minimum-time rule with the new priors, including missing mass in the residual. Keep the same final choice under all these rules. Unavailable replies must never be given to the deployed controller. At most eight are purchased.

## Fixed comparisons and selection

Use the original eight premium pairs. Try terminal multipliers of 0, 0.5, 1, 1.5 and 2. Use the 74 previous nonnegative prices independently for opening and continuation, plus a forced-start option. Fit the two empirical score distributions on tuning observations only. Choose prices and premiums on the separate design set with [the earlier five selection criteria](TILT.md#selection-before-assessing-the-five-collections) and its fallback to the exhaustive reference. When prices are zero a negative bid still cannot authorize a purchase. Include all design failures and test the selected settings through separate sequential calls.

The primary reader uses the exponential field, predicted shortfall and both chances of displacement. It minimizes design reads under the four one-point limits after the same deduction of a quarter of the average absolute changes. Compare all five input types using all four continuation decisions with the shortfall opening, and the two displacement rules with predicted repair. Include matched versions of the primary reader that change just the input, the opening or the continuation. If the primary needs a fallback, use its ordinary point choice for the matched settings, then its selection by worst loss under one read. Preserve the actual primary result. Include the two recent source readers at 1.452 and 1.479 reads, their primary control and the earlier source clock.

Compare against the previous 90 fixed settings and 18 more. These choose a constant count from zero to eight and order by the primary reader's initial $p_jw_j$, with the direct terminal score or the primary terminal multiplier. Use the same alternative if the primary needed a fallback. Only a price-dependent observation can change the order for the adaptive reader. Take the best mixture across all fixed settings at each cost and resample the articles together, optimizing the competitor again on each draw.

## Evaluation

Freeze all decisions and paid records before scoring the evaluations. Use the three 10,000-question panels, the separate 10,570 SQuAD development questions and 3,000 adversarial questions. Preserve the same original locator and exhaustive references, fees, grades, question groups and 10,000 paired article resamples. Verify all aggregate costs against the underlying decisions. Use the exact minimum cost of a fixed lottery satisfying the four sample requirements, together with the pooled one-sided 1% limits on the four changes and the 99% upper endpoint of cost. The target remains one paid read, at least twofold savings over a fixed mixture at the quality limits, a positive lower two-sided 95% limit for F1 gain at equal work, and all four lower quality limits within one point. Report counts for questions with zero, one and several purchases and how often the order changed from its initial ranking. A purchase count or unpadded token count cannot establish live service speed.
