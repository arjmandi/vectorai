# Buying enough of the question to shortlist eight passages

[Question](FANS.md) · [Derivation](THEORY.md#467-an-exact-path-from-one-question-direction-to-many) · [Earlier numerical results on the same books](evidence/GAUGE.md)

## Representation

Use the original word-only nomination packet with 256 training probes and ridge 1.5, copied unchanged from the numerical comparison. A new sparse posting reader uses 16-bit passage identifiers. A request comprises 32 vectors of width 96. The direct teacher normalizes the stored vectors and the query, reads every real position of each paragraph and averages the 32 maxima. Rank by descending score with ties resolved by ascending address. The target is eight addresses at the teacher's numerical precision. The compact model and original vectors must **both** be available. The final step gathers the actual positions of a purchased passage before taking the teacher's maxima. No candidate oracle may participate in this step.

## Fifty-two possible nominations

1. The original 32 directions provide the main full-direction control.
2. Keep 4, 8, 12, 16 or 24 directions. Compare the first directions scaled to match total count, the sums of consecutive groups as equal in size as possible, and a single pooled tail after the first $m-1$ directions. These three controls can also buy an adaptive number of passages.
3. Starting from singletons, repeatedly merge the two groups with least increase in angular loss. Break ties by the least original index on each side. Compare four projection rules. Use the actual sums, restore their lengths, use a representative original direction weighted by the sum of lengths, or add a scalar correction to the summed score. The representative maximizes agreement with the resultant per unit of its own length. If the restored direction has near-zero resultant norm, use its first member. The scalar correction uses the first 96 query matrices in the training-only probe bank, grouped to eight directions. Fit one nonnegative coefficient per passage using only the gap to the full compact calculation. Apply it at every width. This is added write work.
4. For these four rules also select the smallest width of at least four whose angular deficit per direction is at most 0.015, 0.035, 0.060 or 0.100. The criterion depends only on the current question. Always evaluate the reader's separate affine term on the original mean.

## Calibration without evidence labels

Use the same 749 requests in the eight calibration editions. Observe **only** the direct teacher's addresses for this selection. For each of the 52 scores try both a fixed prefix and a margin from the eighth best cheap score, in multiples of the population standard deviation of that question's cheap scores divided by 4,096. A margin purchase is capped by the first 512 cheap addresses. Always read at least eight.

At either type of price compute the smallest setting in the capped family capable of including each direct target address. Take the larger of the empirical 96th percentile of the per-request maximum and the 99.2nd percentile across all eight addresses per request, both rounded up in rank. Mark an infeasible target and fall back to the full cap if necessary. Verify the actual outputs with the purchased reader. Include the older 32, 64 and 128 full-direction prefixes.

Time the calibrated policies twice on the eight development editions, in varied order. Keep the cheapest by total request time among settings meeting both 96% exact order and 99.2% address retention, measured across requests. If none qualify minimize the sum of the two shortfalls before time. Break remaining ties by name. Apply this selection independently to the following families.

* **Full directions** with either purchase rule, including the three fixed controls.
* **Contiguous** methods from item 2, using either purchase rule.
* **Representative**, **pooled**, **restored** and **radius correction**, each separately.
* **Primary** among the pooled, restored and radius methods. Also report the best fixed width within these three and the best question-dependent width. Keep each distinct policy once. No choices depend on speed on the test books or relevance annotations.

## Test

For each of 1,953 requests in the previous 20 test editions, issue a call for eight addresses. Measure directions to addresses. Include normalization of the query, construction of the pooling hierarchy where required, the actual shortlisting decision, gathering only the requested teacher positions and ordering the results. Track book preparation separately. An accuracy comparison without a timer is not eligible as a speed control. Keep array payloads distinct from total memory. Preserve outputs and verify digests before grading. Report both orders of execution. All geometry is precomputed only on the book side. This task does not include tokenization, the question encoder or the answer generator.

1. Compare with the direct normalized reader, the unpooled cheap score with exact verification and the simple calibrated alternatives. Also compare with independently distributed CPU implementations on the same vectors. Include the existing corrected Col-Bandit settings at 0.2 and 0.4. Check the numerical effect of padding before interpreting a MaxSim score. Report any interface-specific limitations.
2. Require point estimates of 95% ordered agreement and 99% direct addresses retained. Also require completion within one point of the direct reference. These criteria concern the same request stream. Acquisition of a new source and use of an answer model are separate stages.
3. Compute work-weighted uncertainty by resampling 19 works together with both editions of the repeated story. Use 20,000 paired draws with an adjustment across the three quality endpoints and the time ratios of the primary reader versus the selected full and contiguous alternatives and direct calculation. Separately report the cost against the cheapest observed competitive alternative among all other families. Do not select only on speed if accuracy fails.
4. On the first five requests from each edition compare the predicted support and bounds to the full **compact** score. Include a measure of how many paragraphs the bounds could have excluded with certainty in exact arithmetic. Check containment and disclose the numerical tolerance. This diagnostic is independent of the empirical shortlist. It does not certify the latter.

All earlier test results remain known. These are engineering and geometry experiments on a fixed workload. A faster kernel on one processor does not imply a faster reader on another, or a more useful answer.
