# Can distinct question clues improve the first read?

[Overall goal](ROLES.md) · [Position-aware baseline](evidence/COINCIDENCE.md) · [Small encoders](evidence/TWINS.md)

**15 December 2026.** This is the first price-free stage. No additional cross-encoder is available to the first reader. Generate the 512 addresses with the static combined proposal, using original source order for the addresses and the fast implementation behind the earlier service. Use its 90 existing features including the word pairs. Measure agreement with the previous nominations and the previous ranker. Score each candidate with a second model using the raw query and an independently tokenized book. Require identical passage markers and retained word IDs to those of the previous encoders. Confirm the already computed 32-token question encoding convention. The study may reuse verified outputs for numerical comparison. A timing experiment must start with the actual input text and charge for tokenization.

## Comparison families

One judge uses the original static word-pair tree model with no student. A matched refit uses the same sampling procedure as the numerical additions. The four sources for additional observations are

1. **Static word means**, the frozen averages used to initialize the small writers.
2. **Vector regression**, the small student taught only to copy token directions.
3. **Winner penalty**, the small student that also learns the cost of switching a winning word. This is the primary inexpensive model.
4. **Original**, the full frozen encoder producing the 96-dimensional directions for both roles. This uses the earlier verified query and document arrays at the same precision as the [numerical comparisons](evidence/VERTICES.md).

For each, keep the same 512 addresses. Vary only the features added to the same static ones.

* **Mean** adds only the mean of the 32 word maxima, the same late-interaction score previously evaluated by itself.
* **Local** adds summaries of the individual maxima, the gap to the second word, average word response and the positions of winning words. Include differences between visible content positions and special query markers. It cannot see another candidate's token-level scores.
* **Relative** adds per-direction scores and evidence for four areas of the unpadded question relative to competing passages in the current 512. Normalizing within each position before combining can let a less salient phrase cast a strong vote. Preserve the four-column matrix for the role experiment. Also retain a reversed-sign or broken-alignment control, detailed before numerical selection.

Every ranker has a fixed 210 trees of depth six, learning rate 0.1 and leaf penalty two. Use the same seed 724, no tree tuning, one CPU thread in the fit. Use every eligible mapped training request. For each retain the leading 48, a uniform sample of 64 from the rest without replacement, and all positives. Weight the sampled tail negatives by the inverse sample probability. The labels of omitted candidates and candidate-free cases must not be used to replace proposals. Keep the same samples in every arm. Use only a masked source ID array, the book and that one question in the token feature extractor. The original book encoder is forbidden to the three inexpensive alternatives after training. The later assignment model will treat the resulting raw logits as evidence and the four local measurements as a latent explanation of differences between paragraphs.

Only books 0–15 may be used for fitting trees or testing feature implementations before the menu is locked. The corrected input panel of the earlier experiment is available for defining tasks and comparable outputs. Fit the assignment and price rules on development titles only. Before opening the new test scores, specify the control that sees the same roles but cannot distinguish their alignment, the complete-evidence and coverage contrasts, and the task-specific criteria for a speed claim.
