# Does faster search still matter after paying for both neural encoders?

[Equivalence protocol](SPRUCE.md) · [Frozen choices](POOL-CHOICE.sha256) · [Prepared and fresh books](POOL-LIVE.md)

## Costs and controls

For the isolated host test use three paired measurements on each book in alternating order. Use the median total per implementation and book with its corresponding components. Include arithmetic means as a sensitivity check. Resample whole books jointly (seed 201241, 10,000 draws). Replaying saved answers measures only the calculation around the networks. Require equality with the old outputs, purchase schedule, observations, trees, phrase inputs, integer objective scores, starts, work and delivered text.

For actual service start with the one-pass Bekko book memory prepared before any question. Read the stored passage and region arrays only. Keep the same retrieval law and reader. Time twelve separate services on each book with fresh question encoding, ranking, reader calls, nested optimization and text delivery. No precomputed question vectors, responses, answers, or labels. Each request includes all 30 distinct question positions for that book. Use five blocks of twelve books with the previous balanced permutations, seed 201230. Warm each method on the first fitting book. Exclude the common book and device setup and verification after delivery. Report them separately. Run these services.

- The unchanged and optimized versions of the validation winner (after each read, one to eight reads, gap 1.5) and the transferred two-round rule (one to eight reads, gap 1.25). The latter is the prespecified implementation comparison because it is also used in the host test. Check work, dynamics, scores and deliveries between implementations. Resolve again with every phrase model evaluated at all 32 sites under the purchased replies for the two optimized adaptive readers.
- Optimized fixed counts 0, 1, …, 7. Seven was the cheapest passing fixed setting in this family on validation. Include the cheaper fixed settings regardless of validation performance. Quantify any advantage of the decision policy separately from the advantage of the software implementation.

## Decision rule

Score a correct delivery when the excerpt contains the complete marked phrase in one source passage. Retain all 5,400 views. Require the candidate and any fixed control to fall at most 54 hits behind both the original exhaustive dense reference and the new exhaustive dense reference in the preceding thirty-way trial. Use a stricter comparison requiring a gap of at most 54 from the best fixed score as well. Use the fastest eligible **optimized** fixed count. Estimate the best expected quality from a mixture of fixed batch sizes at the same time as the adaptive service. Include a mixture allowed to depend on the evaluation distribution but independent of request content. This is a comparator for the adaptive policy, without deployment claims for an oracle mixture.

Report book-paired 95% percentile intervals over 10,000 draws, seed 201242. Reselect control, quality cutoff and mixture inside each draw, report missing comparisons and require both lower quality bounds to clear −1 percentage point and a lower time ratio above two for a reliable doubling across this workload. The comparison to the unoptimized version measures the implementation change alone. The comparison to the optimized fixed readers measures the remaining value of adaptivity within this family. Repeated use of the same evaluation collection limits generalization.
