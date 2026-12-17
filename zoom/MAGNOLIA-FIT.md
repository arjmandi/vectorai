# Can token-by-token explanation localize an entire quotation?

[Likelihood equation](MAGNOLIA.md) · [Capture settings](MAGNOLIA-RECORD.md) · [Earlier reader](AZALEA-FIT.md) · [Numerical audit](results/magnolia_train_quality.csv)

Across 5,760 fitting reads the mean absolute discrepancy between the integrated signal and the actual change of token log probability was 0.01862 nats. The maximum was 0.38718. The error exceeded 0.1 on 199 reads. Keep those responses in this study. Summing the rounded word field contributed at most another 0.000482 in this diagnostic. The original memory rows indexed by the prompt are contextualized too. They accounted for a mean 0.39384 of the mean total change of 1.43802. They are never attributed to a physical quotation.

Fit three matched readers. Change only which measurements they can see.

1. **Direct** concatenates the earlier 304 conventional relevance features per word with FLAN cross-attention and projected encoder observations. 
2. **Tangent** also includes FLAN's signed and absolute sensitivity to memory strength at full exposure. 
3. **Integral** also includes the eight-step integrated key, value and absolute contributions. It has access to the same endpoint fields as Tangent.

Use the same holding-out of four groups from the 24 fitting books for all supervised word predictions. Retain the four earlier word tasks and standardized ridge. Study whether a hard span can be located with the reference midpoint already present and whether actual top words have changed. The raw question log likelihood and the advantage over an empty decoder, including variation across the question, are direct features for **all** three regional readers. Include scores relative to the other seven observed regions. Mark unmeasured alternatives explicitly.

For all candidate regions retain the original AZALEA direct contextual features and the new cross-fitted word descriptors for that representation. For the conditional hypotheses likewise supply original regional context and both pointwise and aggregated signals from the new representation. Reuse exactly the middle, rank, center and two endpoint tasks on fitting books. No new choice may use a test mark or an Answer string. There are 32 regions per question, of which eight are additionally read. Estimate distributions over 32 plausible spans in each of eight independently selected cores, allowing disagreement between the three fits. All books keep their previous split. No discard for a reference that is missing or that cannot fit.

Preserve prior readers as baselines, including the stronger directed and sensitivity alternatives that beat the previous experiments. Include direct generation likelihood and a direct same-input independent decoder. Freeze the complete comparison and selection rule before inspecting development grades. The numerical test below is about finding the supporting evidence for a fixed question. Separately address a reader's ability to answer that question.
