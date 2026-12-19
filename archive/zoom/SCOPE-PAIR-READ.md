# Can we isolate the contribution of the passage that changed?

[Diagnostic](SCOPE-PAIR.md) · [Encoded material](results/scope_pair_encoding.csv) · [Title rule](TITLE-PAIR.md)

The two ungraded editions have 104,822 and 104,688 positions. The 1,568 questions and three fixed completions per question have 185,984 positions. The plain question is the only one used to measure 32-dimensional response changes in all twelve heads. Keep the scalar log mass of every prompt, normalized by token count in the document (subtract log length) and averaged across query tokens and heads. Never mix the extra answer tokens into the plain response.

## Reference calculation

For a query row, divide the keys into the focal passage and the rest of the collection. For a set $S$, write $z_S$ for the log sum of exponential scores and $y_S$ for the weighted mean of the values. Then for disjoint $S,T$,

$$
 z_{S\cup T}=\log(\exp(z_S)+\exp(z_T)),\qquad
 y_{S\cup T}=\exp(z_S-z_{S\cup T})y_S+\exp(z_T-z_{S\cup T})y_T.
$$

These identities follow by splitting the numerator and denominator of the same weighted mean. No linearity assumption about a downstream reader is made.

Use two independent calculations for each original collection, one without any indication of which passage matters, the other by separating each query's indicated passage from all others. The latter is a diagnostic only, evaluated separately. Interchange the selected pieces in the split version, obtaining $A'$ (A with B's relevant passage) and $B'$ (B with A's). For each strength validate against literal replacement of the projection rows at fixed sample points. Keep the sizes of both original and adjusted collections when normalizing log mass. Check a maximum difference below $10^{-8}$ on reconstructed original responses and mass. Disclose all affected discrete decisions. Keep both sets of scores.

For the plain question the total response change is $D=Y_A-Y_B$. Compare the two local signals $L_A=Y_A-Y_{A'}$ and $L_B=Y_{B'}-Y_B$ to $D$, and use $L=(L_A+L_B)/2$ for the symmetric single-edit contrast. The local answer assignments use the same pairs $A,A'$ and $B',B$, giving the other contents of the book no opportunity to change. These controls receive privileged information at evaluation and cannot be deployed on the strength of the scores below.

## Compact calculation

Pass only two 256-row records to a compact solver, with the frozen query projection, strength, shared lookup table if required, and scalar document length. For gaps $d$, evaluate the archived unnormalized approximation $w(d)$ on the previous capped axis. Use normalized weights for the output and $s_{\max}+\log\sum_i w(d_i)-\log w(0)$ for log mass. This removes a scale factor common to all scores. Repeat with a different batch size. Check mass and output in double precision against the existing direct/table operation. Verify both whole sets of resulting answer scores. Original and changed source rows are never supplied to a compact call.

Retain paired sufficient statistics for all plain-question comparisons as well as mean scores for all prompts. Include the squared response energy, squared difference energy, squared absolute and difference errors, energies of predicted changes and individual inner products. Compare the symmetric localized change to the true overall change. Log mass errors for the plain question use the same token-level grouping. Compute all squared sums across heads and question positions before dividing. Direction agreement is per question. If a direction is exactly zero, count no strictly positive agreement and report ties. In assignment diagnostics credit half to a zero margin, and report how many calls lie within $10^{-10}$ of zero. Compare only the three stored answer columns. In a separate negative control give both proposed endings the score of the same plain question. The correct and crossed sums then coincide algebraically.

Run the seven frozen 256-row writers with no additional tuning. Use a single numerical thread and keep the full fit schedule including rejected fits in the cost. Report actual resource use by stage under concurrent work. No end-to-end inference price or independent title replication is claimed.
