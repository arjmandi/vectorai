# Can a field restore answer positions that received no final layer?

[Charged development reads](YEW.md) · [Reader](PINE.md) · [Information available before each read](MAPLE.md)

A teacher can point to any word. A short reader can lose its answer by removing either endpoint. Can we use its observations of the retained words to update **all** the positions, including those the large model did not process? We will record the raw scores at exactly the endpoints the shortened reader paid for, plus the no-answer position. This addition to the local observation log is made before the pilot. Preserve the earlier restricted answers unchanged. No policy receives full-reader scores for a candidate it did not buy.

## Observation model

Treat starts and ends separately. Let $r_i$ be a predicted probability from the small network, normalized on all actual passage positions. Let $S$ contain the positions reaching the last block and let $a_i$, $i\in S$, be the actual final scores there. Use temperature $T=0.8$, the temperature of the small model's training target. Replace zero probabilities by $10^{-20}$ before renormalizing. Set

$$
b_i=T\log r_i,\qquad
c=T\log \frac{\sum_{i\in S}\exp(a_i/T)}{\sum_{i\in S}r_i}.
$$

The simplest extension puts $a_i$ on observed words and $b_i+c$ on missing ones. It keeps both the observed raw scores and the original probability of falling inside the observed set. It can still promote an incorrect missing word. Compare against keeping just the paid words and using the original forecast alone.

## A differential correction

Center each paid residual at $u_i=a_i-b_i-c$. Clamp it there. On the other positions solve
$$
\dot u_i=\sum_{j:|j-i|=1}(u_j-u_i)-\lambda u_i,\qquad u_i(0)=0.
$$
Only neighbors in the same paragraph count. Solve to equilibrium on each interval and use $b_i+c+u_i$ for each missing word. Test no shrinkage, and $\lambda$ equal to $1/64,1/4,1$. Restore the previous total probability of the missing set by a single additive offset applied only to the new logits. Compare retaining that normalization with direct continuation. Keep the original no-answer scores in every reconstruction. Also include a constant offset chosen by the mean residual on the observed set and a zero-order nearest-observation rule.

[Length-Adaptive Transformer](https://arxiv.org/abs/2010.07003) restores hidden vectors for token-level decisions. [Attribution-Driven Adaptive Token Pruning](https://proceedings.neurips.cc/paper_files/paper/2025/hash/4b9d42d1105cd1e4fb64ab96a1f4b8b6-Abstract-Conference.html) uses attribution to select words. Our experiment tests extending **score differences** in a fixed trained network. The underlying forecasts and access to the observed logits are held constant. The comparisons do not run the authors' architectures.

## Test

For each policy, maximize the resulting start plus end over original intervals at most 30 tokens long. Keep the original passage positions throughout. Measure the accuracy of the best span relative to the teacher, the change in agreement when its endpoints were absent versus present, error in the restored probabilities and the actual human answer. For the latter, rank all eight candidates by the same prior plus 1.5 times the best answer score minus half the no-answer score inside this multiplier. No policy can consult the source of the human answer before selecting a paragraph. Count F1 and correct source for the full queue and F1 on the two hard groups defined in the previous timed study. Include the given-source F1 only on requests where the annotated source is among the eight. Use the same denominators for paired comparisons.

Use the initial *tune* queue to choose the heat correction with highest overall F1 for the quarter-budget heat reader. Compare it on *check* with the strongest nondifferential restoration chosen on *tune* and with the original restricted answer. Require a positive lower bound for both F1 differences on 10,000 paired article resamples. Evaluate at one eighth and one half and on the other allocation controls as diagnostics. A gain in agreement or a lower distribution error cannot replace these two comparisons. This is a development result on familiar articles. Timing the full delivery and testing new domains require other work.
