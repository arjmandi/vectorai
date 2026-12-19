# Does the learned count help on the same endpoint field?

[Proposal](TALLY.md) · [Optimization](TALLY-LEARN.md) · [Original MiniLM comparison](evidence/ENUMERATION.md)

The input and CPU arithmetic checks are complete. No training or GPU test of this reader has run yet. The public validation set was used in earlier experiments with other readers. We have no private test key. Treat the results as an exploratory comparison with the following decisions fixed before fitting.

## An actual comparison of representations

Use count-conditioned **normalized name** membership, including first-hit probabilities for repeated appearances. At endpoint temperature $T$ and opening fee $f$, use $(s_i-f)/T,t_i/T$. Compute the resulting four log partitions $z_c$. Combine them with count logits $h_c$ by

$$
 \log \pi_c=\mathrm{constant}+(1-\lambda)z_c+\lambda h_c/H+1\{c=0\}\log m.
$$

Infeasible classes have probability zero. Here $m$ adjusts the empty class, $H$ is the count head temperature, and $\lambda$ describes trust in the separate count forecast. A value of zero is the ordinary interval model with a possible change in the weight of the empty path. A value of one uses the head alone to predict how many intervals there are. Every method still uses the interval law to locate the answers. Preserve the same exact wording and source positions at each display level. Retain the premise that an empty reply takes one slot. Pay for distinct normalized names only once each.

## Controls and selection

* Search the same endpoint temperatures 1, 0.75, 1.5, fees 0, −1, 1, null multipliers 1, 0.5, 2, 0.25, 4 and 13 central prices from 0.15 to 0.75 by 0.05 as in [the earlier study](ENUMERATION-PRICE.md). Minimum supported display price is 0.025. For positive trust use 0.25, 0.50, 0.75 and 1 and head temperatures 1, 0.75, 1.5. For zero trust keep $H=1$. Enumerate the best whole-path control on the same 625 fee and empty-bonus settings as before.
* Choose on the 1,574 training-reserve questions only. Maximize the released normalized exact micro F1, then the number of entirely correct sets. Prefer the earlier epoch, the smallest absolute log departure from unit temperature, smallest absolute opening fee, smallest absolute log departure from unit null multiplier and charge closest to 0.35. Next prefer unit head temperature, then smaller trust. Resolve remaining ties by fixed grid order. The path control prefers smaller absolute penalty then smaller absolute empty bonus.
* At depth twelve the primary count model must have **positive trust**. Its selection fixes a single shared epoch. Choose the same rule separately at depths four and eight within that epoch. For each depth record a zero-trust control and a head-only control selected on their own grids within the same epoch. The exact ablation removes count trust with all other decisions unchanged. Record zero-trust, head-only and whole-path alternatives also selected freely across epochs for the final layer. No head, tariff or epoch may change after observing validation responses. Hold aside all reserve source labels during neural optimization.
* The count model has more calibration choices. The direct rule and the exact ablation use the **same learned encoder and endpoints**, so even the ablation benefited from count supervision in the shared network. The experiment isolates the use of count logits at inference. A causal loss ablation would require another fit.
* For every membership decision make a short view at the chosen charge plus 0.125 and a long one at the charge minus 0.125. The path control changes its penalty by one. Do not repair nonnested path outputs. Record changes in addresses, added hits, omitted names, exact and partial F1 and correct sets. A count-aware model cannot use gold counts during selection of a reply.

## Evaluation

Lock the epoch and all settings, then run all three exits without the public references. Record numerical outputs and addresses in local files and publish their digests before comparison with the reference names. Reproduce the official scorer on the main output and compare at least one independently implemented decision calculation on every depth. Preserve the full 1,959 requests, the 653 multiple-answer subset, and the 1,691 requests whose passage does not occur in the expanded training split. Report empty, single and unseen multiple-answer groups separately. Check the original MiniLM and released SpanQualifier output identities. The latter may have seen the evaluation material. It has a different tokenizer, truncation policy and supervision.

Ten primary paired comparisons of central exact F1 each use 10,000 resamples of source passages with all their questions, seed 58137. Give both pointwise and Bonferroni-adjusted intervals. The primary at depth twelve is compared with the following.

1. At the same epoch, the exact ablation, independently calibrated zero-trust and head-only decisions.
2. With epoch free, zero trust and the best whole legal path.
3. The earlier MiniLM endpoint and published SpanQualifier decisions on the expanded release.
4. The calibrated same-epoch zero-trust decision, MiniLM and SpanQualifier on the multiple-answer subset.

Report the classifier, the induced interval count probabilities and their chosen combination using log loss and classification accuracy on **numbers of labeled intervals**, capped at three. Report the probability of zero answers separately. Test early stopping under an additional frozen routing protocol. An early answer is only eligible for its own three display levels. Switching depth after the first display requires a separate retention rule.
