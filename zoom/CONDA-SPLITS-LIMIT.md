# Can averaging the five files explain a large score difference?

[Comparison](CONDA-SPLITS.md) · [Evaluation definition in the paper](https://aclanthology.org/2026.findings-acl.578.pdf#page=5)

Before opening any predictions against split identifiers we verified the public inputs. There are 1,441 to 1,454 rows in each file. Their disjoint union is the entire 7,240-item set, with the same labels and all shared fields. Each contains 140 unique sources. We have already seen the full-set scores. This is a retrospective sensitivity calculation, not an independent transfer panel.

## Finite upper bound

Suppose the $i$th file contains $n_i>0$ complete scored units, the total is $n$, no units cross files, and the same rule yields a rate $r_i\in[0,1]$ in each file. Write $w_i=n_i/n$. Then

$$
\left|\frac{1}{5}\sum_i r_i-\sum_i w_i r_i\right|\le \frac{1}{2}\sum_i |1/5-w_i|.
$$

The coefficients of $r_i$ sum to zero. Set the rates of every positive coefficient to one and all negative ones to zero to attain the maximum. Reversing those choices attains its negative. An all-right or all-wrong decision in a file also attains these rates for every integer denominator. This bound applies separately to every method. If an oracle may choose a **single** method for a complete score, the difference between maxima also obeys the bound, by applying the inequality once to each winner. Selecting a different winner per file is a different experiment.

Test the formula on individual accuracy, available groups, complete quartets and each original-edit pair. Use exact rational counts and require the bound to cover every paired change from pooling to equal file weights. Report the two primary readers, and as a diagnostic recompute the highest individual result among the earlier 3,057 controls under both conventions. Keep the same rule on every file within a comparison. Never apply the bound to a change in group definitions, a different model across files, a different training or demonstration policy, missing predictions, or mismatched scoring rules. Even with identical inputs, no statistical comparison with another study's reader is possible here without its paired outputs.
