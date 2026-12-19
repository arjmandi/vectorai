# Can observations at other positions help?

The [first relation failure](relation-pilot.md) had both ambiguous measurements and an ordering problem. The [new law](relation_law.py) adds content-sensitive attention across the ordered positions. Use the same paid observations as before for a first causal check. This study concerns contextual embeddings. The shared prediction model estimates plausible neighbors. It learns no approximation to a differential equation solver.

## Shared prior

[Training split](relation-news.json) · [Fit](relation_fit.py) · [Model](relation_attention.py) · [Learning curve and hash](relation-attention.json)

Whiten the first 96 principal coordinates of the public, centered, unit-length lexical vectors. Let $e_{ia}$ be the resulting vector of public alternative $a$ in paid region $g_i$ and $c_i$ their uniform mean. Train one four-head attention layer on the first 229,376 of 262,144 NewsQA positions, in 128-position windows. The last 32,768 positions select a checkpoint. These are contiguous parts of the same stream and can include parts of the same article. This is calibration only. Use stochastic gradient updates of a conditional prediction loss without any downstream question labels or any numerical trajectory.

To score a direction, omit its own key and value. During training use an independent alternative averaged with $c_i$ as query input, and replace 15% of neighbors with random alternatives in their own regions. At validation use $c_i$ itself and clean neighbors. Combine the log training frequency with the inner product between the predicted vector and each candidate. The region-conditional frequency model alone chose 9,159/32,768. Context gave 16,419 and reduced mean negative log mass from 2.646 to 1.877 nats. The 46,344-parameter fit ran for 10 epochs in 35.2 seconds with 913,735,680 B peak process memory. The shared file costs 691,426 B including the projection and counts. Deployment uses the estimated states at all sites, including the query. A gain under clean neighbors need not survive this change.

## Equation

Within a fixed packet let $\ell_{ia}$ be the observed sign log likelihood and $\pi_{ia}$ the normalized frequency of alternative $a$, smoothed by half a count and raised to power 0.75. Use a probability vector $q_i$ over valid alternatives, and write $x_i=\sum_a q_{ia}e_{ia}$. Start at $q_i(0)=\operatorname{softmax}_a(\ell_{ia}+\log\pi_{ia})$. Every derivative evaluation recomputes all queries, keys and values. For head $h$ with 16 channels, write

$$
A^h_{ij}=\operatorname{softmax}_{j\ne i}\left(
\frac{\langle Q_h[x_i,c_i],K_hx_j\rangle}{4}
 + b^h_{\operatorname{clip}(j-i,-12,12)}
 - d_h\log(1+|j-i|)\right).
$$

All other positions participate, including those outside the encoder's 128-piece windows. Apply a shared linear map plus a bounded tanh branch to the concatenated $\sum_{j\ne i} A^h_{ij}V_hx_j$. Call its result, divided by $\sqrt{96}$, $m_i(q)$. The update is

$$
\dot q_{ia}=
\operatorname{softmax}_a\left(
\ell_{ia}
+\log\left(4\pi_{ia}+\sum_{j\ne i,\ g_j=g_i}q_{ja}\right)
+0.7\,e_{ia}^{\mathsf T}m_i(q)
\right)-q_{ia}.
$$

Finite depth is three. The second term uses leave-one-out counts. This differs from the edge-specific cavity messages of the [earlier recurrence system](turn.md). On the simplex every logarithm has a positive lower bound. The right side is smooth on a neighborhood, with bounded derivatives on the compact product of simplices. Positive forcing and the integrating factor give $q_i(t)=e^{-t}q_i(0)+\int_0^t e^{s-t}p_i(s)\,ds$ for probability-valued forcing $p_i$. This preserves the simplex and gives global existence and uniqueness in forward time. The implementation floors roundoff outside this domain. Invalid slots are omitted.

The evolving continuous representative is a linear mixture of public vectors. In particular with the original 768-channel lexical vectors $v_{ia}$, $u_i=\sum_a q_{ia}v_{ia}$ obeys $\dot u_i=-u_i+\sum_a p_{ia}v_{ia}$. At the endpoint either use this mixture or take the highest-mass vector, then apply the same three contextual blocks to obtain $\widehat H$. All policies pay this lift. The hard map is discontinuous at ties and is outside the ODE. Uniqueness concerns the continuous solution, with no promise of reconstruction fidelity or necessity of integration.

## Reciprocal derivative and accuracy

[Audit](relation-audit.json) · [Code](relation_audit.py). Probe near the initial state by mixing in 2% uniform mass. At site 66 use the normalized contrast of its two leading slots. Choose the most sensitive different-region site by the gradient of that contrast, projecting onto each simplex tangent plane. This picks site 65. In those two unit directions the reciprocal derivatives were 1.52995 and about −0.00000000155 at both perturbation sizes $10^{-5}$ and $10^{-6}$. The first became zero with content attention disabled. An asymmetric restriction to tangent space rules out a Euclidean gradient at this input, subject to numerical accuracy. The choice of directions is diagnostic. The magnitude cannot be interpreted as typical.

With one classical RK4 step the minimum component was −0.870, so this setting is invalid. With two steps two winners differed from a 64-step double-precision reference. Four single-precision steps had relative probability error 0.000385 and zero winner changes among 1,275 sites. Eight steps gave 0.0000527 and zero changes. This checks forward error on one record, with no Gate 2 conclusion.

## The same paid observations

[Fixed-packet experiment](relation-probe.json) · [Code](relation_probe.py). Use the 2,048-byte recurrence packet of one development collection. Hold the sign planes, measurements and assignments fixed. These counts concern the first choice at each site before the final contextual lift. They do not measure verified answers or independently fitted performance.

| Method | Correct of 1,275 | Mean negative log mass | Corrected / spoiled vs recurrence |
|---|---:|---:|---:|
| Recurrence | 1,219 | 0.1561 | 0 / 0 |
| New prior alone | 1,205 | 0.1701 | 13 / 27 |
| Attention from region centers | 1,216 | 0.1601 | 24 / 27 |
| Counts only | 1,220 | 0.1431 | 8 / 7 |
| Attention only | 1,220 | 0.1356 | 21 / 20 |
| One update | 1,228 | 0.1171 | 18 / 9 |
| Frozen forcing | 1,227 | 0.1167 | 17 / 9 |
| Four direct updates | 1,234 | 0.1179 | 23 / 8 |
| Eight fractional updates | 1,233 | 0.1141 | 22 / 8 |
| Sixteen fractional updates | 1,233 | 0.1132 | 22 / 8 |
| Evolving field | 1,233 | 0.1125 | 22 / 8 |

The joint model helps, but four direct updates still get one more position right. At the publisher name the field lifts “ough” from third to second. It still produces “Hodder & Starrton”. Raising the context weight to 1.5 restores this particular answer while dropping total correct positions back to 1,219. The strongest setting for that example is a poor general choice. Follow up by measuring the cost of the missing distinctions and refitting each policy independently.
