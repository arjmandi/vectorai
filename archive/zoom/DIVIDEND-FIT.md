# Can one cheap quotation tell us whether to buy a fuller reading?

[Earlier rule](evidence/RESCUE.md) · [Learned path equation](FEATHER.md) · [Cost of the first decision](evidence/LEVER.md)

This is the fit plan for a new opening decision. Keep **all later search and return rules** in the previous comparison available. Keep the 5,508 fixed alternatives and add every new zero-read option. Test whether a better short answer, a better address for it or a better estimate of the value of replacing it is responsible for a saving. Costs for the additional predictions have to be reported separately. An archived full paragraph evaluation is the accounting unit for this test.

## A conditional decision

Use the earlier combined estimate of which of the eight passages is the correct source. In log odds give the estimator that sees the original locator weight 0.75. Its independent counterpart gets 0.25. Normalize the resulting probabilities $p_i$ by their sum only if it exceeds one. Any remaining mass represents a missing correct source. Compare two locations $j$ for the inexpensive quotation, the largest $p_j$ and the earlier locator's choice. Do not select among several new cheap quotations for a given decision. The new reader can look only at the stipulated address. Its precomputed values at the seven other addresses must be hidden.

At that address compare the original model and the two paired replacements, equilibrium and one update. Let $A$ be the resulting word F1 and $B$ the full reader's word F1 at that address. On tuning rows with a correct source, fit separate estimates
$$
s=E[1-A\mid X],\quad g=E[(B-A)_+\mid X],\quad h=E[(A-B)_+\mid X].
$$
The information $X$ includes the inexpensive quote's positions, uncertainty, extent of agreement with the old locator, inexpensive retrieval features, word matches and question characteristics. It excludes any scores of the reader that would need to be purchased. Use all eligible positive addresses in the 9,792 tuning rows for $s$. Use those in the preexisting 3,072-row paid subset for $g$ and $h$. Keep the original three-model comparison balanced. Use the same small tree estimator as for previous shortfall fits with 192 rounds, depth five and cross-entropy on fractional labels. Publish fit size and reload checks. These are separate regressions. Independent estimates may not satisfy every population inequality.

At inference compare $s$, $g$, $\max(0,g-h)$ and a compromise, $\tfrac12(g+\max(0,g-h))$. Charge for training and compare their calibration against the three corresponding labels on the separate 3,072-question design set. Include a reference that uses only the old locator without the new learned quotation. For rank premiums $w_i$ the opening score is
$$
R=\sum_{i\ne j}p_iw_i+p_jw_j r.
$$
For $r=s$ and perfectly calibrated conditional means this upper-bounds possible improvement on a **correct-source-weighted** reward. Counting full credit on every alternative can overestimate the gain. For $r=g$ the local term reflects replacing the quotation by the full quotation at the same address only if it helps. The signed difference measures unconditional replacement at that address. Neither predicts what an imperfect multi-passage continuation actually achieves. Test them as decisions under price constraints.

The threshold rule is strict. If the first sum already exceeds the price, the new quotation can be skipped entirely. When the rule purchases anything it will return an inspected quotation. At zero purchases it must return the actual inexpensive quote at the designated address. Count the necessary extra invocations and report the offline cost of capturing all possibilities separately.

## Separation

Freeze every FEATHER forecast before fitting, use the same one-address observations for training and serving, and verify article and question identities. The fitting routine may read only tuning answers. Use design data later for selecting a fixed price policy, then save an acquisition trace before consulting assessment keys in this experiment. Prior studies already used these assessment samples. The comparison is exploratory under reuse. A change in the cost of initial evidence, end-to-end speed or actual reliability on unseen material needs its own test.
