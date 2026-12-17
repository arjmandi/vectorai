# Can training on differences between complete reading paths improve the words?

[Numerical objective](HICKORY.md) · [Derivation](THEORY.md#858-an-error-that-cannot-change-a-choice-of-excerpts) · [Earlier views](evidence/SUBVIEW.md)

Use the identical fixed candidate graph for each paper. The rules below precede fitting the new models. The results of earlier methods on these panels are already known.

### Nine fitted forecasts

The three distributions are uniform on legal paths, the same law after **16** determinant updates, and a law tilted by the sum of the three standardized, clipped word priorities. Use the existing priority in column zero, standardize within level and article, clip to $[-3,3]$ and use a coefficient of 0.8. The design fit is primary. Compute those weights on training graphs alone.

Each distribution supplies three objectives. Denote by $e_j$ the error in coordinate $j$ and by $p_j$ the marginal probability of choosing it. For each paper let $A,B,C$ be the vertices reached at the three levels. Each objective below is multiplied by the same positive constant for training.

| Loss | Twice the error | Consequence |
|---|---|---|
| Joint | $\operatorname{Var}(e_A+e_B+e_C)$ | Mistakes can cancel if they affect the same paths |
| Independent | $\operatorname{Var}(e_A)+\operatorname{Var}(e_B)+\operatorname{Var}(e_C)$ | The same marginal weights enter, without correlations between levels |
| Regression | $E[e_A^2+e_B^2+e_C^2]$ | A uniform shift at one level costs error too |

We use an exact first derivative with a common **upper bound** on the curvature, $3\operatorname{diag}(p)$, for the tree fit. This makes the split search comparable. Unreachable candidates have weight zero. Each paper contributes total marginal weight three, regardless of how many compatible paths it has. Predictions are vertex scores. Their sum is optimized over legal paths by two maximizations through the middle level.

For example, write $L_{ab}=P(A=a,B=b)$, $R_{bc}=P(B=b,C=c)$, $\alpha_b=E[e_A\mid B=b]$ and $\gamma_b=E[e_C\mid B=b]$. The mean path error is $\bar e$. The middle gradient is $p_b(e_b+\alpha_b+\gamma_b-\bar e)$. The first gradient is $p_a(e_a-\bar e)+\sum_b L_{ab}(e_b+\gamma_b)$. The third follows by reversal. This uses conditional independence of the endpoints given the middle. It requires two sparse products in each direction and no enumeration of triples.

Use a shared model over all three levels with one numeric level feature, the 234 earlier source descriptors, differences and standardized scores relative to the other candidates, and information about eligible neighbors and their word scores under the uniform path law. Every model sees the same inputs. Use deterministic LightGBM regression trees with at most 31 leaves, a depth limit of eight and 384 steps, checking the prefixes at 96, 192 and 384. The learning rate is 0.18 with the stated curvature bound. Use one seed. The experiment controls the loss. It does not isolate a particular neural architecture.

### Policy selection and comparisons

For each forecast and length compare the five earlier relative priorities for the three levels. Either use that forecast alone or combine it with the direct or projected predictor at old-predictor shares of 25%, 50% and 75%. This gives 315 choices per loss over the three distributions. Select by mean of the three mean ROUGE-L scores on the 384 selector papers, breaking ties in grid order.

The primary is the winner among the **105 joint choices with 16 determinant updates**. Give each independent and regression competitor all 315 choices. Include the old frozen direct, projected and interval readers as the other three comparisons specified in the [plan](HICKORY.md). Separately include the old matched interval control, the best unrestricted joint fit and the forecast restricted to a single unblended predictor. To isolate changes in mechanism keep the primary settings and replace just its objective or just its distribution. Also allow the primary forecast to choose each level independently as a diagnostic and report how many words disappear. All reference scores used to fit and select are separate from the three evaluation panels.

Store indicators and selected indices, identities, audit quantities and model fingerprints. Manuscripts, reference texts, the fitted trees and independent text embeddings remain local. Verify cross-panel identities and all earlier published scores used as controls. Check the source spans against each article, the nesting rule, all budgets and the protection of marked language on every selected view. The auxiliary independent encoder measures similarity to references. Neither it nor ordered word overlap measures truthful paraphrasing or scientific validity.
