# Can the placement field improve a prediction?

[Loss](KAPOK-RESPONSE.md) · [Derivation](THEORY.md#1015-learning-a-distribution-from-every-possible-screen) · [Identical inputs](KAPOK-INPUTS.md) · [Feasibility](evidence/KAPOK-BANK.md)

Exploratory follow-up on familiar articles. Before any fits on this bank, fix the following comparison. The first question is whether a single address chosen with **no references at inference** can beat the strongest existing and newly trained alternatives at all widths. The second is whether the evidence is specific to the spatial loss after controlling for the 213 input measurements and the training budget.

## Fitting

Train on the original 2,615 pages only. From the one fitting annotation, mark the exact complete set of physical source positions in the bank. All unrepresented, missing or verdict outcomes have no marked proposal. There must be exactly 580 pages with one marked position each and no page with two. Check source identities and all 437,313 positions against the prior private blocks.

Use LightGBM, one numerical thread, seed 731927, 96 trees, learning rate 0.06, maximum 11 leaves and depth five, minimum 32 rows and 0.20 total curvature per leaf, leaf L2 penalty 2, maximum Newton step 2 before shrinkage, 63 bins, all rows and features, deterministic column-wise construction. Floor the individual supplied curvature at $10^{-8}$. Use every proposal. Keep snapshots at 24, 48, 72 and 96 trees. Compare two initialization conditions for each objective.

* `flat` starts at −6.4 for every logit.
* `evidence` starts from the maximum mean single-reader margin with weight 1/2, plus each of the two maximum list-reader margins with weight 1/4. Multiply this combined margin by 0.7, add 0.35 times the log odds of the highest context location estimate clipped to [0.000001, 0.999999], subtract 0.25, and clip to [−11, 5]. These are fixed constants. Retain the unmodified initialization as a direct control.

Compare the following objective families on the same features and initial scores. Treat an ordinary pairwise ranker as an additional control and keep its ranking objective distinct from the posterior models.

1. `binary` uses the independent Bernoulli loss at each address.
2. `rank` uses LambdaRank within each question with binary gains and truncation 30.
3. `page` uses only global categorical log loss with an explicit outside option.
4. `identity` adds half squared error on proposal indicators.
5. `windows` adds half squared error for all source-window witnesses.
6. `screens` adds only the integrated single-screen error to categorical loss.
7. `coarse` uses both window and screen terms at placement step 16.
8. **`complete` is the primary** and uses both terms with all screen starts.

All additions to the categorical loss have coefficient one. Keep the outside logit fixed at zero. For score comparisons use the same normalized categorical posterior, including the outside, for every learned ranking and separately measure the independent probabilities for `binary`. Compare the three component losses on single-annotation selection pages. A uniform-null test of the kernels, fit checks and exact retraining are required. No selection outcomes may trigger further updates.

## Selection and decision

For each family fix a single initialization and snapshot on the 887 selection pages. Maximize the sum of correctly addressed, physically feasible proposals over the three widths using one fixed proposal per question, then the total of correct proposals before width checks. Break ties by lower page log loss, then the earlier listed initialization and fewer trees. The highest logit wins, with ties going to the earliest physical tuple. Report all snapshots as diagnostics. Include **all** new non-spatial configurations among direct competitors. Keep all other alternatives as a second stricter comparison, including the coarse and screen-only ablations. Compare each matched initialization and tree count, in addition to the selected models. No tuning on evaluation labels.

Use all existing address and short-answer comparisons and all new direct choices. Include simple highest-margin, pooled margin, margin with location estimates, agreement, ranking and odds controls. Freeze the exact controls and emission rules before using any selection answers. Evaluate the same chosen address against its exact endpoints and legal display price at 48, 112 and 224 words. Report a secondary short-answer F1 after a threshold chosen only on the selection set. Also show how often the single selected tuple is a correct required list. Include both earlier overlap groups. Keep actual display findings separate from these diagnostics.

Reselect the strongest observed competitor in each of 10,000 normalized-title draws. Require the lower 95% limit to be positive separately at each width and the mean, and show simultaneous limits. The primary outcome is fixed. An improvement over earlier readers alone cannot be attributed to the loss. Protect the full denominators. Do not equate exact feasible answers with actual complete displays, semantic fidelity, or the cost of serving 10,000 requests.
