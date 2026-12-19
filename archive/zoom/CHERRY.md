# Can we select the expensive calls after reading just one compact passage?

[Counted result](evidence/PANSY.md) · [Stress test](evidence/SUNDEW.md) · [Earlier reader](evidence/MANGO.md)

At the selected PANSY operating point the compact models both read all eight candidates. Only the single leading address can supply the unpaid answer. This is a material obstacle to a cheap service. The address itself is known before running either compact reader, from the blend of two source estimates. Can we remove seven compact calls per model without changing the address or the answer menu? Test first whether predictions at the other locations are needed to price the first purchase. The larger reader still pays for every examined location. Retrieval, source evidence on all eight and the single compact proposal cannot be ignored.

[Know Before You Fetch](https://arxiv.org/abs/2606.29959) makes the best fixed mixture at a given mean a strong comparison. [When Is Additional Retrieval Worthwhile?](https://arxiv.org/abs/2610.37358) evaluates routing using features available before an optional stage. [Retrieving Support to Rank Answers](https://aclanthology.org/2025.emnlp-main.1778/) examines support for candidate answers beyond relevance to the question. Our service selects the candidate first and estimates the reliability of its words separately. These papers evaluate other workloads and units of work.

## Freeze the observations

Use the PANSY ordinary estimate of current word F1 given a correct source. Leave the calibrated bids blinded to all purchases. Keep the 75% blend, first address, original large reader, later acquisition rules, compact product reply and return rule 914 exactly. Fix the opening price to 1.5 times missing F1 with floor 1e−12 before scaling. We have no additional terminal or source ordering to offer to the 131,316 fixed competitors.

Fit the same standardized fractional logistic model on the first 48 articles with the same six article folds and ridge coefficient. Use its frozen coefficients on the second 48. Carry the original 87 features as a numerical positive control and require reproduction of the old ranking. The primary 80 features remove the cross-source word comparison and all six statistics of other candidates' compact scores. Rebuild them directly from a **single** compact address. The two independent search estimates and their blend still cover all eight locations. Alter private compact estimates away from the chosen address and require no change. Record compact candidate and token counts using actual lengths, even where an input contains repeated words.

Include progressively smaller opening computations. Use the same feature indices as PANSY, zero-based with end points excluded.

| Name | Columns | Observation |
|---|---|---|
| full | 0–86 inclusive | Earlier reference with eight compact calls per model |
| local | [0,16), [17,81) | All single-address features |
| positions | [0,7), [17,81) | Keep only local positional disagreement |
| numeric | [17,81) | Drop risk and all disagreement measures |
| product | [17,29), [41,47), [59,80) | Compute the product answer and its six probabilities and utilities only |
| address | [17,27), [59,80) | No compact values needed before the decision |
| locator | [17,27) | No compact values or additional source probabilities after choosing the address |
| original | no fit | Price missing overlap directly from the product answer |

Where possible evaluate the compact proposal after allocation. If the leading address is already among the paid replies, the fixed return rule cannot prefer an unobserved compact alternative over the paid response at that address. Prove this statement including the tie rule and normalized-empty case before using it. Where it does not apply use the conservative full cost. For the other methods charge the single proposal even when that question subsequently receives a paid answer.

## Evaluation

Use 1,535 calls per queue as primary, retain 1,472, 1,504, 1,664, 1,775 and the exploratory smaller 960 and 1,280. No transfer search for a new price. Fix both queues’ opening bids before grading. Recover the exact PANSY policy at its original allowances. Compare answer, source and both hard groups, the positive gain against reselected equal-work mixtures and the joint quality and cost events on the identical 10,000 article draws used by SUNDEW. Also measure changes in purchased and returned locations, and the change in normalized answer overlap. A count of avoided compact calls is not a timing gain. Rerunning the online service must pay for numerical inference, allocation, verification and delivering visible text. This is a follow-up on known queues.
