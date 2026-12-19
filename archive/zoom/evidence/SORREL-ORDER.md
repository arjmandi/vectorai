# Can we guarantee a better probability and still lose answers?

**Yes.** On the 7,830 original validations, the exact repair improved combined squared loss on 6,797 requests and worsened none. The other 1,033 were unchanged to $10^{-12}$. But selecting one proposal by its probability of containing a human answer gave 44 gains and 70 losses. The mathematical guarantee concerns the probabilities jointly. It cannot certify which passage should be on screen.

[Plan](../SORREL-ORDER.md) · [Proof and counterexample](../THEORY.md#968-a-source-probability-repair-that-helps-every-compatible-label-vector) · [Earlier opportunity limits](SORREL-LIMITS.md)

## Guaranteed and observed savings

A correct proposed span implies that a complete short human answer is present in those words, which implies that it is also present in the enclosing neural input. The three estimates can disagree. For each crop project the forecasts onto those order constraints by pooling reversed pairs and solving one scalar equation. The closed form and a separate bracketing solution must agree to $2\times10^{-13}$. No answer label can enter the repair.

For each page average squared probability errors across all 122,241 crop positions and both events per proposal (807,572 proposals across the panel), using only that page's entries. Then average the 7,830 page means. Smaller loss is better. One unit in this table is one millionth of mean squared error.

| Prediction | Loss in millionths | Better pages | Worse pages |
|---|---:|---:|---:|
| Unchanged mean of two fits | 11,736.7 | 0 | 0 |
| Lower children to their upper bound | 11,814.4 | 5,685 | 1,115 |
| Raise parents to their lower bound | 11,676.0 | 1,241 | 5,559 |
| Pool only the two proposal forecasts | 11,725.4 | 5,933 | 0 |
| One simultaneous diffusion step | 11,725.7 | 6,797 | 0 |
| Exact within-crop projection | 11,716.8 | 6,797 | 0 |

The exact projection saved 19.95 [18.32, 21.66] millionths per page over the uncorrected estimate. Pooling individual events instead gave 19.27 [17.74, 20.84] millionths. In unnormalized squared error the observed savings were 33.48 versus a proved lower bound of 26.07. Every compatible labeling obeys this bound. The numerical guarantee applies to the combined score. The individual exact-match probability component worsened by 24.21 [17.54, 31.11] millionths.

Raising parents was better on average by 40.79 [30.90, 50.89] millionths against the projection, reselecting the best rival in every draw. It also worsened 5,559 pages. The difference matters under distribution change. Outside the earlier MRQA work, raising parents raised loss from 665.50 to 708.23 millionths. Exact projection reduced it to 658.12. This subgroup contains few positive answers. The test is exploratory.

## What happened to actual choices?

Take the largest of each event's forecasts and evaluate the corresponding event on the original words. Do not select a threshold. A page with no acceptable literal answer cannot earn a positive hit. Rates use every question and 10,000 paired normalized-title draws.

| Selected event | Changes | Gains | Losses | Change in points [95%] |
|---|---:|---:|---:|---:|
| Crop contains the answer | 172 | 21 | 26 | −0.064 [−0.231, 0.114] |
| Proposal is exact | 365 | 29 | 25 | +0.051 [−0.128, 0.242] |
| Proposal contains a complete answer | 1,500 | 44 | 70 | −0.332 [−0.595, −0.064] |

These rankings fix neither the displayed word count nor abstentions. The next comparison needs the value of the **whole selected set of words**. The result does not justify using projection to override a decision.

[All metrics](../results/sorrel_original_eval_order_summary.csv) · [Paired uncertainty and simultaneous checks](../results/sorrel_original_eval_order_paired.csv) · [Anonymous title counts](../results/sorrel_original_eval_order.npz) · [Selection](../results/sorrel_original_val_order_summary.csv)
