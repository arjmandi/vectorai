# Does observing a derivative buy more than the equivalent extra outputs?

[Question and held-out books](RAYS.md) · [Earlier selection](TANGENTS-FIT.md)

**15 December, before training.** The previous question scores and effects are known. The original book inputs for this trial are being projected. Do not select or change any reader after examining the new evaluation queries. The pilot runs on the first head of the first new source and uses the training and selection probes only. It is included in the final accounting. Expose numerical failures and any changes of implementation.

## Equal storage and declared differences in work

Make two partitions of each source, using the earlier balanced principal-axis splits. At 128 entries per head store keys, biases and values in binary32. At 256 store them in binary16. In both cases each head has 33,280 bytes. All stored heads have 32 key and 32 value coordinates. Every individual 12-head reader has a fixed format. If the best direct comparison needs a different width in different heads, allow it a two-byte format mask and report it. One shared program interprets the structure. Original K, V are binary16.

Permute the positions of *The Call of the Wild* with NumPy generator seed 55543 and take prefixes without replacement as below. All rows start from the same first 1,024 directions. On the first 512 positions of an independent permutation of *Through the Looking-Glass* with seed 55544, select by the equal average of the two previous losses at strengths 1 and 2, using rounded coefficients. Each loss is the sum of squared response errors divided by the total squared response energy at that strength plus 0.05 times the mean squared log mass error. Use lexicographic ties by candidate name. Record both components. The same withheld probes are available for selecting each competitor.

| Family | Distinct fitting directions | Strengths | Observed teacher outputs per direction |
|---|---:|---|---:|
| Center | 1,024 | 1 and 1.5 | 2 |
| Center derivative | 1,024 | 1 and 1.5 | 4 |
| Endpoints | 1,024 | 1 and 2 | 2 |
| Endpoint derivative | 1,024 | 1 and 2 | 4 |
| Four strengths | 1,024 | 0.75, 1, 1.5 and 2 | 4 |
| Close pairs | 1,024 | 1 ± 1/16 and 1.5 ± 1/16 | 4 |
| More directions | 2,048 | 1 and 2 | 2 |
| Ordinary only | 4,096 | 1 | 1 |

A response and its derivative each require multiplying one probability or derivative row into the 32 columns of original values. Log mass and its slope are corresponding scalars. At the high allowance every arm uses 4,096 vector products. This count excludes calculating logits, softmax and other arithmetic. Report the latter separately. In a combined search cache overlapping teacher responses and reuse logits across strengths. Calibration and anchor construction are extra costs. Models using only output labels do not receive derivatives. Every fitted model may inspect the original keys and values during compilation.

## What changes during learning?

Use the same centered and whitened key initialization as before. Initialize values by residual ridge 0.001 from that family's actual output observations alone. Take the two learners from [the earlier trial](src/tangent_learn.py), with a longer common schedule of 512 updates, batch size 128, seed 7153 plus head number and cosine learning rate 0.02 to 0.002. Save steps 128 and 512. The derivative arms alone add the previous derivative loss with weight 0.125. A direct arm can see twice as many distinct query-strength pairs in its 65,536 sampled rows. Derivative labels and the additional backward pass have real costs.

From either saved step include the current parameters and four output-only fits of values toward those parameters with relative ridge $10^{-6},10^{-4},10^{-2},1$. Keep the keys and biases fixed for the latter. For a replication at fixed inputs also select the best output refit from the final step of each family. For the direct families include the frozen, original partition and the same output-only ridge grid on its population-weighted means. The direct competitor can select from all direct families and both widths separately for every head of each book. No derivative-derived key or value is eligible. The primary field can choose either derivative family at 256 entries. Retain the 128-entry derivative winner separately. At test time a chosen reader receives only the declared memory and a query vector. There is no request-specific fitting or reading of the original source.

## What will decide the result?

Use the four paired comparisons and the two numerical thresholds in [the plan](RAYS.md). Compare both the central-strength and endpoint variant with a direct counterpart at the same width and training step. These follow-ups isolate the derivative labels while allowing the final values to be estimated from the same type of observation. For the strongest direct option report which choices were made. A gain against a narrow subset that disappears against the complete direct comparison is a scientific finding about training. It does not show a deployment advantage.

For the secondary book-origin test also compute cosine similarity on word TF-IDF over the four documents and over paragraphs, taking the maximum per title for the latter. Use the same paragraph pool for the direct mean-hidden comparison. Direct lexical and hidden readers see the same questions but have their own storage and encoding costs. Include a direct BM25 over paragraphs. The question panels are small, so no change in routing quality will be presented as a general ranking win.
