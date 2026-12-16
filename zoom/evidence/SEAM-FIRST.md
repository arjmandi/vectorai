# Can we anticipate how much readers will rely on their new words?

**Fitting a whole range of mixtures improved the matching mathematical loss and slightly worsened actual first-layer predictions.** The model gave its new words 44.62% of the attention on average. Our assumed average of 50% was close, but knowing a mean share is insufficient to identify what the new words will say.

[Plan](../SEAM-FIRST.md) · [Proof](../THEORY.md#582-fit-against-a-continuum-of-future-questions-with-one-value-solve) · [Head results](../results/seam_first.csv) · [Pooled results](../results/seam_first_pool.csv) · [Reproduce](../REPRODUCE.md#fp-change-how-first-layer-values-compete-with-the-incoming-request)

## Change the values alone

All seven approaches kept exactly the same 216 keys per head and the same log weights in the first layer of the [physical model](ORBIT.md). All used the story's own query content rotated to future positions. We left the sixteen leading and eight trailing entries intact. We varied the training target for the remaining value vectors. At serving time the attention calculation has the same size in all seven cases. We tested on the same 25,344 measured vectors from 66 real questions on four training stories. The new words include the question and its choices through each queried position. Nothing after that position was visible.

| What the fit assumes | Real continuation | Story alone | Mean integrated loss × 1,000 |
|---|---:|---:|---:|
| Original fit on the interior | 8.037% | **28.359%** | 1.8520 |
| Fit on the story, including its fixed edges | **7.997%** | 28.433% | 1.8538 |
| Uniform share, story mean | 8.249% | 29.199% | **1.8464** |
| Uniform share, zero mean | 8.487% | 29.526% | 1.8608 |
| Half of attention goes to new words | 9.062% | 30.017% | 1.8507 |
| Four equally spaced midpoints | 8.334% | 29.436% | 1.8480 |
| Project the robust per-query targets | 10.163% | 34.559% | 1.9433 |

The first two columns are relative vector errors. In the first the actual question tokens are added to both memories. In the second the same query reads only the stored prefix. Each column has a different reference norm. The last column is mean squared error under a hypothetical uniform split with outside values distributed as story values. Lower is better in every column. The share assigned to the new words differed by 3.58 percentage points in mean absolute value between the original and compact readers. The seven compact readers have identical shares by construction.

## What failed to transfer

The exact integral improved the artificial loss relative to fitting the story alone on 24 of 32 head and story pairs. On actual continuations it won only 12 and lost on **every story** after pooling heads. It beat using four discrete samples on 28 pairs. Computing the integral itself is tractable. Selecting the right distribution of unseen words is still a problem.

The robust method first chose one ideal vector per probe using a ball containing all observed story values. Then it projected those directions onto one shared set of values. The proof about unconstrained individual probes does not survive this projection automatically. Neither the radius nor the center is guaranteed to transfer to the new words. These numbers concern the first layer and have no direct interpretation as answer accuracy.

The GPU result for the original fit passed an independent implementation check. This comparison exposed a [device precision problem](ANGLES.md) in the earlier CPU baseline. All entries in this table use one common GPU run.
