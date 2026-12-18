# Can we teach the answer reader the search decisions that lexical matching misses?

[Previous search](evidence/TAMARIND.md) · [Frozen source states](TAMARIND-READ.md) · [Service goals](GOALS-UPDATE.md)

**Exploratory follow-up.** The sixth-layer matrix recovered 9,029 correct addresses through rank eight among 9,498 questions. Word search alone recovered 93.28%. The older trained retriever reached 9,213. Instead of reconstructing every score independently, test a competitive loss with the original lexical ranking supplied during training. [DPR](https://aclanthology.org/2020.emnlp-main.550/) gives a contrastive retrieval reference. [CLEAR](https://arxiv.org/abs/2004.13969) already studies learning a dense complement to lexical matching. The novelty question here concerns the use of states from an answer reader shared with a subsequent reading step. This test covers only retrieval.

## What changes

Keep the same four fitting collections, all 37,273 questions, all 8,248 paragraphs and the same frozen vectors. For each training question compete against **every** paragraph of its own collection. On each side take the sixth-layer inverse-frequency summary, center the questions and paragraphs separately on fitting data and normalize every row. From the average of both training second moments construct a common inverse square root after adding 0.1 times the mean diagonal to each eigenvalue. Apply it to both sides and normalize again. As a representation control also use the concatenation of the separately centered and normalized mean and inverse-frequency vectors, divided by $\sqrt2$, and the analogous pooled whitening.

Write $L$ for BM25 standardized across the documents of this collection for each query, and $b$ for a fixed scalar. The question and paragraph features after whitening are $x_i,z_j$. The student probabilities are

$$
p_{ij}=\operatorname{softmax}_j(20x_i^\top Wz_j+b L_{ij}).
$$

Train against either the one-hot address, the distribution from the existing BGE model with uncentered unit embeddings and logits $40\,q_i^\top d_j+b L_{ij}$, or a half mixture. Compare $b=0.6$ with $b=0$. No BGE or annotated target from a different evaluation panel enters any student. The gradient flow for fixed features minimizes mean cross entropy plus $0.1\Vert W-I\Vert_F^2/(2p)$ where $p$ is the feature dimension. Compute gradients analytically and check them against finite differences. Use Adam as the optimizer. Its iterates need not equal the exact continuous flow.

For each of two feature sets, two values of $b$ and three targets start with the identity. Run eight passes of the same seeded order of collections, randomly permuting questions within each, in batches of 512, seed 813776. Use Adam with learning rate 0.015, decay factors 0.9 and 0.999 and denominator stabilizer $10^{-8}$. Keep the parameters after 1, 3 and 8 passes and the untrained identity for each representation. Use float32 for training, with common transforms fitted in float64. Refit in a new process and check every parameter digest.

## Ranking and decisions

Give every head the same six scoring choices. Return the raw dense rank, the raw logit plus $0.6L$, or standardized dense scores plus a lexical weight of 0.36, 0.72, 1.08 or 1.44. Preserve the deterministic lower-address tie rule and the top 24. Freeze every ungraded ranking for a panel before opening its labels. Include the 636 earlier ranks, every new ordinary training control and all test cases. The primary candidate is the inverse-frequency-only setting trained with the lexical score present and the half mixture, chosen by development success through rank eight, then four, two, one and lexical name. Also select the best residual treatment overall and the best ordinary competitor from the new fits. Report the choice without replacing it later.

Use the same 9,792 development and 9,498 comparison questions, 48 articles each. Report top 1, 2, 4, 8, 16, 24 and reciprocal rank through 24 for all methods. Include 10,000 paired article draws with seed 813777, reselecting the best observed baseline inside each draw. Include direct controls matched to the same observations and width, all 636 previous methods, the old trained prior, and all other settings. Report the 2,048-question queue's source ceiling on the original denominator and the 1,889 and 1,869 source floors. Timing this head, a gain over sparse search or passing a ceiling cannot establish a full-service gain.
