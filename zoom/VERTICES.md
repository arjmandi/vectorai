# Can we compress the stronger token reader at the same rate?

**15 December.** In the first four test novels the original value-based reader found at least one source at three on 322 of 406 questions. The trained late-interaction model did this on 352 and the full trained reranker on 368. An approximation to the first reader cannot fix the problem of starting from a weak target. Here we start with [Answer.AI ColBERT Small](https://huggingface.co/answerdotai/answerai-colbert-small-v1/tree/934fa8bb4ce2284f4c2baa232d81aca4d076fa5e). This archive already has the [full paragraph scores](results/volume_colbert.csv) from that checkpoint. We know the outcomes on these titles. The new comparison is exploratory.

## Geometry

For one question let $q_i$ be its 32 normalized 96-coordinate query vectors, including the checkpoint's own markers and expansion. Let $D_g$ be the set of normalized token vectors returned for passage $g$. Consider the support function $h_g(q)=\max_{d\in D_g}q^\top d$ and score $Y_g=\sum_i h_g(q_i)$. A passage can be represented in this operation by the convex hull of its vectors. The convex hull of a set preserves every support value, since no convex combination can beat its greatest component. The maximizing vertex is a gradient wherever the maximizer is unique. At ties each maximizing vertex is a subgradient.

This is also the high-strength limit of the attention equation in [the design](DESIGN.md). The log-mean-exp at positive strength $t$, divided by $t$, is within $\log |D_g|/t$ of the maximum. Computing that many field steps is unnecessary if only the endpoint is wanted. A harder question is how much of the endpoint can be retained **after the vectors have been removed**.

Suppose each vertex starts at a shared representative $c_j$ and moves to its original location $d_j$. Then

$$
h_g(q)-\max_j q^\top c_j =
\int_0^1 q^\top(d_{j(u)}-c_{j(u)})\,du,\qquad
j(u)\in\arg\max_j q^\top(c_j+u(d_j-c_j)).
$$

This exact identity follows by integrating the slopes of an upper envelope of finitely many lines. Isolated ties affect no integral. Persistent ties have the same slope. A path can switch vertices. Correcting only the initial winner can miss that change. We will compare learning the change of score against preserving the vectors or simply keeping a fixed number of representatives. Which directions are useful is determined by the distribution of questions. A survey of paper results alone cannot tell us whether this works on complete novels.

## Inputs and sequence of work

1. Reopen the pinned local release and use the exact scoring, batching, truncation and punctuation rules of [the original computation](experiments/volume_encode.py). Check that its projection matrix equals the release tensor. Anchor the output with shape, token count, vector norm and score comparisons against the earlier calculation. Record the effects of storing the original document vectors for development in binary16. These temporary vectors will never be available to a compact reader. Preserve the query arrays as binary32. All source matrices and raw books remain outside the repository.
2. Fit dictionaries, response bases and numerical calibrations using only the 16 training titles and their 1,643 questions. Use no answer labels when constructing these approximations. The next eight titles have 749 questions. Use them to select the representation. The remaining twenty have 1,953. Freeze the complete menu before comparing validation predictions. Freeze choices before running the new test reader. Make all deployed records before permitting a test question to influence a result for that title. Compare to the original unapproximated rankings and grade every test request, including missing addresses.
3. The primary record budget is **three bytes per original retained document position** including headers, segment lengths, codes, quantization data, checksums and corrections. The unit is a position after the published masking and length limit. A different tokenizer does not guarantee identical costs to the MiniLM study. Give absolute sizes. Report any expanded-rate comparisons separately. Shared tables, transforms, their fitting, the question encoder, a working index and separately retained text all need to be counted. An unseen book cannot use a custom dictionary for free.
4. Retain the four criteria from the earlier work. Seek at most 20% centered relative score error, at least 80% retention of the first eight addresses, no more than one point lost in all evidence at eight and a twofold time gain against the cheapest quality-competitive method. Also show hits at three, all four sources, complete recovery at 32 and word volume. A matched maximum on a different geometry or a memory rate without quality and time does not satisfy all four. Publish failures. The exact menu, intervals and timing contract will be locked separately after training diagnostics.

## Which alternatives are relevant?

[ColBERTv2](https://aclanthology.org/2022.naacl-main.272/) compresses residuals. [PLAID](https://arxiv.org/abs/2205.09707) scores and prunes bags of centroids. [WARP](https://arxiv.org/abs/2501.17788) includes dynamic score imputation and a fast reduction for XTR. [SiftMax](https://arxiv.org/abs/2612.00706) bounds quantized MaxSim to decide when to refine a candidate. [MUVERA](https://arxiv.org/abs/2405.19504) and [FLINT](https://arxiv.org/abs/2610.27273) use different fixed-size encodings. [Simple linear corrections](https://arxiv.org/abs/2610.14196) learn a global correction for compressed retrieval. A gain over a local implementation of a compression family cannot be reported as a win over all of these systems.
