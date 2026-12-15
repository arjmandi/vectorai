# Can we keep the passage function in the space of the small attention equation?

**15 December, after the two-book selection and before the four-book address results.** The [choice](results/bearings_pick.csv) with 54 hits in the first three on 72 questions uses V on both sides, a strength of one half and higher weights for rarer WordPieces. The full V table for a novel can occupy more than 100 MB. We want an address function that costs at most **399,360 bytes per book**, the same amount as the matrix of [128 binary32 coefficient rows](TANGENTS.md) across the 12 original heads. The choice was made on two existing books. We already know other retrieval scores on the four target titles. Success in compressing the function would be useful only if it returns relevant sources.

## A value channel with a reusable correction

For a unit query direction $u$, normalized contextual values $v_i$ and an address $g$ of $n_g$ positions use

$$
F_g(u,t) = \frac{1}{t}\log\left(\frac{1}{n_g}\sum_{i\in g}\exp(t u^\top v_i)\right),
\qquad t=\sqrt{384}/2.
$$

As in [the address experiment](BEARINGS.md), rank by the inverse document frequency weighted mean of these scores over the tokens of the question. The reader needs only the new question's projections and token IDs, a shared dictionary and the encoded volume. Its document frequencies, locations, fitted weights and any other necessary book-specific information count against the budget. The source words needed for an exact quotation are an additional stream. The measured task is locating paragraphs within a supplied title. It does not award credit for generating an answer or recognizing which volume a question concerns.

Make a shared vector $m_w$ for each WordPiece type from two other calibration books. Substitute that vector for every position with code $w$ to get $L_g$. A location can still retain information about the particular sense of the token in this passage. Give each passage a small correction $z_g$ and a scalar weight $\lambda_g$.

$$
\widehat F_g(u,t)=u^\top z_g+\lambda_g L_g(u,t).
$$

A first construction sets $\lambda_g=1$ and $z_g=\bar v_g-\bar m_g$. This matches the derivative of the unscaled log partition at zero query strength in every direction before projection and rounding. The first term requires **one vector comparison per passage per question**, since the query vectors can be averaged first. The second can share one value for every occurrence of the same word. Further constructions match average angular variation at zero or fit the response itself at the target strength. These are different hypotheses about which observations should be preserved.

## Decisive controls

- Store just one passage vector with the entire available budget. Include the exact initial slope and a response fit with the same probes. Retain the document frequencies needed for the identical query weights.
- Store the shared lexical responses alone. Include a plain mean and a maximum in place of finite-strength tilting. Give the maximum its own fitted correction on the same budget too.
- Match the slope at zero, add a second condition on the average variance and fit the integrated response on other books' probes. Save both unrounded and deployed errors. Give all families the same choice among precision levels. A direct evaluation uses the same coefficients as the field.
- Compare to the original uncompressed V, BM25, the pooled hidden representation and the earlier full-edition contextual readers. Some of these use different or much larger records. Do not equate agreement with V to usefulness.

Use *The Call of the Wild* and *Through the Looking-Glass* to build the shared table, directions and fitting probes. Select global choices using only *Alice* and *Oz*. Select any per-book choices solely by approximating independent probes from the two calibration books. Never use target questions, answer keys or earlier test rankings to choose a model. Bind the fitting procedure, binary format, candidate list, score definitions and checks before the first fit. Store raw books, question inputs, full projections and matrices of individual scores locally.

## What counts as a gain?

On all 406 questions in the [four-volume panel](RAYS.md), subtract each score vector's mean across passages. Compute the ratio of the root sum squared discrepancies to the root sum squared reference scores after centering. Also measure the fraction of eight selected full-V addresses retained in an eight-address display. Targets are **20% or less centered error and at least 80% address retention**, with no more than one point lost in evidence completion at eight. Report any evidence at three, all at 32 and all four-source requests too. The criteria are local engineering judgments. This is the first compression test on this specific passage function.

Compare the selected finite-strength corrected memory with both the best pure vector and the best alternative lexical statistic, using centered error and address retention. Also compare to full V on hits at three and completion at eight. Use 20,000 paired resamples of questions within book, seed 41371, Bonferroni intervals on the six contrasts. Display per-book and pooled results. The sample supports inference about these particular works. All quality and timing claims have to identify both the exact workload and the cost of the shared table. A fast algebraic transformation is insufficient to show that a complete service is cheap.

[ColBERTv2](https://arxiv.org/abs/2112.01488) uses residual compression in a trained late-interaction retriever. [COIL](https://aclanthology.org/2021.naacl-main.241/) stores contextualized representations on lexical postings. [MUVERA](https://arxiv.org/abs/2405.19504) studies mappings to fixed-dimensional scores, and [WARP](https://arxiv.org/abs/2501.17788) exploits implicit decompression and efficient aggregation. These motivate strong controls. Our question here is whether the logarithm of a passage's tilted mass can be predicted at a fixed per-volume cost. The test is distinct from reproducing those systems or their leaderboard scores.
