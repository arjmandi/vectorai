# Making the display comparison fair

[Study question](NOVEL-CONTROLS.md) · [Bound inputs](results/novel_controls_inputs.csv)

This supplement defines the implementation while the independent training jobs run. All previous book results are familiar. No new display was graded before freezing these choices. Benchmark the archived readers first, then add the checkpoint from Appendix F and its controls at the same operating points. Repeat the earlier short and long schedules in the expanded run. Require agreement for every earlier selection.

## Shared inputs

For all 1,953 questions the expected-share model and the direct tree see the 512 most promising paragraphs from the original hybrid. The hybrid combines BM25, BGE-small, Answer.AI ColBERT and TF-IDF. The role model and its paid second reader share 683,603 of those 999,936 proposals, so do not ascribe differences between these pools to the ranking algorithm alone.

Compare raw BM25, BGE-small, Answer.AI ColBERT, the original hybrid and reciprocal rank fusion with constant 60 over BM25, BGE-small and ColBERT. Run each over the whole edition and over the **identical 512**. Compare the direct tree and path share on that shortlist. Use the original first 32 candidate reranking outputs of [Ettin 32M and 400M](NOVEL_REVIEW.md), the refit without reviews, and the large and paired local and joint rescoring outputs. Include the separate 512-way [role model](ROLES.md), the fully acquired [extra checks](SCATTER.md) in raw order and an equally weighted sum of their within-list standard scores. Include the role model’s starting baseline.

Add a separate section for [BGE-large-en](https://huggingface.co/BAAI/bge-large-en) with the four fixed question and normalization options. Apply these to paragraphs both globally and on the shared 512. Add a fusion over BM25, the primary large model and ColBERT. Reranking, fusion, and tuned scores are distinct from an off-the-shelf encoder.

## Cost of a paragraph

Always include descending score and a common grid. For each question measure scores in standard deviations over the offered set, with a zero for a constant row. Sort using the score minus $a\log c$ for $a=1/8,1/4,1/2,1,2$ and the cost $c$ of the paragraph. This is equivalent to dividing a softmax probability at temperature $a$ by its cost, since a common normalizer cancels. For the two probabilities also include raw probability divided by cost and by its square root. Ties use the original paragraph position. Report the **original** share divided by word count as the historical choice. Declare which other choices use that same model.

Run the 48, 112 and 224 word sequence separately from the 128, 512, 1,024 and 4,096 sequence. For each one, expand without dropping any prior word. At the content-token comparison each of the four blocks-of-seven controls has its own cost. For each, allow paragraph-based competitors that exact many BGE WordPieces, without counting prompt or delimiters. Order all displays by original book position. Return each full marked paragraph once and count a requirement once if any aligned copy is present. Count a missing alignment as absent. Preserve the 19-title restriction for primary results and the all-edition sensitivity even if an excluded title contributes some aligned evidence.

## Reading the numbers

Keep deterministic hashes of outputs before scoring against the annotations. Use the 10,000 title resamples to compare the archived share rule, the best setting for the share rule, and other equally flexible policies. Recompute the best challenger separately in each draw. Distinguish the shared 512, all full-book off-the-shelf encoders, comparisons with more observations, and any competitor. These are exploratory upper comparisons on familiar material. Per-width maximization does not define a nested policy. Report the best single rule averaged over each schedule as well. A ceiling comparison answers a different question from a contest with another multi-passage reader.
