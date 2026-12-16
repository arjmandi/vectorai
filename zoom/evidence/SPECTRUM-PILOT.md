# How to compare one paragraph with every paragraph

**16 December 2026.** [Design](../SPECTRUM.md) · [Queue experiment](../SPECTRUM-AUDIT.md) · [Proofs §§495–499](../THEORY.md#495-compare-a-paragraph-with-the-entire-novel-without-scoring-every-row) · [Reader](../src/spectrum_reader.py) · [Cost criteria](../SPECTRUM-COST.md)

**A book can tell us how unusual a score is before we look at any individual paragraph.** We still have to decide which paragraphs to inspect. On the eight development novels the new shortlist contained at least one piece of evidence in 186 out of 188 four-source requests. It contained all four in 40. The final eight paragraphs preserved all four in only three. This separates failure to propose a source from failure to rank a proposed source highly enough.

## One global calculation, then a few addresses

The writer projects each paragraph into the book's own spectral basis. Information common across the book tends to decline faster under the heat equation. The reader can calculate the mean score, variance and correlations across all paragraphs using the energy of each spectral mode and the mean projected paragraph. It can also tell how fast the standardized scores are changing. Each **requested** location needs a further inner product. The search for which locations to request still reads whole-book term statistics. All the projected rows still occupy space.

In a [numerical audit](../results/spectrum_val_checks.csv), ordinary full scans against the original paragraph vectors and the moment formulas differed by less than $5.0\times10^{-16}$ in means and $2.2\times10^{-16}$ in covariances. Keeping the paragraph coordinates in single precision gave maximum absolute differences below $5.1\times10^{-8}$ in raw scores, $5.3\times10^{-7}$ in standardized scores and $1.4\times10^{-7}$ in their time derivatives. The 95,872 tree predictions for the standardized reader and all 749 ordered lists were identical to the separate full normalization calculation. Both ranking methods scored the same shortlists. **This agreement does not imply that they recovered the winners of a different reranker over the entire book.**

Can a high shortlist score exclude every unseen candidate? In a separate linear example, the chosen 128 already contained all eight winners on 190 questions. The sharp upper bound using first and second moments alone certified none of them. The mean across books of the bound was 148.30, versus an actual unseen maximum of 11.89 and an eighth-place score of 10.17. A rotation in the space of unseen rows can preserve those same moments while putting a very high score at any one of those addresses. A hard bound needs more information about the rest of the text.

## Price of limiting nominations

The [sixteen fitting editions](../results/spectrum_examples.csv) gave 1,633 uniquely aligned training questions and 209,024 proposed addresses per variant. Adding Shimmer to nomination increased the positive addresses from 2,775 to 3,072. We [fitted nine scorers](../results/spectrum_fits.csv) before reading the development outcomes. Rates below are book averages. Counts sum requests. Hit requires any source in three. Completion requires all marked support in eight. In the first two rows, both measures instead use all 128 and represent ceilings on the possible performance with unrestricted reordering.

| Development reader | Hit | Complete | Count of 749 | Four-source completions of 188 |
|---|---:|---:|---:|---:|
| Unexpanded nominations, ceiling | 94.40% | 51.59% | 377 | 32 |
| Expanded nominations, ceiling | 96.24% | 56.86% | 417 | 40 |
| Unexpanded tree | 77.19% | 30.97% | 228 | 1 |
| Expanded tree | 81.31% | 33.38% | 244 | 3 |
| Expanded tree with position pairs | 81.99% | 34.05% | 248 | 3 |
| Pairs with one static score | 81.88% | 33.66% | 246 | 3 |
| Pairs with three raw scores | 82.38% | 34.67% | 253 | 3 |
| Three raw and standardized scores alone with the sparse terms | 82.96% | 34.68% | 253 | 2 |
| **Preselected standardized model with pairs** | **83.07%** | **34.35%** | **251** | **3** |
| Add three standardized derivatives | 82.39% | 34.11% | 249 | 2 |

[All development rankings](../results/spectrum_val_ranking.csv) include labels for which exact passage mapping was impossible. This comparison motivated no change to the preselected model. The more precise numerical calculation and the higher-order measurements have no clear advantage in these counts.

## Can the reader check its own work?

For a new novel, eight calibration works are too few to support a nontrivial 95% agreement claim with the specified hierarchical quantile. The [calibration table](../results/spectrum_thresholds.csv) puts the conservative threshold at infinity. For a known queue, the reader can instead randomly choose a small number of jobs, compare complete and abbreviated rankings there and set a threshold using those disagreements. The reference is the full **reader**, so no answer key is required. The probability bound is over the audit sample. It cannot certify any individual answer.

In the two-work [integration check](../results/spectrum_pilot_calls.csv), 128 random draws selected 84 distinct questions to serve in full. Among 166 requests the main rule reproduced 165 ordered lists and retained the same 49 complete evidence sets. It read 84.82 positions on the book-weighted average. Across 11,952 calls, repeated rankings and observation counts agreed. [An independent replay](../results/spectrum_pilot_parity.csv) checked 43,824 returned positions, masking 230,900 unpurchased scores in the relevant decisions. The pilot ran alongside another generation task. Its clocks do not establish deployment speed. Test service requires a fresh run on 19 works.
