# Can we tell which quotations need no more work?

**Leaving a quarter of the first answers unchanged cost 0.85 F1 points with a new measure of agreement between possible quotations. Leaving two fifths unchanged cost 2.97.** More than nine tenths of the lost credit at both settings came when both readers chose the correct paragraph. They disagreed about the words. A method that only changes how we pick among five existing phrases cannot recover most of this loss.

[Plan](../HALO.md) · [Follow-up question](../HALO-ERRORS.md) · [The field](../THEORY.md#686-probability-and-overlap-on-intervals) · [Cost proof](../THEORY.md#687-computing-an-overlap-field-without-the-full-pair-table) · [Rebuild](../REPRODUCE.md#hl-check-uncertainty-around-the-initial-quotation)

## Where the uncertainty lies

Imagine a locator that proposes “Ada Lovelace”. Its runner-up might be “Lovelace” or “Charles Babbage”. Equal score gaps could hide a small dispute over wording in one case and a disagreement about identity in the other. We used the model's existing start and end scores to give a probability to every quotation of up to 30 tokens. As we increase the strength of the scores, probability flows from weaker to stronger answers. The field tells us how much of the probability overlaps the proposed quotation and how fast that agreement changes.

Seven new predictors used the same 8,684 tuning questions where the free leader really was the correct source. They predicted one minus the leader's F1. At decision time, no predictor received the correct location. The reader estimated the chance that the initial paragraph is right and multiplied by its predicted quotation quality. It left the highest estimates alone and bought all eight replies for everyone else. This deliberately isolates one decision. At 25% the reader still bought six replies per question on average.

| Observation | Shortfall error | Skip 10% | Skip 25% | Skip 40% | Skip 50% |
|---|---:|---:|---:|---:|---:|
| Previous question words and distances | 0.11617 | −0.225 | −1.022 | −3.049 | −5.062 |
| Separate start, end and middle scores | 0.11461 | −0.231 | −1.064 | −2.959 | −4.904 |
| Constrained quotations at strength 1 | 0.11505 | −0.238 | −0.931 | −2.918 | −5.036 |
| **Strengths ½, 1 and 2** | 0.11512 | −0.223 | **−0.846** | −2.971 | −4.756 |
| Also use rates of change | 0.11519 | −0.188 | −0.898 | −2.992 | −4.951 |
| Second local pointer | 0.11260 | −0.205 | −1.132 | −3.099 | −4.584 |
| Second pointer with question feedback | 0.11022 | −0.179 | −1.056 | −2.963 | −4.611 |
| Feedback and rates | **0.10917** | **−0.140** | −0.941 | **−2.605** | **−4.529** |

The error column is mean squared error over the 2,709 correct initial addresses on the design sample. The four remaining columns show the change in F1 points over **all 3,072 questions**, including wrong addresses, compared with eight reads. Counts are rounded down when the percentage is fractional. A previous model trained on the positive part of the actual repair cost 1.373 points at a quarter. Its target differs from the shortfall.

The planned comparison of field rates with the previous word model changed the mean square error by −0.000983 [−0.002804, +0.000766]. At a quarter it gained 0.124 F1 points [−0.166, +0.395]. Adding a second pointer to the rates reduced the prediction error by 0.006017 [0.003452, 0.008564] while changing that F1 result by −0.044 [−0.271, +0.188]. The estimates are paired 95% article intervals, conditional on the original choices. A better average forecast did not reliably identify safer questions. Comparing three strengths with one gave +0.085 points [−0.090, +0.256]. Adding rates to the three strengths changed this by −0.052 [−0.225, +0.123].

On the observed quarter, the three-strength comparison passed the four ordinary quality limits. It gained 0.033 points of correct source selection and lost 0.254 F1 points on late retrieval. It left only three late cases and no hard cases alone. This is a useful diagnostic on familiar data. There is no independent deployment or simultaneous uncertainty claim.

[Training](../results/halo_fit.csv) · [All cuts and both risk formulas](../results/halo_summary.csv) · [Paired uncertainty](../results/halo_changes.csv) · [Article totals](../results/halo_articles.csv)

## Would another choice of words recover the loss?

Keep the same three-strength choices. At a quarter, the reader left 768 proposals alone. The free and exhaustive readers named the right source together on **761**. On three more only the first reader chose it, and on four the first reader was wrong. Below, count declines and improvements separately. The last column still grants a look at the answer key to choose among the available phrases.

| Share left alone | All declines | Decline when both chose the right paragraph | All gains | Net with original words | Net with best of five |
|---|---:|---:|---:|---:|---:|
| 10% | −0.239 | −0.207 | +0.016 | −0.223 | −0.223 |
| 25% | −1.101 | −1.036 | +0.255 | −0.846 | −0.775 |
| 40% | −3.445 | −3.189 | +0.474 | −2.971 | −2.680 |
| 50% | −5.455 | −5.023 | +0.699 | −4.756 | −4.247 |
| 100% | −24.389 | −19.411 | +2.613 | −21.776 | −16.901 |

The five choices were the original answer, two other pointers at that source, and the cover and intersection of the first and feedback proposals. When the intersection is empty we keep the first. On all questions the feedback pointer by itself gained 0.840 points [0.146, 1.561]. On the quarter we most wanted to leave alone, that became −0.050 [−0.151, +0.031]. On the 40% group even perfect selection would recover just 0.291 [0.167, 0.424] points, leaving the loss well above one. The bound applies to these five specific choices on the frozen subsets.

[Why separate the errors?](../HALO-ERRORS.md) · [Signed changes](../results/halo_errors.csv) · [Paired intervals](../results/halo_phrases.csv) · [Article decomposition](../results/halo_decomposition.csv)

## How far does the calculation scale?

The partition function can be computed by summing contiguous blocks of candidate ends. For the overlap and its derivative we need visit only intervals touching the first answer. This gives linear growth with paragraph length at a fixed maximum phrase length.

| Input | Maximum length | Possible pairs | Pairs needed for overlap | Block calculation | Direct |
|---|---:|---:|---:|---:|---:|
| 3,072 opening paragraphs | 30 | 12,988,812 | 1,464,160 | 38.27 ms | 79.81 ms |
| 65,536 simulated positions | 30 | 1,965,645 | 645 | 5.67 ms | 10.41 ms |
| 65,536 simulated positions | 128 | 8,380,480 | 9,024 | 5.98 ms | 30.98 ms |
| 65,536 simulated positions | 512 | 33,423,616 | 134,400 | 6.98 ms | 107.52 ms |
| 1,048,576 simulated positions | 30 | 31,456,845 | 645 | 106.46 ms | 167.04 ms |

Each time includes the three temperatures and the independent head statistics. Pair counts are per temperature. The two rows with over 30 million pairs use one repetition. Other rows are medians of five. We used one low-priority CPU thread during the separate story run. Both implementations saw the same logits. The direct computation also factors exponentials. The maximum absolute discrepancy across the real opening fields was $3.69\times10^{-11}$. A separate NumPy calculation on 128 of them differed by at most $3.42\times10^{-13}$. No passage model was run over the simulated million positions. These times exclude obtaining the scores, the fitted predictors and every paid read.

[Scaling and checks](../results/halo_timing.csv) · [Independent numerical check](../results/halo_check.csv) · [Optimized and direct implementations](../native/halo.cpp)
