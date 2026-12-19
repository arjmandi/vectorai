# Can one small reader choose the source and extract the answer?

**Source choice improved. Answer extraction remains too weak.** With a known supporting passage and one retrieval rival, the compact reader identified the right source in 956 of 1,024 held-out pairs. That is 116 more than the earlier MAPLE confidence rule. Its answer F1 was 65.83, below MAPLE's 66.76 and the adapted full reader's 89.85. Even when forced to use the right source the compact reader reached only 68.83. No twofold service claim follows from these supplied inputs.

[Motivation](../SUMAC.md) · [Equation](../SUMAC-FIELD.md) · [Proof](../THEORY.md#970-exact-multiscale-diffusion-on-a-stored-sequence) · [Training](../SUMAC-FIT.md) · [Frozen comparisons](../SUMAC-CHECK.md)

## Representation and what was learned

Retain the ninth-layer WordPiece vectors and physical positions from the embedding model. Let a compact neural network compare question and source tokens in both directions. It estimates local features, token masses and diffusion strengths at four nested scales, using cells of 4, 16, 64 and all tokens. The gradient flow smooths each learned feature with its neighbors. Its equilibrium can be evaluated directly by weighted means. Separate output channels identify the source, predict start and end, and learn from earlier full-reader measurements. At inference each candidate is scored alone and the higher learned source logit wins. The answer is the best legal endpoint pair up to 30 WordPieces.

Train three readers with the same 566,704 parameters, initialization, batches, supervision, six passes and independent earliest minimum development loss. The equilibrium, one-update and unrestricted-gain controls selected epochs five, four and five respectively. Among 37,273 questions, 37,240 had usable supervised endpoints and the others retained their non-endpoint losses. This work assumes two candidates including one supporting passage, and access to their retrieval states. It does not show comparable performance searching an unmarked collection.

## Equal-input results

| Reader on the 1,024 held pairs | Source accuracy | Answer F1 | F1 on true member | Exact address |
|---|---:|---:|---:|---:|
| Equilibrium | 93.36 | 65.83 | 68.83 | 48.14 |
| One update | 93.95 | 64.98 | 67.67 | 46.58 |
| Direct gains | 92.77 | 65.01 | 67.99 | 45.70 |
| MAPLE confidence | 82.03 | 66.76 | 74.76 | 49.02 |
| Full original | 96.00 | 89.20 | 91.49 | 71.78 |
| Full adapted | 97.17 | 89.85 | 91.01 | 72.17 |
| Earlier shortened reader | 96.39 | 88.42 | 90.02 | 71.00 |

The gain over MAPLE on source accuracy was +11.33 points [8.75, 14.30], while the F1 difference was −0.93 [−3.52, +1.63]. The difference in F1 versus the unrestricted-gain control was +0.81 [−0.88, +2.62] and versus the best full rule was −24.02 [−26.45, −21.81]. The earlier [HEMLOCK](HEMLOCK.md) source, exact-match and F1 scores reproduced on both tune and check. Exact address tests require both the right source and the actual annotated character endpoints. They are stricter than normalized word matching.

| Supplied panel | Requests | Exact address possible | Exact address found | Source % | F1 | F1 versus strongest direct compact menu |
|---|---:|---:|---:|---:|---:|---:|
| Tune, used for selection | 1,024 | 1,021 | 495 | 94.04 | 69.75 | Selection only |
| Check | 1,024 | 1,017 | 493 | 93.36 | 65.83 | −0.93 [−3.53, +0.96] |
| SQuAD development | 10,570 | 10,540 | 5,993 | 92.71 | 70.80 | −0.20 [−0.99, +0.21] |
| AdversarialQA | 3,000 | 2,982 | 263 | 72.17 | 18.32 | −0.29 [−1.39, +0.20] |

The direct compact menu includes the one-update and free-gain models, alternate source and endpoint rules, and MAPLE where available. We used 10,000 paired article resamples with the competitor reselected each time. There were 48 articles per English SQuAD panel and just 21 on the adversarial one. The compact menu without MAPLE has a different scope on the latter two panels.

## Does increasing resolution help?

Remove the finest detail spaces after measuring evidence, keeping the original coefficients, local observations and heads. The number of active detail spaces is a property of the field. The model still receives the local features in this intervention. Accuracy can remain when the field is spatially constant.

| Field detail retained | Check F1 | SQuAD F1 | Adversarial F1 |
|---|---:|---:|---:|
| Global only | 50.56 | 52.72 | 15.54 |
| Through 64-token cells | 58.19 | 61.28 | 16.51 |
| Through 16-token cells | 64.63 | 69.61 | 17.87 |
| Through 4-token cells | 65.92 | 70.82 | 18.21 |
| Individual tokens | 65.83 | 70.80 | 18.32 |

Moving from the global field to the full one gained 18.08 [16.81, 19.33] F1 on SQuAD. Moving from four-token cells to individual tokens changed F1 by −0.02 [−0.13, +0.09]. The coarsest model's large loss demonstrates reliance on local information. The two other trained models performed comparably at full resolution. These measurements do not show that solving the equation is essential, that extra resolution always helps, or that computing fewer details saves time.

The [cost bound](RUE.md) remains active. Before timing this design at scale we need to improve extraction and show how many requests a more expensive reader would still have to correct. These panels are exploratory and charge no hypothetical savings.

[Equilibrium training](../results/sumac_solve.csv) · [One update](../results/sumac_step.csv) · [Direct](../results/sumac_direct.csv) · [Predictions inventory](../results/sumac_pairs.csv) · [Every score](../results/sumac_summary.csv) · [Contrasts](../results/sumac_paired.csv) · [Anonymous article sums](../results/sumac_groups.npz)
