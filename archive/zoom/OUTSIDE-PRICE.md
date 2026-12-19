# Can extra context buy a better answer at the same cropped length?

[Hypotheses](OUTSIDE.md) · [Optimizer](OUTSIDE-LEARN.md) · [Original CPU repair](OUTSIDE-CPU.md)

## Available observations

Fixed before the four full fits. Keep the 3,072 questions in `tune` and 3,072 in `check`. For each of the eight candidates, obtain the short-reader observations at 32, 48, 64 and 96 passage tokens, separate from the question. Use the same exact cuts for the original depth-twelve MiniLM and the four students at seven and twelve layers. The original does not have trained side or early heads. Ignore both for that model. Score the best legal contiguous answer irrespective of predicted null. Evaluate missing-side probabilities of trained models separately. Keep the realized address, not just its predicted probability. Lock all observations before grading `check`. This study uses known sets. No subsequent gradient updates on these records.

Use earlier retrieval scores and the new quantized locator. Choose in decreasing order of retrieval prior plus twice the locator's answer score. At equal scores favor earlier retrieval. Report changes relative to the original priority, explicitly separating the original and new difficult-case definition. Preserve the original protected groups in primary comparisons. Use the *same* order and candidates across all five models. For paid reads consider the first 1, 2, 4 and 8 locations. The one-source decision needs no further calibration. For multiple sources keep these comparisons.

1. For the unadjusted score use retrieval prior plus 1.5 times the peak minus 0.75 times the null score, consistent with the earlier reader. Ties in favor of earlier retrieval.
2. Fit on `tune` only, separately for each model, depth, width and number of passages. To the prior add $a$ times the difference between peak and $b$ times the null score, then add $c$ times locator strength. Use $a$ in 1.5, 1, 2, 0.5, 3, 5, 0, $b$ in 0.5, 0, 1 and $c$ in 0, 0.5, 1, 2, 4. Maximize average answer F1 plus 0.25 times correct-source rate. Break ties in the listed order.
3. For each limit, estimate how much remains recoverable with the same calls, using the best output across those read or across all eight short calls, and keep the original eight full checks as a reference. Include uncharged address-only performance and the released reader on full passages. These upper bounds concern only the specified candidates. Report unpadded transformer work and actual padding. Replay is not wall time.

## Tests

The main comparison is at **48 source tokens and depth twelve**, before any calibration on `check`. Compare `decay` with each of `average`, `local`, `plain` and the original reader on identical crops, both for the first passage and the four-passage calibrated comparison. Also compare `decay` and `average` at layer seven for one and four passages, making ten paired F1 contrasts. Use 20,000 resamples of `check` source articles, seed 794014, and report nominal and simultaneous 95% limits. Score all requested exits, widths and comparison sets descriptively. Preserve the first answer order, combined inputs and layer count in comparisons of the matched mechanisms. Do not select primary evidence from the best of these grid cells.

## Remaining service decisions

Train the policy requesting further observations on `tune`, select on `check`, and then lock it. Each policy must know only prior and pointer features plus its own previously purchased observations. A raw beginning or ending address reveals no answer label. New readers may share an initial index. Repeated evaluation on one set is a design study. Accuracy and stage timings on the complete 30,000 queries require a separate locked evaluation. At this stage neither successful price selection nor a lower count of layer operations grants a twofold speed claim.
