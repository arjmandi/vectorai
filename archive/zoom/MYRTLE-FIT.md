# Freeze adaptation and ordinary controls before fitting

[Question and loss](MYRTLE.md) · [Identical view inventory](results/myrtle_inputs.csv) · [Earlier calibration](evidence/DAISY.md)

The 25,109 distinct test inputs fit in 451 tokens or fewer. Use all requested displays. The unit of training is one question group with its up to four versions at one nonempty width. Rotate widths in a balanced deterministic order over six epochs so that every question is used twice at each width. Empty displays at a nonempty budget stay in training. Mask labels outside the answer vocabulary for fitting only. Group membership is available only in the loss and sampling of training rows, and separately for computing grades.

## Reader

Keep the bottom four layers and original parameters frozen. Adapt the top eight layers with rank-16 low-rank increments on the query and value projections, attention output and feed-forward output. Apply the same query increment to the relative projection. Use the same rank for the pooler. Allow a full linear correction on the three classifier outputs. Freeze original normalization. Use multiplier two on the low-rank path, random input factors and initially zero output factors. Use dropout 0.05 on adapter representations during training. Use half precision for the backbone and single precision for optimizer parameters and the loss. Check the starting predictions against the original implementation, test permutation and padding independently, compare the supervised losses and gradients with explicit alternatives, and check derivatives of the attention updates. Record any numerical repair before fitting full epochs.

## Three equal experiments

Use a common initialization and batches, including for the ordinary losses. Keep the four versions of each training item together. Sort locally by length to limit padding, with up to four groups per update and a smaller group count where needed to fit the device. Use AdamW, maximum norm one, six percent warmup and linear decay from a peak of 0.00025 toward a tenth of that rate, weight decay 0.01 and fixed seed 180713. Include an ordinary example-wise cross-entropy, the group loss and a control reassigning labeled predictions with their truth to random group slots inside each batch. Do not group together any rows at deployment. Record the number of permuted assignments that change group.

For each objective select an epoch by the **mean fraction of groups entirely correct** on all 1,110 development requests over nonempty widths. Break ties by weakest width, then average individual accuracy, then earliest epoch. Keep the selected epoch and scores. The reference backbone is an additional separate control. Run a small numerical pilot on training inputs first. No outcome from the test split may change training settings. Declare any further intervention a follow-up. Neither an increase in individual accuracy nor a higher development score establishes a change in semantic fidelity on test.
