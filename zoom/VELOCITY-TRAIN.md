# Record the trajectory of a four-letter answer

[Motivation](VELOCITY.md) · [Data and task](FOLIO.md) · [Error control](THEORY.md#589-charge-the-held-out-story-for-actual-early-exits)

## First study

Use one full, immutable story cache in the existing MLX four-bit Qwen3 model. Draw no compressed probes. This isolates the cost and fidelity of reducing work on incoming words. Use the same frozen prompt and order of stories as the other readers. Run on the serving GPU. Measure the first training example at 384 prefix tokens and two shortened suffixes for engineering, then keep the original lengths on all **118 training stories with 2,000 requests**. No validation article enters the training program.

Collect the last-position hidden state after every layer, 36 snapshots. Convert its root-mean-square normalized coordinates, without the learned final channel weights, to float16 for these records. Store the centered or uncentered four direct readouts separately. The projection of the final normalized state onto the entire vocabulary supplies the reference. For intermediate layers use the same head with the leading 64 vocabulary rows retained, including the four candidates at indices 32 to 35. This is a measurement shortcut. Record the discrepancy between both projections at the final position, and compare the first ordinary immutable call in each article with the recording code. A gap above 0.5 in any checked logit must be investigated. Track changed winners as well.

Record the writer time, total observation time, separate verification time, bytes and inventory hashes for each article. Include the short technical test, save no story text with the results, and keep trajectories in local scratch storage. A failed trial may resume at the next missing story after verifying saved records. These measurements include work needed to gather training data. They cannot establish a live exit speedup.

## Separation

- Use the first 48 training stories for fitting forecasts and the next eleven for comparisons of penalties and stops. The earlier four pilot stories are contained entirely inside the fitting group.
- Keep the last 59 training stories apart for calibrating a fixed set of score functions. Do not select among forecasts by looking at their performance on the calibration set.
- Keep all 86 development stories, with both sets of questions per story, for a separate, predeclared experiment. Grade only after sealing its trajectories or outputs. No adjustment of readout coefficients, gates, thresholds or stopping depths on this set.

## What counts as a resolution increase?

At a deeper layer we get a more informed answer **proposal** at the price of an additional block of real model work. Forecasting the same terminal update at more intermediate times does not have this effect. The [equivalence calculation](THEORY.md#588-a-trajectory-fit-can-collapse-to-one-direct-prediction) gives a direct baseline. A future study will specify the selection and calibration rules separately. Its first duty will be to check agreement with the on-device answer, including any sensitivity to the rounding of the stored trajectories.
