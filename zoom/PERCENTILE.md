# Can a resampling seed decide whether a longer view passes?

The corrected [generation audit](TRIANGLE-SCORE.md) put the lower endpoint of the adjusted gain from the initial to final concise view just above zero with the prescribed 10,000 title draws. The original implementation put it just below. Check the effect of finite simulation without changing the registered result.

1. Use every question of the second 228-question panel. Reconstruct token overlap and abstention for every involved answer. Calculate the F1 difference as an exact rational. Validate against the archived scores and the outputs of the paired replay. Keep the uncorrected and corrected cases separate. Repeat the three main comparisons, the expansion under the original instruction, and the difference in the two expansion effects.
2. Compute the distribution of all $19^{19}$ title resamples by the [integer convolution](THEORY.md#613-remove-simulation-noise-from-a-paired-title-interval). Set the grid to 100,000 units per raw F1. Also repeat with 10,000. Report conservative intervals around each 2.5%, 97.5%, 1/120 and 119/120 quantile. Check the total count and integer moments. Show the probability range from §614 of getting a positive lower endpoint with 10,000 new draws. For a small synthetic panel, repeat by enumerating every possible ordered resample.
3. Give differences by title, by wave and by number of required paragraphs. Count questions improved, worse and tied and the range of point estimates after removing any one title. Keep this as a sensitivity analysis. No choice of a more favorable seed, unit or comparison can replace the original plan.

This is an assessment of how well a specific numerical trial resolved its own answer. It is not a new experiment on unfamiliar books.
