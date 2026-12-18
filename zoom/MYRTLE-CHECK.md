# Can we tell whether the edit group is doing useful work?

Exploratory follow-up. Read [training](MYRTLE-FIT.md), [known negation failures](evidence/DAISY.md) and [the numerical checks](MYRTLE-PULLBACK.md). Freeze this comparison before running the new test readers. Ordinary training has finished. The two coupled controls are still training. No choice uses the new test outcomes.

## Primary

Keep all 7,240 test versions, all 2,057 independent question groups and all 1,402 complete four-version groups. The unit of resampling is a passage, keeping related questions, edits, decisions and resolutions together. Count only a completely correct set of answers to a given question as group success. First compare the group objective with ordinary and regrouped training and the original frozen reader. Give a separate comparison against the full earlier BLUEBELL and DAISY families, and one against every competitor together. Re-select the winning alternative separately at each width in each of 10,000 paired draws. Report width-specific, mean and worst-width gains with intervals. A positive worst-width lower bound is stronger than a point improvement. No tuning on this panel. Always count answers outside the three choices as errors.

## Checks

Report individual accuracy, complete groups, complete quartets, correct pairs, success through all three sizes, and the same measures without the passage. For each kind of edit distinguish an unchanged answer when it should change from an unnecessary flip, and count fully correct pairs on both sets. Report the answers lost between sizes. A drop in failure to flip that comes only from guessing different labels cannot pass. Compare the earlier model family after freezing every output. Include the reselected best of **all** earlier variants even where a variant needs substantially more work. This is a quality test. The timer for reading tokenized inputs excludes preparation and does not qualify as repeated-service cost.

Keep the selected checkpoint from each training run and the frozen model. Verify scores from development, repeat test inference from a fresh process, and quantify sensitivity to extra right padding on a fixed sample. Keep the original batch geometry even when a score lies close to a tie. Release aggregate passage counts and checksums, never example identities, reader responses or raw text.
