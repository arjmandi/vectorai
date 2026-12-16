# Can we predict the end of the network early?

**At layer 28 of 36, two forecasts matched the final letter 980 times in 1,006 calibration questions.** One predictor used only the current state. The other also used the change since layer 24. The extra evidence reduced the error of the four scores slightly. It did not raise agreement at this depth. This comparison concerns the final model answer. It uses no human grades.

[Recording](../VELOCITY-TRAIN.md) · [Frozen choices](../VELOCITY-RULES.md) · [In-order decisions](../VELOCITY-LIVE.md) · [All comparisons](../results/velocity_profiles.csv) · [Thresholds](../results/velocity_thresholds.csv) · [Reproduction](../REPRODUCE.md#gl-calibrate-for-one-row-decisions-and-test-a-real-early-exit)

## What is being compressed?

For each question about a full story, the model has to process the new words through its layers. At eight selected depths we forecast the four scores it will eventually assign to answers A through D. If one letter leads by enough, the service can stop. All attention to the original story remains available until it does so. The question is whether reducing work **on the new words** can deliver a useful saving beyond what reducing the stored story can achieve.

The [recording](../results/folio_velocity_train.csv) covers 118 training stories with 766,936 prefix positions in total, 2,000 questions and 193,429 further positions. Writing the caches took 3,478 seconds. Collecting all trajectories took 1,335 seconds, followed by 73 seconds of verification across the stories. Peak per-story device allocation reached 4.80 GB. The private trajectory archives occupied 370 MB. These costs belong to training and measurement.

The first 48 stories gave 804 fit examples. Eleven more contributed 190 for selection of the ridge penalties. The remaining 59 stories supplied the 1,006 cases below. We [fitted](../results/velocity_fit.csv) seven types of readouts, including the unmodified scores as a control, in 2.49 seconds. The compiled collection with its original calibration information is 5.38 MB. We kept each comparison fixed before inspecting the final 59 stories.

## More depth and more observations

The table gives the number of matches with the full model. The change model predicts the remaining increment from the current state and its change over the preceding four layers. The state model predicts the final scores directly. Score error is the root mean squared error for the centered four scores of the change model.

| Layer | Raw scores | Score history | Current state | Change | Score error |
|---:|---:|---:|---:|---:|---:|
| 12 | 161 | 358 | 365 | 361 | 7.045 |
| 16 | 163 | 354 | 362 | 362 | 7.062 |
| 20 | 361 | 359 | 483 | 482 | 6.304 |
| 24 | 400 | 418 | 800 | 798 | 3.425 |
| 28 | 853 | 961 | 980 | 980 | 1.085 |
| 30 | 940 | 974 | 987 | 985 | 0.843 |
| 32 | 924 | 978 | 987 | 989 | 0.674 |
| 34 | 959 | 972 | 988 | 989 | 0.564 |

Increasing depth from 32 to 34 reduced error with no increase in matches for the change predictor. Raw agreement fell from layer 30 to 32. The learned methods cross at several depths. Even 989 matches leave 17 different choices, more than one percent of these requests. A fixed exit for everyone and a selective stopping rule therefore answer different questions.

Fitting the future score increments separately and adding them gave the same predictions as fitting their sum, with a maximum numerical difference below $10^{-13}$ on the [tuning comparison](../results/velocity_choices.csv). Collapsing the change fit into coefficients on two recorded states gave a maximum difference below $1.9\times10^{-13}$. No repeated integration at inference time is needed.

## When can an early answer be accepted?

Under the [whole-story argument](../THEORY.md#589-charge-the-held-out-story-for-actual-early-exits), a 1% risk and 59 calibration groups under the stated exchangeability assumption give a total allowance of $60\times0.01=0.60$ story units. The new story alone could cost a whole unit if the reader committed to always answering early. The rule instead charges for its actual early decisions. In a story with 20 equally weighted requests, at most 12 could leave early even with no events charged on the calibration side. Other risks change this ceiling.

The [arrival-order argument](../THEORY.md#630-a-changing-acceptance-rule-can-be-replayed-at-a-single-cutoff) can reduce the calibration charge. For 20 requests and ten early decisions, the 1% rule with the change forecast requires a score around 3.3115 with the original calculation and 3.3045 with the prefix calculation. When planning just one early decision the corresponding thresholds are 2.3378 and 2.2087. These are multiples of a fitted error scale. A threshold is not a probability that the answer is right.

The service environment recomputed each forecast one request at a time. Across [1,652 checks](../results/velocity_row_check.csv) of 59 stories, seven predictors and four risk settings, no letter or coverage result changed. The maximum difference in confidence was below $2.3\times10^{-13}$. The [separate threshold inventory](../results/velocity_service.csv) used 698,762 bytes.

## Does the running model follow the decisions?

On the first training story with 18 questions, the [device](../results/velocity_on_device.csv) took every expected action under all four policies. Across 72 sessions we observed zero differences from the corresponding replay in stopping and reported answers. The [full compact projection](../results/velocity_on_tile.csv) check gave zero score difference. This check is on a training story. It does not show that an early answer is the correct one.

| Forecast and allowance | Early replies | Total question layers | Seconds for 18 questions |
|---|---:|---:|---:|
| Full depth with a small projection | 0 | 648 | 12.78 |
| Change, 1% | 7 | 590 | 11.55 |
| Raw, 1% | 10 | 606 | 12.11 |
| Change with order and cap, 1% | 8 | 582 | 11.39 |
| Change with order and cap, 5% | 18 | 468 | 9.37 |

More early replies need not mean less work. The raw forecast accepted ten but saved 42 layers. The original change rule accepted seven and saved 58. These counts give each question equal weight, irrespective of its length. Seconds exclude 32.50 spent writing the story and additional diagnostic trials. Reading each configuration once was a compatibility test. The [86-story comparison](../HORIZON.md) evaluates performance and actual human grades separately.
