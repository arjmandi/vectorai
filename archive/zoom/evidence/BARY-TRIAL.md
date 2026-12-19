# Can a compact story memory keep every message in range?

**Yes on the four training stories. That did not recover the answers.** The one-step update kept all 28.3 million fitted coordinates in the original range for each head and channel. It scored 33 out of 66, the same count as the local public fit. Simply keeping the original messages at the selected positions scored 41. The complete model scored 44.

[Training plan](../BARY-TRIAL.md) · [Conservation and its limit](BARY.md) · [Earlier grouping error](MATCH-DRIFT.md) · [Matched positions](../MATCH.md) · [Reproduction](../REPRODUCE.md#gi-compare-value-fits-at-unchanged-story-positions)

## What is the field protecting?

We kept the first sixteen and last eight positions in each story and an average of 192 interior positions in each of 288 key-value heads. Each retained key has a mass and a message. The one-step method divides the attention and weighted message measured on 512 calibration positions among retained keys, proportionally to their own shares. Each resulting message is a weighted average of source messages. Later projected updates reduce a fitting error while keeping each coordinate inside the original range. The [analytical example](BARY.md#why-a-better-fit-can-still-give-a-worse-answer) shows why even a perfect answer on the calibration questions can be wrong on new questions.

For this comparison the writer could use a second pass over the story but could not see its downstream questions. It retained the same selected keys in each matched comparison. We used one local variant of [Attention Matching](https://arxiv.org/abs/2602.16284) with its published head allocation and our [documented implementation choices](../MATCH.md). The reference label below means this particular fit. We tested the identical key order, endpoint data and, for the clipping and ridge controls, the same mass coefficients. All 31 readers ran on all 66 questions on the four previously studied QuALITY training stories. The shortened two-request interface check was excluded. The 2,046 complete calls supplied four answer scores each.

| Method | Correct / 66 | Hard / 31 | Same as native / 66 | Divergence | Outside range |
|---|---:|---:|---:|---:|---:|
| Original full | 44 | 20 | 66 | 0 | — |
| Four-bit full | 44 | 20 | 66 | 0.0396 | — |
| Header only | 32 | 14 | 37 | 2.8162 | — |
| Original values, selected keys | 41 | 18 | 51 | 1.5123 | 0 |
| Reference | 33 | 15 | 36 | 2.4606 | 5,960,604 |
| Clip reference values | 33 | 15 | 41 | 2.3384 | 0 |
| Ridge with reference masses | 37 | 17 | 48 | 1.2716 | 118,194 |
| Relative fit | 35 | 16 | 49 | 1.3716 | 68,595 |
| Angular fit | 35 | 16 | 49 | 1.3585 | 68,033 |
| **One conservative step** | **33** | **14** | **43** | **2.0504** | **0** |
| Four steps | 34 | 15 | 46 | 1.8325 | 0 |
| Sixteen steps | 34 | 15 | 50 | 1.6618 | 0 |
| Sixteen with angular probes | 34 | 15 | 50 | 1.6418 | 0 |

Divergence is mean KL from the native four-letter distribution in nats. The last column excludes padding and untouched endpoints. Among the 28,311,552 interior coordinates in the reference, 21.05% exceeded at least one end of the source range. Its maximum magnitude was 91,136 compared with 108 in the source and 85.5 after the proposed one-step fit. Every head of every constrained fit stayed inside the coordinate limits. A low maximum magnitude alone does not ensure this. The relative fit reached only 83.5 in magnitude and still violated 68,595 individual coordinate ranges.

**Local and final quality.** The first full request in each story supplied a separate diagnostic at the original model states. The pooled relative response error fell from 0.2346 for the reference to 0.2039 for the primary fit, then to 0.1926 at sixteen steps. The relative fit reached 0.1918. The primary method cut final divergence by 16.7% against the reference but trailed ridge and relative fits. It corrected four native errors and introduced fifteen. Improving from one to sixteen steps gained seven native agreements and one correct answer. Of the three power choices, at sixteen steps the unweighted model scored 36 of 66 and the square-weighted version scored 39. The latter's divergence was worse at 2.4088. Accuracy, agreement and distribution error measure different losses.

[Scores and costs](../results/folio_bounded_summary.csv) · [Every story](../results/folio_bounded_frames.csv) · [Coordinate ranges](../results/folio_bounded_bounds.csv) · [Local errors](../results/folio_bounded_errors.csv) · [Pooled diagnostics](../results/folio_bounded_heads.csv)

## What could a reader afford?

| Reader | Total retained MB | Writer, s | Questions, s | Total, s |
|---|---:|---:|---:|---:|
| Native | 4,124.93 | 128.98 | 44.19 | 173.17 |
| Four-bit full | 1,160.14 | 129.20 | 45.60 | 174.81 |
| Reference | 132.61 | 396.29 | 30.46 | 426.76 |
| **One conservative step** | **132.61** | **340.56** | **30.48** | **371.04** |
| Single pass, original values | 137.04 | 137.18 | 30.34 | 167.52 |
| Single pass, relative fit | 137.42 | 147.62 | 30.26 | 177.88 |
| Single pass, one conservative step | 137.42 | 144.44 | 30.27 | 174.71 |

Storage is the sum for four stories in decimal MB. These are the deployed story arrays, excluding common model weights, training and working space. We timed from tokenized input to host scores, with each method charged for the entire build path it needed. The GPU measurements were made on one M1 Pro in randomized order under shared load.

The primary method used 31.10 times less story memory and answered 1.45 times as fast once ready. With writing included it took 2.14 times as long as native at this workload. At unchanged mean service times, a cost crossover would take about 255 questions per story. Even with the writer completely paid off, a ratio of 1.45 cannot reach two. The single-pass raw memory finished 3.4% faster overall but lost three correct answers. Its relative and bounded versions scored 39 and 34 respectively. None established the joint claim.

## Why the physical order matters

On the full reader, the original and immutable implementations matched every measured score. For both reference and conservative fits, changing the padding while **keeping the question at the front of the computation** also matched every score. Moving that same question to the other end of the computation, with unchanged reference coefficients, moved scores on all four stories and changed three winning letters. The largest score difference was 1.5. We kept both results. This is a difference of numerical implementation. It provides no evidence of improved memory. See the [first](../results/folio_bounded_parity_0.csv), [second](../results/folio_bounded_parity_1.csv), [third](../results/folio_bounded_parity_2.csv) and [fourth](../results/folio_bounded_parity_3.csv) checks.

These four familiar stories are a development test. [The larger experiment](../HORIZON.md) compares memories at four nested sizes and early decisions on the development split. Its protocol precedes these training scores. It has separate criteria for utility, preservation and time.
