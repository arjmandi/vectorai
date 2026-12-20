# All 420 development reads of the encoder-derivative experiment

**A real fix for one kind of error, but no advantage for evolution.** Replacing 64 angular signs with disputed contextual measurements restored five previously missed bindings. A direct tilt of the same observations recovered all 40 bindings, too. The best field by reconstructed state error lost to the best direct program on 19 of 20 versions and tied on the other one.

[Mechanism](sketch.md) · [Packet inventory](sketch-writes.json) · [Raw receipts](sketch-dev/) · [Summary](sketch-summary.csv) · [Sources](sketch-sources.csv) · [Limits](sketch-comparisons.csv) · [Costs](sketch-costs.csv) · [Audit](sketch-audit.json)

## Comparison

Use the five previously inspected TriviaQA Web excerpts and four independent versions of each, 320 positions and 448 bytes each. Reuse the [scope grading](scope-registered.md) and fixed public weights. This development ablation changes only the observations and computation. Its question set, 20 documents and 40 queries are correlated within the five sources. The field interleaves fresh encoder attention and transpose differentiation with asymmetric recurrence and a separate learned message. Its static competitors use the same proposals and can also differentiate. Each of 21 programs was fixed and serialized before the [isolated read](sketch_run.py).

The earlier field uses all the original angular measurements. The axis and mixed fields spend 64 bits on separate and rotated measurements respectively. “Direct” below is the strongest measured fixed policy for that row from **18** direct options, including the previous observations. Positive differences favor the field. The [report](sketch_report.py) uses 10,000 paired resamples of the five source quartets with seed 512953. The 88 comparisons include the global direct maximum, the matched direct maximum and changes from the previous field. No field won any of its 11 comparisons against the global direct maximum after adjustment. Treat all intervals as descriptive on this small development sample.

| Outcome | Previous field | Axis field | Mixed field | Best direct | Axis minus best, quality points [95% limits] |
|---|---:|---:|---:|---:|---:|
| Centered state error | 41.594% | 41.256% | 42.516% | 38.769% original one update | −2.487 [−8.532, −0.023] |
| Correct final pieces / 6,400 | 5,685 | 5,698 | 5,653 | 5,758 axis tilt | −0.938 [−2.844, −0.328] |
| Verified binding / 40 | 35 | 40 | 40 | 40 | 0 [0, 0] |
| All eight verified / 5 sources | 3 | 5 | 5 | 5 | 0 [0, 0] |
| Verified neural / 40 | 0 | 0 | 0 | 1 | −2.5 [−7.5, 0] |
| Exact 48-word view / 40 | 0 | 0 | 0 | 2 mixed phase | −5 [−15, 0] |

No arm returned an exact 112- or 224-word view. Even within the axis measurements alone, the best direct state error was 38.995%. The axis field trailed by 2.261 points [0.023, 5.358] in error magnitude. Its binding improvement over the previous field was 12.5 points [0, 27.5]. First-choice accuracy is not the final piece score. The axis single update had 5,781 correct before contextual projection and 5,751 afterwards.

The original excerpt lost “not” at position 67, which made the previous field's literal reader abstain. Both axis methods recover **rendition** at [65, 66) and its support. Conversely on source 2 with both swaps, the axis field preserved the neighborhood needed for **popularity** at [78, 79). Its neural reader returned “popularity is not targeted where” at [78, 87). The axis tilt with the same question head returned the exact interval. The literal reader located both. These scores show how a preserved support and an answer can disagree.

## Does a content-dependent choice help?

[Selection analysis](sketch_compare.py) · [Paired cases](sketch-selection.json) · [Totals](sketch-selection-summary.csv) · [Limits](sketch-selection-checks.csv)

As an exploratory counterfactual, independently minimize re-lifted state SSE per document among three field methods or 18 direct methods. Only this error is exposed to the selection function. Use the already charged method byte and keep one record. The original packets were used without refitting. This is post hoc selection on the replayed state losses, without any answer input. Compare the selected field against all direct programs plus the direct selector in each paired draw.

The field chose separate signs 14 times, mixed twice and the earlier layout four times. It got 40.484% error versus 37.247% direct, a −3.237 point margin [−6.821, −0.710], simultaneous [−9.958, −0.317] over this separate family of 11. It recovered 5,726 versus 5,804 pieces, −1.219 points [−2.031, −0.453]. Both selectors recovered 40/40 bindings and neither a verified neural answer. Across the three fields and the selected field, **zero** verified binding or neural successes were missed by every direct rival.

## Storage and work

At 448 bytes the 20 axis records total 8,960 bytes. They spend 640 on headers, 5,070 on regions, 24,720 angular bits and 1,280 contextual bits with no padding. The earlier layout spends 26,000 angular bits. One shared attention calibration and encoder support both.

| Program | Write s | Reconstruction s | Complete read s | Reverse derivatives |
|---|---:|---:|---:|---:|
| Original one update | 25.71 | 3.33 | 26.78 | 0 |
| Axis direct tilt | 30.90 | 6.95 | 30.53 | 0 |
| Axis single update | 30.90 | 9.91 | 33.72 | 20 |
| Axis 32 direct updates | 30.90 | 108.75 | 132.66 | 640 |
| Axis field | 30.90 | 108.65 | 132.33 | 640 |

Times sum 20 records on a shared machine and exclude target encoding. Each complete read includes reconstruction, contextual projection and both question heads. The 32-update control nearly matches field time. Process high water marks in bytes were 1,143,406,592 for writing, 1,504,362,496 for reading and 597,278,720 in the grader. For hypothetical selectors a serial sum of the measured independent writes plus candidate lifts is 314.28 s for three fields and 939.16 s for the 18 direct choices. This double-counts common preparation and excludes the selection arithmetic. Subsequent selected reads total 111.89 and 53.80 s respectively. No service speed claim follows.

[Checking which pairs lacked the target](sketch-axes.md) isolates the next issue. The [allocation bound](contrast-plan.md) motivates changing how many alternatives are measured before spending more compute on the same pair.
