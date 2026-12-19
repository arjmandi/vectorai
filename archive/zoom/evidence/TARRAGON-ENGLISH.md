# Can a solved interval field add detail without losing the source?

[English setup and answer scores](GINGER.md) · [Frozen selection on Natural Questions](TARRAGON-SELECTION.md) · [Numerical resolution](TARRAGON-RESOLUTION.md) · [Grading plan](../TARRAGON-GRADE.md)

**One extra answer at 224 words did not establish a win.** The field selected on a separate development panel placed 447 complete answers in view. The best direct result was 446. The difference was +0.10 percentage point [−0.58, 0.30]. It lost at the two smaller budgets. At 224 words, the earlier planner still showed 202 more complete supporting passages than the selected field.

## The full comparison

Both readers supplied their own 316 earlier and 204 additional rules. Freeze all 1,040 predictions before English grading. Use 1,031 requests on 929 normalized titles as the denominator, retaining every refusal, verdict, missing answer and repeated question. Score a complete human literal answer anywhere in the visible source words. The strongest direct policies can use all endpoints, one field sweep, both temperatures, independent choices at each width and the same planning algorithms. They make their decisions from one reader each. Give them up to three excerpts, then separately test larger allowances.

| Complete human answers | 48 words | 112 words | 224 words |
|---|---:|---:|---:|
| Earlier trained planner | 321 | 383 | 432 |
| Fixed interval field | 334 | 395 | 441 |
| Selected interval field | 336 | 399 | 447 |
| Best direct among the expanded choices | 351 | 409 | 446 |
| Selected minus best direct, points | −1.45 | −0.97 | +0.10 |
| Paired 95% interval | [−2.84, −0.87] | [−1.82, −0.49] | [−0.58, 0.30] |

One sweep on the warmer distribution with 384 retained intervals won at the two smaller widths. At 224 words an arithmetic combination of evidence with 128 intervals led the direct choices. All three winning controls also met the nested wide-guard restrictions. The fixed field lost 1.16 [−2.05, −0.77] points averaged over widths. The selected field lost 0.78 [−1.49, −0.55]. The gain over its own first sweep averaged +0.32 [−0.13, 0.79]. Use 10,000 paired normalized-title draws and reselect the rival inside each draw.

On the 711 requests without question or title overlap in the specified checks, the selected method showed 216, 257 and 286 complete answers. The strongest direct count was 222, 261 and 288. The mean gap was −0.56 [−1.61, −0.34] points. The other 320 averaged −1.88 [−3.50, −1.33]. No settings were fitted on these subgroups.

## What was displaced

The separate source test requires an entire human-approved passage. For a joint hit the answer and passage must come from the same annotation. Both are stricter than seeing a short answer. Neither proves understanding. All three trained policies below are nested and passed the mechanical cue guard. The independent pointer is held fixed across the methods.

| Outcome at 224 words | Earlier planner | Fixed interval field | Selected interval field |
|---|---:|---:|---:|
| Complete human answer | 432 | 441 | 447 |
| Whole approved passage | 399 | 180 | 197 |
| Answer and associated passage | 346 | 150 | 169 |
| Visible correct literal pointer | 87 | 87 | 87 |

The differences are net counts on the same questions. They need not describe the same individual cases. Optimizing for answer containment alone spread words across several hypotheses, at the expense of room for context. Further experiments must measure the source and answer objectives together. Keep the 1,031 English reference labels out of subsequent fitting and model selection.

[Predictions](../GINGER-EVAL-PREDICTIONS.sha256) · [Per-policy support and accuracy](../results/tarragon_english_screens.csv) · [All intervals, including simultaneous tests](../results/tarragon_english_paired.csv) · [Replay](../TARRAGON-ENGLISH-GRADED.sha256)
