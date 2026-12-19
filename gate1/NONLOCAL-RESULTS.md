# Does evolving attention carry the text?

**Content changed the attention distribution substantially, yet the representation remained weak.** With text-specific information restricted to the coupled query, key and value matrices of the [interacting system](NONLOCAL.md), it passed zero of 14 planned comparisons on controlled language. These were the first 14 of [18 comparisons](NONLOCAL-SCORE.md), all evaluated with the adjustment for 18. The [whole-book test](FRAME.md) uses separate readouts and metrics.

## How to read the test

At each evaluation a position attends to every position in the collection, including itself. The public starting state is a function of position alone, and the content starts at zero. The nonlinear reader has no compressed per-word vectors. Scheduled attention uses the time-varying positional features alone to make its weights. Frozen attention uses their initial values. Direct attention computes one output from the initial positions. Each competitor got an independent fit within the same ceiling, including permission to reuse freed parameters. [Four refits](NONLOCAL-TEST.md) · [Fitting schedule](NONLOCAL-FIT.md) · [Serialized sizes](results/particle-records.csv)

A correct ordinary answer earns a point even when the predicted proof is wrong. The strict score requires the answer, all evidence locations and the complete facts at those locations. The reader receives only a question and a prefix length in addition to the public rules and record. All 1,000 questions per row are counted.

| Task | Ceiling | Evolving state error ↓ | Direct error ↓ | Best static error ↓ | Evolving answers | Direct answers | Evolving strict | Direct strict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Roles | 3,073 B | 92.43% | 91.37% | 54.69% | 256 | 280 | 20 | 33 |
| Negation | 1,169 B | 88.51% | 85.53% | 43.06% | 577 | 601 | 57 | 108 |
| Composition | 2,613 B | 89.82% | 88.79% | 46.99% | 193 | 189 | 0 | 4 |

Selecting the best of the other three attention refits again on each paired draw, the differences on ordinary answers were −4.0 points [−7.7, −0.8], −2.4 [−6.1, 0.1] and +0.4 [−4.5, 4.1] respectively. These are descriptive 95% limits. The adjusted lower limit for the composition advantage was −6.91. The strongest static answer counts reached 998, 727 and 362. The best state and answer controls can be different systems. [Detailed outcomes](results/particle-statements.csv) · [All comparisons, including simultaneous limits](results/particle-comparisons.csv)

## An answer changed. Did it change correctly?

Each of 512 paired scenes has six questions with opposite answers across revisions. The two versions have the same bag of words. The evolving reader changed its output on 2,084 of 3,072 pairs. It got both answers right on 207 and **both answers with evidence right on zero**. Direct attention got both answers right on 255 and both with evidence right on zero. A static method prioritizing selected distinctions got 1,024 strict pairs, all from one third of the task. This is a material gap even against a narrow representation. [Pairs by category](results/particle-pairs.csv)

## Was the equation really using attention?

On 128 diagnostic queries per collection, the mean total variation distance from initial to final attention exceeded 0.93 in all five records. Damping of the positional features alone can move the probabilities. Holding time fixed and removing the final content from the logits changed the distribution by 0.177, 0.726 and 0.188 on the three tasks and 0.151 and 0.153 on the two paired collections. The initial-position to content value blocks had nonzero norms. All query rows participated in reconstruction.

The literal binary64 implementation and the accelerated computation agreed within 0.000002 relative state error on these collections. The separate high-accuracy continuous check found a larger numerical discrepancy on negation, **7.53%**. It changed 183 decoded facts and 58 ordinary answers, taking the strict total from 57 to 59. On the other four records the relative discrepancy stayed below 0.0001 and changed zero answers. The main table keeps the original scores. The high-accuracy results still leave the same large representation deficit. [Numerical checks](results/particle-diagnostics.csv)

This falsifies a comparative advantage for this fitting procedure and budget. It does not show that attention is unnecessary or that every low-dimensional coupled equation must fail. A different [writer](MACHINE.md) can vary the spatial coefficients before an equation is solved. Such a writer has to give the same option to the direct competitor.
