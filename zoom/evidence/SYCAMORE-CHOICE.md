# Can predicted quotation boundaries guide a reader of novels?

[Measurements](../HAZEL-READ.md) · [Training](../SYCAMORE-FIT.md) · [Frozen decision](../SYCAMORE-DECISION.md) · [Choice](../results/sycamore_choice.csv) · [Validation counts](../results/sycamore_val_books.npz)

**Selection data only.** A 24-book training run and 16-book validation run fixed the policy for the 60-book evaluation. We know earlier results on this benchmark. The selection run alone cannot establish generalization.

Each request runs the same model on the fixed candidate text. It measures the first token of a possible quotation, the continuation of common beginnings and the model's willingness to stop. A calibrated forecast puts probability on whole intervals. For a displayed excerpt the score counts an interval only if both boundaries and every word between them are present. We choose a sequence of nested excerpts by maximizing the predicted mass subject to the budget. The direct estimators receive the same readings. This branch measures evidence exposure rather than generating a prose answer.

## Which policy was chosen?

There were 720 display configurations per question including 480 direct controls. Of these configurations 576 required nesting. Each had three widths. The 1,036,800 [validation displays](../results/sycamore_val_views.csv) were fixed before grading. With full sentences, stopping information and the coupled solver, eight forecast configurations qualified for the main selection. The rule using the gentle interval loss, regional multiplier 1 and no extra mixture minimized the largest deficit, which was 12 at the shortest view.

| Exact phrases out of 480 | 48 words | 112 words | 224 words |
|---|---:|---:|---:|
| Selected whole-sentence policy | 182 | 293 | 335 |
| Selected direct whole-sentence policy | 183 | 296 | 333 |
| Selected cue-protection policy | 190 | 293 | 333 |
| Best direct at each width | 194 | 297 | 338 |
| Whole-sentence ceiling with an answer key | 267 | 385 | 390 |

All ordered configurations passed the nested inclusion checks. The primary cut zero sentences according to the registered splitter and returned six empty 48-word views. Empty views count as failures. The weaker cue rule cut additional flagged material on 68, 82 and 94 occasions. The [ceilings](../results/sycamore_val_bounds.csv) bound recovery under the available regions and closure rules. None of these measurements guarantees the human interpretation of a negation.

## What was measured?

| Input | Books | Questions | Prefill tokens | Opening candidates | Tree edges | Observed endpoints | Missed endpoint attempts |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Training](../results/hazel_train_read.csv) | 24 | 720 | 824,369 | 559,334 | 691,404 | 200,638 | 3,147 |
| [Validation](../results/hazel_val_read.csv) | 16 | 480 | 563,680 | 372,329 | 457,214 | 135,308 | 1,812 |

Both captures were reproduced from fresh GPU calls. On one independently checked request per book the [training controls](../results/hazel_train_control.csv) covered 8,607 labels and the [validation controls](../results/hazel_val_control.csv) 6,163. Isolated checks had no root, split or endpoint decision changes, and modifying siblings left unrelated branches unchanged. Raw score discrepancies reached 1.0. This supports a statement about decisions on those checks only.

[First token](../results/sycamore_train_first_fit.csv), [six tokens](../results/sycamore_train_prefix_fit.csv) and [stopping](../results/sycamore_train_copy_fit.csv) fits each used 150,347 proposals in 548 eligible training groups. All 24 fitted models replicated. The 720 training requests remain the acquisition denominator. The 480 validation questions and the separate 1,800 evaluation questions have no eligibility filter. We retain the planned comparison to all historical options and fresh controls at every width, regardless of the development deficit.
