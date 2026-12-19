# Can we recover the answer without changing the last screen?

**On 171 of 208 losses at 224 words, fixing only the last choice could not work.** These 208 questions were answered in the narrow sense of complete literal visibility by the independent screen and missed by the nested screen with the same weights. The previous nested screen had already spent too many words or used too many separated intervals. Even knowing the human answer would not make it fit. On 53 other questions the nested display showed the answer and the independent display missed it. The net gap was 155.

[Plan](../ANISE.md) · [Earlier views](FENNEL.md) · [Minimum length proof](../THEORY.md#965-minimum-words-for-a-screen-containing-earlier-words-and-one-new-answer) · [Oracle implementation](../src/anise_limits.py)

## Accounting for all 3,340 literal targets

These are mutually exclusive **losses in order**. A later loss is charged only if the answer survived every previous requirement. Each conditional screen may use the answer key for the feasibility diagnostic. At 112 and 224, the earlier words are the actual displayed positions. The oracle can place the new words anywhere in the released article. Other constraints such as training errors and even missing proposals matter at the last stage.

| Cost or outcome | 48 | 112 | 224 |
| --- | ---: | ---: | ---: |
| Cannot fit three ranges even with unprotected cuts | 14 | 3 | 1 |
| Further losses after preserving cue sentences and token cuts | 242 | 171 | 88 |
| Additional wider guard | 170 | 108 | 60 |
| Additional space for the frozen proposed answer | 7 | 6 | 3 |
| Prior exposure makes success impossible | 0 | 545 | 462 |
| Physically feasible and missed | 984 | 334 | 295 |
| Complete text displayed | 1,923 | 2,173 | 2,431 |
| Total | 3,340 | 3,340 | 3,340 |

At 112 words preserving the previous display precluded 545 otherwise feasible answers. That is **6.96 points** [6.40, 7.54] on **all 7,830** questions. At 224 the loss was 462 or 5.90 points [5.36, 6.44]. The two totals cannot be added. If every screen had to keep complete mechanically segmented sentences, even the unconstrained three-interval oracle would be limited to 2,093, 2,719 and 3,069. An answer key upper bound is not a prediction.

On the first 887 development questions, 21 of 24 independent wins at the final width were likewise impossible under earlier exposure. At 224 on the full panel, **37** of the 208 independent wins could theoretically be addressed by reselection within the inherited view and **171** require changing an earlier decision or the constraints. The 171 alone equal 2.18 points [1.86, 2.51] on all questions. These paired title intervals use 10,000 draws.

## Mechanism to test

An additional separated excerpt can carry a remote answer without consuming the entire gap from a previous excerpt. The word charge remains exact. Test [all six optimization orders and an increasing excerpt allowance](../ANISE-PATH.md) against the original forward policy, independent screens, and direct rivals able to use the same larger allowance. A gain in predicted reward still needs to survive a human reference comparison.

[Selection counts](../results/anise_val_limits.csv) · [Selection uncertainty](../results/anise_val_uncertainty.csv) · [Full counts](../results/anise_eval_limits.csv) · [Full uncertainty](../results/anise_eval_uncertainty.csv) · [Anonymous title counts](../results/anise_eval_groups.npz)
