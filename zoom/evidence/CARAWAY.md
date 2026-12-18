# Can we answer a question from the entire page?

**The locator usually gave the reader enough material. Deciding where the answer starts and ends proved far harder.** The direct shortlist contained complete literal evidence for 3,241 of 3,340 answerable text questions. Only 2,138 exact sets of short answer positions occurred anywhere in the final proposal lists. The calibrated field made 690 correct short decisions, including yes/no verdicts. The strongest direct decisions outperformed it for both long and short answers.

[Question and population](../CARAWAY.md) · [Frozen choices](../CARAWAY-LOCK.md) · [Sealed inputs and predictions](../CARAWAY-EVAL-PREDICTIONS.sha256) · [Display outcomes](FENNEL.md)

## Data and comparability

Use all 7,830 examples on the public Natural Questions development split, with 6,930 distinct normalized titles, 54,129,165 whitespace words across requests and 973,480 long candidates. This is a question given a complete article with released candidate boundaries. No question receives a marked passage as input. Each page has five annotations. Following the [Natural Questions scorer](https://github.com/google-research-datasets/natural-questions/blob/master/nq_eval.py), a positive requires at least two nonempty votes, evaluated separately for long and short. Accept any complete eligible annotation. The [local scorer](../src/caraway_labels.py) uses original token addresses, including the complete set of positions for a multi-span short answer. There are 4,608 positive long, 3,456 positive short, 3,340 with literal short answers and 122 with verdicts. Six have both types. The short answers on 2,227 pages have competing alternatives. A page without positive support is retained. The official hidden test has not been run.

The [source split](../results/caraway_panel.csv) has **4,177** questions in common with the earlier MRQA development work. It contains 3,253 of the literal positives. The remaining 3,653 have only 87 literal positives, including 35 inside the selected neural crops. They have 203 positive short answers including 116 with verdicts. This is an important shift in answerability and format. The presence of a question in the earlier panel is not used to predict. The complete result is primary. A later model needs another independent check with many answerable questions.

## Where an answer is lost

| Evidence opportunity | Count | Interpretation |
| --- | ---: | --- |
| Long candidate available in the direct shortlist | 4,441 / 4,608 | Exact original token endpoints |
| Selected parent contains a complete literal answer | 3,241 / 3,340 | Possibly much longer than the neural input |
| Neural excerpt contains a complete literal answer | 3,097 / 3,340 | The material was read |
| One exact contiguous span can be emitted | 2,896 / 3,340 | Legal WordPiece and source boundaries |
| Best per-excerpt span includes an exact set | 1,377 / 3,340 | Across all attempted reads |
| Up to six per excerpt include an exact set | 2,101 / 3,340 | Same computation, more candidates |
| Including list proposals gives an exact set | 2,138 / 3,340 | Can include noncontiguous answers |

These are [diagnostic ceilings](../results/chervil_eval_qa_supply.csv) with the original labels joined only after all choices and placements were sealed. The list generator offers an additional route, so the single-span line is not a bound for disjoint lists. A renderer cannot restore missing candidate boundaries to a fixed answer list. It can still expose unselected words to a human.

The [transport ranker](../CARAWAY-LOCATE.md) placed 2,320 correct long candidates first against 2,352 for the best direct rule. At 16 the counts were 4,468 against 4,453, a difference of +0.19 percentage points on all questions [−0.01, +0.32]. For complete short text inside a proposed parent, it placed 1,716 first against 1,741 and 3,251 in the top 16 against 3,256. The early [selection advantage](CARAWAY-LOCATE.md) did not transfer. The [28 orders](../results/caraway_eval_locator_controls.csv) include a common interleaving from direct rankers. [Paired uncertainty](../results/caraway_eval_locator_paired.csv) includes both direct-only and all rivals.

## Asking the model to answer

The [calibrated field](../CHERVIL-DECISIONS.md) normalizes competing long and short positions together. Use 10,000 paired normalized-title draws. Repeat the best alternative inside each draw. Apply the fixed thresholds from 887 earlier selections, including tied scores. The numerator is twice the correct count. The denominator is all issued predictions plus all supported questions.

| Exact-address F1 | Equilibrium | Same features, independent | Best direct | Paired gap to direct |
| --- | ---: | ---: | ---: | ---: |
| Long source | 47.92 | 47.46 | 48.58 | −0.66 [−1.15, −0.20] |
| Short answer | 26.59 | 24.88 | 28.18 | −1.58 [−2.69, −0.75] |

For short answers the equilibrium gained **+1.71** [0.96, 2.48] over its own independent rule. The strongest direct rule selected a compatible pair using the simple product. On long answers a single balancing update on averaged scores won. The margin between the field and the best alternative remains negative with a two-outcome simultaneous check. There were 156 accepted pairs whose literal answer fell outside the proposed long source. A joint support constraint alone does not force the two marginal winners to agree, as [the counterexample shows](../THEORY.md#963-a-field-for-compatible-short-and-long-answers).

| Calibrated decision | Correct positive | Wrong on positive | False alarm | Missed positive | Correct refusal |
| --- | ---: | ---: | ---: | ---: | ---: |
| Long | 2,271 | 1,198 | 1,402 | 1,139 | 1,820 |
| Short | 690 | 558 | 485 | 2,208 | 3,889 |

Forcing a short answer drops F1 to 18.77. Even setting its acceptance threshold with the evaluation key would give only 27.70. On the prior MRQA questions calibrated short F1 is 28.64 against 31.35. On the others it is 11.38 against 16.59. [All 41 decision rules](../results/chervil_eval_qa_summary.csv) · [Threshold ceilings](../results/chervil_eval_oracle.csv) · [Paired intervals](../results/chervil_eval_qa_paired.csv).

## How far from published systems?

For scale, [BERTjoint, Table 1](https://arxiv.org/pdf/1901.08634) reports **64.7 long and 52.7 short F1** on NQ development. [RikiNet](https://aclanthology.org/2020.acl-main.604.pdf) reports **74.3 and 57.9** on the hidden test. They have different training and evaluation conditions. These historical published systems already exceed our unconstrained scores. Our exact addresses are a local implementation of the scoring convention. A claim of general leadership is unsupported. Published unconstrained F1 cannot be compared to the fraction of a short answer visible within a word budget.

[Eligibility and guard limits](../results/caraway_eval_locator_supply.csv) · [Locator replay](../results/caraway_eval_locator.npz) · [Reader replay](../results/chervil_eval_qa.npz) · [Next reader](../BORAGE.md)
