# Locating the right passage leaves most short answers undecided

[Question](../CHERVIL.md) · [Fits](../CHERVIL-FIT.md) · [Decision rules](../CHERVIL-DECISIONS.md) · [Numerical argument](../THEORY.md#963-a-field-for-compatible-short-and-long-answers)

**Selection data only.** The joint field improved the earlier neural score with a retrieval prior, but it lost to simpler decisions using the same evidence. The 887 selection questions are used to set refusal thresholds, so even the uncertainty limits below are descriptive. A smaller answer list and a preference for a compatible source can both suppress a correct answer.

## Locate the loss

Each row counts successes among all 887 questions. The 305 with a literal short answer include 30 requiring more than one span. A further nine questions have a yes/no answer.

| What is still possible? | Count |
|---|---:|
| A human marked a long source | 419 |
| The direct shortlist includes that complete source | 401 |
| A human marked a literal short answer | 305 |
| A selected parent contains the entire short answer | 294 |
| A neural crop contains the entire short answer | 279 |
| A single exact answer within 30 WordPieces can be emitted | 249 |
| Taking the first interval from each read covers the exact answer set | 96 |
| Keeping up to six per read covers the exact answer set | 172 |
| Adding explicit lists covers the exact answer set | 178 |

The [availability check](../results/chervil_val_qa_supply.csv) uses the answer key only after the predictions were sealed. Visibility of the text and guessing the exact boundaries are different outcomes. A missing proposal cannot be recovered by coupling its probability to a paragraph more precisely. A [separate training experiment](../CUMIN.md) investigates the reader itself.

## Compare 41 rules on the same observations

Both learned families receive identical neural inputs. One uses conventional features. The other adds transported term matches and the changes in the distribution of endpoint scores across inverse temperatures. Each can decide independently, condition on compatible pairs, take one relaxation step, solve to equilibrium or issue the best joint pair. We include the unaltered and classification-adjusted maxima, retrieval priors, four shortlist depths and an average of the learned estimates. The selected thresholds maximize **exact-address micro F1**, separately for short and long answers. They can differ across methods.

| Policy | Long F1 | Short F1 | Incompatible issued pairs |
|---|---:|---:|---:|
| Logit margin plus retrieval prior | 30.40 | 12.52 | 0 |
| Direct features, best joint pair | 42.92 | 22.47 | 0 |
| Added fields, independent decisions | 41.58 | 22.77 | 25 |
| Added fields, direct product | 41.73 | 21.82 | 14 |
| Added fields, equilibrium at ½ | 41.72 | 21.14 | 15 |

The [preselected field](../results/chervil_val_qa_paired.csv) gained 11.32 long F1 [7.30, 15.24] and 8.61 short F1 [4.73, 12.62] over the neural score with a retrieval prior. Against the strongest of 40 competing settings the differences were **−1.20 [−3.87, −0.13]** and **−1.64 [−4.88, −0.73]**. We resampled the 851 normalized article titles 10,000 times and chose the best rival again in each draw. These intervals condition on the already selected thresholds.

A short answer can belong to a different passage than the preferred source even if the joint distribution assigns zero mass to incompatible concrete pairs. The two marginal maxima can come from different pairs. The [full results](../results/chervil_val_qa_summary.csv) retain these disagreements. The count is unconditional. Different refusal rates change the number of chances to disagree.

## Keep refusals in view

| Equilibrium decision | Correct positive | Wrong positive on eligible question | False alarm | Missed by refusal | Correct refusal |
|---|---:|---:|---:|---:|---:|
| Long | 204 | 126 | 229 | 89 | 239 |
| Short | 54 | 65 | 78 | 195 | 495 |

Each row totals 887. For the short task, 197 answers were issued for 314 marked questions in the population. Thus $100(2\times54)/(197+314)=21.14$ after rounding. Agreement including refusals was 61.89%. A high refusal rate can yield many correct negatives and few useful answers.

## What was measured

The unchanged [reader](../CARAWAY-PRECISION.md) processed 54,547 excerpts and 6,279,222 real input tokens across the fitting and selection rows, or 6,525,440 with padding. The [12 fits](../results/chervil_fit.csv) reproduced from 40,859 fitting parent candidates and 269,287 proposed answers. The [selection run](../results/chervil_val_scores.csv) scored 90,296 answer proposals from 13,691 parent candidates. Decisions were recomputed for the entire [policy set](../results/chervil_val_choices.csv). The equilibrium solver's largest residual-based log-coordinate estimate was below $8\times10^{-9}$. Improving this precision cannot fix absent proposals. No reading time here is a deployed service comparison.

The [anonymous archive](../results/chervil_val_qa.npz) contains counts by title, with titles and source order removed. The [selection thresholds](../results/chervil_thresholds.csv) are fixed inputs for the next grade. The single human annotation per selection request differs from the original full evaluation's voting requirement. See the [earlier external comparison](CARAWAY-LOCATE.md).
