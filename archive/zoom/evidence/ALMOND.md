# Can training against competing locations improve answers on a full page?

**Yes. On 7,830 Natural Questions pages, the new reader reached 41.70 short-answer F1 against 34.87 for the previous trained reader.** The paired gain was +6.82 [5.43, 8.22]. The same screen layout showed 80, 83 and 56 more complete literal answers. All three gains survived the simultaneous check. These are exploratory improvements to the reader. A direct answer rule using one update scored 41.74. Stronger direct displays kept the lead at all three widths.

[Source isolation](ALMOND-INPUTS.md) · [Normalization and published comparators](../ALMOND-FIT.md) · [Proof](../THEORY.md#975-exact-correction-for-repeated-exposure-of-a-source-address) · [Frozen screen comparison](../ALMOND-READ.md) · [Previous reader](BORAGE.md)

## Which information crossed the boundary?

A user supplies one question and an unmarked page. After retrieving up to 16 candidate locations, the model scores possible starts and ends of an answer inside each crop. It also scores the possibility of no answer. The local rule normalizes within one crop. The shared rule normalizes across crops. The address rule gives the same underlying position one total weight even if the system sees it in several crops. Different occurrences of the same words stay separate. A second ranking and calibration stage estimates which proposals are worth returning. The display planner has a separate job. It must include useful evidence within the word cap and keep earlier material.

We started from the earlier CUMIN model. Each new arm saw the same 10,946 training questions and 43,717 crops per epoch. Only during training could the last of the four crops be replaced by a retrieved positive example. Each fit used 1,825 updates per epoch over two epochs, with the same seed and schedule. The first epoch won on the common local diagnostic on 1,448 held questions for all three variants. The earlier fit had seen some prompts as documented in [the inventory](ALMOND-INPUTS.md).

At evaluation there is no replacement. Each reader sees precisely the original inputs, including 54,547 crops for calibration and selection and 122,222 for evaluation. Lower precision alone changed at least one endpoint maximum in 303 evaluation crops. The retrained local, shared and address models changed 62,434, 63,139 and 63,045 against the earlier full-precision activations. Each model gets the same second-stage training procedure on 2,615 pages, followed by selection on 887. This estimates the value of training **and refitting** together.

[Local fit](../results/almond_fit_local.csv) · [Shared fit](../results/almond_fit_shared.csv) · [Address fit](../results/almond_fit_address.csv) · [Evaluation block checks](../results/almond_address_read_validation.csv)

## Which answers survived?

Every question enters the evaluation. The short task uses the earlier exact-answer scoring rule. There are 3,456 reference-positive pages, including 3,340 with literal alternatives. In the table, F1 is twice the correct count divided by the sum of predictions and reference positives, expressed in points. A system can get more answers right yet have lower F1 if it makes more unsupported attempts.

| Reader, common decision rule | Issued | Right | Short F1 | Long-answer F1 |
|---|---:|---:|---:|---:|
| Original CHERVIL | 1,733 | 690 | 26.59 | 47.92 |
| Previous BORAGE | 2,210 | 988 | 34.87 | 51.36 |
| Same prior weights, lower precision | 2,205 | 993 | 35.08 | 52.03 |
| Local | 2,557 | 1,242 | 41.31 | 51.54 |
| Shared | 2,061 | 1,077 | 39.04 | 51.38 |
| Address | 2,405 | 1,222 | **41.70** | **54.95** |

The address reader gained **+2.66** [1.62, 3.71] over shared normalization and **+0.39** [−0.53, 1.32] over local normalization on short answers. There is no reliable short-answer advantage over local training. The local reader gave 20 more correct replies, while issuing 152 more. On long answers the address reader gained **+3.41** [2.54, 4.28] over local with that fixed decision rule. The strongest direct long-answer method reached 56.40.

## Did the field do better?

Removing coupling from the same address reader reduced short F1 by 1.32 points [0.74, 1.93]. One update was enough to remove that apparent advantage. Against one update the difference for the iterative method was −0.05 [−0.18, 0.07]. Against the best of 210 direct choices on six readers it was −0.05 [−0.69, 0.05]. The narrower [35-control comparison](../results/almond_address_eval_qa_paired.csv) considers only the address model and has a different resampling calculation. All cross-reader intervals here use [the combined comparison](../results/almond_eval_joint.csv).

The available set of proposals went from 2,557 complete literal targets to 2,632, including 92 of 198 multi-component answers compared with 65 earlier. A correct candidate is still only an opportunity. [Proposal counts](../results/almond_address_eval_qa_supply.csv) · [Raw answer decisions](../results/almond_address_eval_qa_summary.csv)

## Does the gain reach the same screens?

Count a hit only when every required literal component of an alternative appears at the original positions. Count the hit irrespective of which answer was named. Keep pages with missing inputs or no literal answer in the denominator. The fixed display was also the address model’s choice on the 887 selection pages.

| Complete answers in view, of 7,830 | 48 words | 112 words | 224 words |
|---|---:|---:|---:|
| Original CHERVIL | 1,923 | 2,173 | 2,431 |
| Previous BORAGE | 2,233 | 2,406 | 2,582 |
| Lower precision | 2,226 | 2,404 | 2,582 |
| Local | 2,319 | 2,491 | 2,641 |
| Shared | 2,327 | 2,494 | 2,637 |
| Address | 2,313 | 2,489 | 2,638 |
| Best direct, nested and wide guard | 2,334 | 2,529 | 2,771 |
| Best direct at each width | 2,453 | 2,669 | 2,848 |

The gains over BORAGE were +1.02 [0.59, 1.45], +1.06 [0.70, 1.42] and +0.72 [0.37, 1.06] points. The adjusted lower limits were +0.50, +0.62 and +0.29. The stronger envelope of 1,306 direct methods instead led by **1.79, 2.30 and 2.68 points**, and 856 matched nested wide-guard alternatives also led at every width. In this experiment a wide guard protects the earlier defined cue set. It cannot certify the meaning of arbitrary excerpts. The short-answer pointer itself was correct at the literal address on 1,022, 1,034 and 1,060 cases against 827, 834 and 863 earlier.

[All address displays](../results/almond_address_eval_screens.csv) · [Held decisions](../results/almond_val_joint.csv) · [10,000 paired normalized-title draws](../results/almond_eval_joint.csv)

## Where does the result transfer?

The 4,177 requests overlapping an earlier short-answer panel contain 3,253 literal targets. Short F1 rose from 38.32 to 45.48, a gain of +7.16 [5.65, 8.68]. Among the other 3,653 requests only 87 have literal targets and 116 are verdict questions. F1 rose from 9.68 to 11.15, **+1.47 [−1.91, 4.86]**, below the best direct 16.59. Both strata are part of the full result. They differ in answerability and prior exposure. These results cannot establish transfer or a general benchmark ranking.

The analysis retained 6,930 normalized evaluation titles and reselected each maximum within every paired draw. [The public replay](../experiments/almond_public.py) reconstructed the historical 4,838-column prefix of both joined matrices from the released counts, exactly reproducing both original archives on this machine. It verified 242 selection and 726 evaluation rows. It takes no private examples or weights. [Portable content hashes](../results/almond_public.csv) · [Released anonymous matrix](../results/almond_eval_joint.npz)

**Decision.** Preserve the ordinary local reader and the strong single-update control. Improve how estimates of an answer and the evidence it needs are joined across screens. Require a gain against the enlarged comparison. This study did not time a new service.
