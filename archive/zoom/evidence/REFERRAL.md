# The classifier recognized lists. It sent the easiest ones.

**Of 392 requests sent to a specialist, 363 really did need multiple answers.** That sounds promising. But on those 363 the small reader already scored 79.16 exact F1. The specialist scored 80.36. On the 290 list questions we left behind the same readers scored **41.68 and 65.86**. That is where another read could have helped most.

[Plan](../REFERRAL.md) · [Frozen choices](../results/referral_choices.csv) · [Audit of ties](../REFERRAL-TIES.md) · [Proofs](../THEORY.md#510-choosing-which-answer-lists-to-send-back-for-review) · [Replication](../REPRODUCE.md)

## Did we answer more questions correctly?

We reused the [small endpoint reader](ENUMERATION.md) and [released SpanQualifier](DIAGONAL.md) on 1,959 expanded MultiSpanQA validation questions. We trained the decision rule on 1,574 questions held aside by passage in training, without any specialist outputs. The learned rule had access to the question, passage and small reader. It ranked all requests in one batch before seeing any second opinion. A 20% quota meant 392 calls. Our exact micro F1 treats a correct empty answer as a match, pools counts across questions and deduplicates normalized names.

| Decision at that allowance | Exact F1 | Complete sets right | Fixed | Broken |
|---|---:|---:|---:|---:|
| Small reader alone | 67.21 | 1,146 | 0 | 0 |
| Specialist alone on **all** questions | 55.15 | 783 | 152 | 515 |
| Uniform 392, expected totals | 64.45 | 1,073.4 | 30.4 | 103.1 |
| Text cues alone | 66.10 | 1,112 | 55 | 89 |
| **Predicted chance of multiple answers** | **67.65** | **1,166** | **46** | **26** |
| Predicted value of a hypothetical specialist | 67.64 | 1,178 | 72 | 40 |
| Chance of two or more intervals | 68.01 | 1,168 | 47 | 25 |
| Sum of membership probabilities | 68.01 | 1,174 | 50 | 22 |
| Number of local answers, text-based ties | 68.26 | 1,175 | 50 | 21 |
| Uncertainty about the interval count | 65.65 | 1,120 | 54 | 80 |

[Full comparison](../results/referral_panels.csv) · [Order-independent decisions](../results/referral_boundary.csv) · [Paired limits](../results/referral_robust.csv)

The primary gain was **0.44 points**, with a simultaneous interval from **−0.93 to +1.88** points against the small reader. We required two points and positive lower limits against all six controls. Only the comparisons with always using the specialist and choosing uniformly cleared zero. We used 10,000 paired resamples of 1,941 passages, conditioning on the fitted models and the allocations. On the 1,691 questions whose passages occurred in neither local training nor selection, the score moved from 66.55 to 66.50.

The initial pass used 531,355 model input tokens. The primary policy added 110,228 tokens on the larger architecture, versus 492,730 if every request received a second opinion. A specialist-only service could skip the initial pass. These are replayed responses and token counts. They do not measure elapsed savings, first-request latency or live queueing.

**The specialist is a diagnostic.** Its [model card](https://huggingface.co/ivabojic/deberta-v3-base_MultiSpanQA) names training and validation files. We cannot exclude exposure to the public validation set. The earlier comparison on these questions motivated the routing hypothesis. The [official leaderboard](https://multi-span.github.io/index.html) uses a separate test split. Neither these numbers nor the ideal decisions below establish a lead there.

## Why did the high selection precision buy so little?

| List questions | Count | Local F1 | Specialist F1 | Fixed sets | Broken sets |
|---|---:|---:|---:|---:|---:|
| Sent to the specialist | 363 | 79.16 | 80.36 | 45 | 26 |
| Left with the first reader | 290 | 41.68 | 65.86 | 76 | 3 |

The [missed opportunities](../results/referral_type.csv) explain why recognizing the question type is insufficient. Knowing the type perfectly and spreading 392 calls uniformly among all 653 list questions would give 70.07 F1 from expected counts. Sending every list question costs 653 calls and scores 71.87. Both use the answer key.

We also computed [every optimum with up to 0 through 1,959 calls](../results/referral_replace_curve.csv) for these two frozen replies. An omniscient scheduler reached **76.81** with just **268** changes. A single growing purchase order can attain every optimum on these data. We verified all 1,960 rational scores with that order. [A three-question counterexample](../THEORY.md#511-one-growing-list-of-purchases-for-every-budget) shows why the property requires checking.

At that maximum, 73 of our purchases contributed positive surplus, 75 negative and 244 zero. We missed 195 beneficial calls. Of the 9.16-point gap, [6.85 points came from missed gains and 2.31 from harmful replies](../results/referral_gains.csv). Score contributions and whole-set corrections measure different things. Learning the expected change in actual hits and extra answers is the next question.

## Does changing the budget break a quotation?

At a fixed consultation decision the primary policy expanded from 2,090 to 2,264 to 2,409 names, counting each question separately. All earlier names stayed at their original locations. Three addresses across two paid requests had to be pinned to the central occurrence during the second expansion.

Paying a new specialist **after** showing the small reader's short reply is different. Switching to the specialist's central answer would remove 164 names and move 48 others across 112 requests. Retaining those original short quotations instead scored 67.88 F1 with 1,142 complete sets correct. That is a higher pooled score and **24 fewer** perfect sets than replacement. Even with the key, mandatory retention lowers the [maximum to 75.40](../results/referral_retain_limit.csv).

[Changes at every level](../results/referral_edits.csv) · [Address checks](../src/referral_grade.py) · [Exact scheduler](../src/referral_bound.py)

## How did row order affect the experiment?

The validation file places the three answer types in consecutive blocks. Our planned rule broke ties by input order. The primary rule gave all 1,959 questions distinct scores, so every allocation stayed fixed. The simple count had only 13 distinct scores. At 392 calls it bought 179 of 275 tied requests. Breaking ties by a digest of the request text changed 67 purchases. Its 67.88 F1 became 68.26, or 67.84 using expected counts under random ties. Using the key to choose within this tie gave a minimum of 66.25 and a maximum of 69.12.

At 653 purchases the direction changed. Input order gave 69.76 versus 66.95 with text-based ties and 67.33 from expected counts. We retain the first calculation for audit only. [Reversing and shuffling the input](../experiments/referral_ties.py) verified the independence of the revised tie rule. The six contrasts give the same pass or fail decisions under both sensitivity checks.
