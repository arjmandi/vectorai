# Can we predict how many words the reader needs?

**When given the right paragraph, the field cut the mean bill from 171.38 to 119.15 input tokens.** Answer F1 fell from 91.06 to 90.20. The best common mixture of fixed widths would have scored 88.93 at the latter cost. The estimated gain of **1.27 F1 points [0.69, 1.81]** is a reason to test adaptive resolution in the complete reader. Finding the right paragraph could cost more than we saved.

[Question and design history](../MARGIN.md) · [Derivation](../THEORY.md#693-calculating-support-for-any-cut-with-two-boundary-fields) · [Forecasts](../results/margin_risks.csv) · [All prices](../results/margin_widths.csv) · [Paired uncertainty](../results/margin_contrasts.csv) · [Rebuild](../REPRODUCE.md#ho-predict-the-cost-of-trimming-a-passage)

## What changes when we cut an answer?

A small neural network estimates where an answer starts and ends. The user might need the words on either side to make sense of the quotation. For each possible answer, suppose the required context extends an uncertain distance in each direction. A field measures the chance that the available words on each side are sufficient. At a real paragraph end we have all available context on that side. At an artificial cut the chance rises exponentially toward one as the quotation moves away from the edge.

The [solution](../native/margin.cpp) sums the two-sided chances over all legal quotations. After a pass over the paragraph, two boundary lookups suffice at each of three scales for any proposed excerpt at least as wide as the longest legal answer. This avoids summing over the same possible phrases for every new excerpt. Widths here count wordpiece tokens, which can split a word. We still pay for the question and delimiters every time.

We checked the two sets of 73,728 earlier short excerpts. All 147,456 pairs of cut positions matched. On 1,024 checks against direct sums, the greatest absolute error was below $1.5\times10^{-15}$. Measuring the four views of 24,576 design paragraphs took 0.62 seconds on the CPU once the locator logits were ready. That measurement excludes the locator, retrieval, model predictions and reading the answers.

## Forecasting damage

We trained on 7,295 actual cuts at correct addresses from 3,072 training questions. We evaluated on 7,378 cuts from a separate 3,072 design questions. The label is the amount of F1 lost if a short answer is worse, and zero otherwise. The target mean was 0.04521 in units from zero to one.

| Forecast | Mean prediction | Mean squared error | Mean absolute error |
|---|---:|---:|---:|
| Same value everywhere | 0.04169 | 0.03397 | 0.08090 |
| Fraction of text removed | 0.03981 | 0.03353 | 0.07818 |
| Chance of omitting the answer | 0.03240 | 0.02908 | **0.05974** |
| Also require fixed margins | 0.03441 | 0.02906 | 0.06152 |
| **Also allow uncertain margins** | 0.03747 | **0.02894** | 0.06428 |
| Trees using visible features | 0.03707 | 0.03248 | 0.07092 |
| Trees adding answer chances | 0.03529 | 0.03080 | 0.06509 |
| Trees adding fixed margins | 0.03539 | 0.03015 | 0.06450 |
| Trees adding uncertain margins | 0.03576 | 0.03084 | 0.06547 |

The [small fit](../output/margin-models.json) put weight 0.754 on missing the answer and 0.051 on failing to cover its context at scale sixteen. The two shorter scales received zero. Compared with fixed margins, the field reduced mean squared error by 0.000122 [0.000069, 0.000178]. Most of the gain over predicting a constant came from recognizing that the answer itself could fall outside. With the larger tree model the comparison **reversed** by 0.000690 [0.000118, 0.001340]. Every method underestimated average harm. There is no general advantage here for adding features or solving the field more accurately.

## What a budget buys at the right address

In 2,978 of 3,072 questions a correct address was available to the evaluator. We supplied this address, picked a width by forecast before using its reply and graded the chosen text. The three short options each have a separate location. Charges include the actual question length. For the adaptive rows one extra input token costs $1/4096$ of a point on the zero-to-one loss scale. This is the common price fixed before fitting. Different forecasts spend different amounts.

| Method | Mean tokens | Full quote outside | F1 fell | F1 rose | Answer F1 | Gain vs fixed at own cost |
|---|---:|---:|---:|---:|---:|---:|
| Up to 64 | 79.20 | 153 | 279 | 67 | 85.87 | 0.00 |
| Up to 96 | 108.91 | 77 | 163 | 58 | 88.24 | 0.00 |
| Up to 128 | 133.61 | 32 | 91 | 42 | 89.91 | 0.00 |
| Full | 171.38 | 0 | 0 | 0 | 91.06 | 0.00 |
| Answer alone | 106.38 | 9 | 92 | 34 | 89.75 | +1.72 |
| Fixed margins | 110.09 | 7 | 83 | 36 | 89.97 | +1.65 |
| **Uncertain margins** | **119.15** | **5** | **66** | **31** | **90.20** | **+1.27** |
| Trees using visible features | 123.29 | 15 | 45 | 15 | 90.36 | +1.14 |
| Trees with uncertain margins | 113.40 | 15 | 66 | 23 | 90.05 | +1.51 |
| Oracle with actual losses | 85.28 | 31 | 1 | 76 | 91.92 | +5.57 |

“Full quote outside” counts original full-reader choices that no longer fit. The full reader can be wrong. The oracle can therefore gain F1 even when it cuts away a quotation. With uncertain margins 755 short views used 64, 887 used 96, 247 used 128 and 1,089 used the full action. On 2,858 requests the chosen character range was unchanged. Of the 66 answers that got worse, at least 61 still had access to the full quotation. Surrounding text changes how the neural reader interprets visible words.

The uncertainty estimates resample the 48 design articles together 20,000 times, holding training fixed and giving the fixed rival the best mixture for each replicate's observed work. These are exploratory 95% intervals with no correction for the many comparisons. The strongest comparison at a common price need not be strongest at common work. In particular the 1.27 points measure the effect against **fixed** widths. They do not establish an advantage over simpler adaptive decisions.

## A numerical detail that would otherwise change the labels

A nominal cut sometimes supplies exactly the same input as the full action. Among 12,089 such pairs on design, different recorded calculations gave 38 different character ranges and ten different F1 scores. We exclude these pairs from calibration and select the canonical full result whenever inputs coincide. The fixed competitors receive the same treatment. The [training inventory](../results/margin_inputs.csv) and [design inventory](../results/margin_check.csv) include these counts.

These are recordings on familiar questions. The next comparison must let the reader choose a source without the answer key, charge for each wrong source, and include setup and execution before drawing conclusions about elapsed time.
