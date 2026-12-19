# How much would three correct judgments buy?

**We tested a specific way to expand a reading after the first three paragraphs.** The new automatic reader found all four sources on 36 of 509 requests within 32 passages. Telling it which of the first three really counted raised this to 40. Keeping the original first-pass order got 39. The stronger unrestricted reader got 45. The proposed five-point gain did not materialize.

The judgments were simulated by an evaluator. Across all 1,953 requests the predicted value of feedback did help decide when to ask. Buying feedback for 981 selected requests yielded **916 complete evidence sets**, the same count as buying it for all 1,953. An inexpensive uncertainty rule got 914 with the same number of interruptions. Neither a speed advantage nor a reliable gain over this cheaper rule follows.

[Plan](../ROOTED.md) · [Fit](../ROOTED-FIT.md) · [Decision criteria](../ROOTED-COST.md) · [Proofs §§500–502](../THEORY.md#500-a-joint-law-for-answering-three-questions-about-the-initial-reading) · [Run instructions](../REPRODUCE.md#ej-read-after-three-hypothetical-judgments)

## 1. Why start with three?

Imagine a question that mentions two people but leaves out the location that connects them. Reading a paragraph might reveal a place worth looking for elsewhere. In [NovelHopQA](https://aclanthology.org/2025.emnlp-main.1328.pdf#page=3), the generation process selects an anchor, then repeatedly adds paragraphs by following additional terms from the existing context. We measured the literal presence of those terms separately in the 428 four-source fitting requests. Matching ignores case, normalizes apostrophes and spaces, and allows substrings.

| Term selected during question writing | In question | In an earlier source | In immediately preceding source |
|---|---:|---:|---:|
| Initial subject | 317 | — | — |
| Second | 169 | 425 | 425 |
| Third | 153 | 425 | 353 |
| Fourth | 164 | 423 | 318 |

The initial subject also occurred in *all* four sources on every fitting request. The [counts](../results/rooted_terms.csv) explain why seeing an early passage might help. They do not say which of many potential links a question needs. In a separate [check of 424 uniquely located fitting requests](../results/rooted_before.csv), the initial three contained at least one source for 366. They sometimes offered no valid starting point.

## 2. What the model computes

The input consists of the same 512 proposals as [ROLES](ROLES.md), with one score and four positional responses per paragraph. For fitting we used [predictions made without that group of books](../results/subjects_inputs.csv). We trained three matched ensembles on 105,381 candidate rows, including 1,963 positives. The local reader uses one paragraph's features. The pair reader adds relations to the three leaders. The conditional reader can also use a three-bit answer to the question of which leaders were useful. All models see the query. No scoring feature receives the generator's keywords. [Sample](../results/rooted_examples.csv) · [Model sizes](../results/rooted_fits.csv) · [Word patterns](../native/rooted.cpp)

With a fixed assignment of the bits the same decreasing weight order maximizes predicted completion and predicted fraction at every depth. Without those bits a second model predicts probabilities of total and visible counts. The initial weights distribute each visible count over the eight states. For each state the remaining sources follow a weighted distribution on sets, with no paragraph repeated. The automatic reader combines all states and adds the paragraph with greatest current gain in completion probability plus half the supported fraction.

The differential equation tracks the coefficients for selecting zero through four sources. Changing the visibility of one more passage has an exact linear update on that step. Eight coefficients, one per hypothesis, suffice to compute the changing portion of the next ranking. This is a solved equation for adding evidence to a screen. The unknown part is the relationship between the words and which sources are needed.

All temperatures chosen on the eight development titles were 1. The fitted readers each used a 75% share of the new logit and 25% of the start. All eight lists, the automatic decisions, uncertainty scores and feedback priorities were saved and [hashed](../ROOTED-TEST-LISTS.sha256) before this comparison opened the evaluation labels. The books have appeared in earlier studies. [Selection](../results/rooted_selected.csv) · [Reader inputs](../results/rooted_test_read.csv) · [Decisions](../results/rooted_test_lists.csv)

## 3. Does greater confidence lead to a better reading?

There were 1,916 questions with unambiguous addresses. Giving the model a separate tail distribution for each state improved conditional negative log likelihood from 5.292 to 5.249 nats versus the matched pair reader. The descriptive paired interval for the difference was −0.056 to −0.028. A local fit already achieved 5.269. On the 494 unambiguous four-source questions the corresponding losses were 10.145, 10.088 and 10.093. The observed state and counts are part of the likelihood calculation. An automatic deployment still has to predict them. [Losses](../results/rooted_test_probabilities.csv) · [Paired loss differences](../results/rooted_test_likelihood_paired.csv)

The primary retrieval evaluation keeps **all** requests, with no match counted as a miss and alternative locations accepted. Percentages give each of 19 distinct works equal weight, grouping editions 35 and 37. Counts pool individual questions and can differ from the percentage times the number of questions. The unrestricted original reader may also change the first three.

| Reader at 32 | All complete / 1,953 | Four complete / 509 | Four complete by work | Mean fraction of four | Words on four |
|---|---:|---:|---:|---:|---:|
| Initial order | 898 | 39 | 8.83% | 55.62% | 4,993 |
| Local fit | 911 | 41 | 9.22% | 55.87% | 4,917 |
| Matched pairs | 910 | 37 | 8.45% | 55.88% | 5,092 |
| **Automatic mixture** | **903** | **36** | **8.08%** | **55.39%** | **5,126** |
| Most likely state | 910 | 38 | 8.48% | 55.46% | 5,129 |
| Perfect feedback | 916 | 40 | 8.90% | 55.56% | 5,109 |
| Unrestricted original | 933 | 45 | 10.11% | 55.66% | 4,927 |

The automatic reader gained two four-source successes and lost three against matched pairs. Its difference was −0.36 percentage points with a simultaneous interval from −1.53 to +0.69. Against the initial order the result was −0.75 points [−2.40, +0.30]. Perfect feedback gained five and lost one against the automatic reader, or +0.82 points [−0.28, +2.11]. These use 20,000 paired resamples of works with a family error budget of 5% for the three estimates. Dropping the repeated edition and requiring unique matches left the same conclusions. The initial order had trailed the automatic one on development, with 17 complete to 21 of 188.

Across all requests the automatic reader lost 0.31 points of completion and 0.24 of coverage versus the matched reader. The unadjusted completion interval reached −1.05, so a one-point limit on loss is not established. The unrestricted model achieved a 1.35-point lead over the automatic one. [All methods](../results/rooted_test_quality.csv) · [Per work](../results/rooted_test_works.csv) · [Paired intervals and reversals](../results/rooted_test_paired.csv)

**Where zoom breaks down.** At depths 3, 8, 16 and 32 the automatic reader completed 516, 685, 785 and 903 total requests while keeping every earlier paragraph. For the four-source task these counts were 0, 5, 17 and 36. Opening the [entire 512](../results/rooted_test_capacity.csv) would reach 279 of 509. Thus 230 were impossible from this shortlist alone, and a further 243 had all four available but lay outside the automatic display in at least one place. There is substantial room to improve both nomination and ordering.

## 4. Can we tell when to ask?

If all eight hypothetical rankings agree, learning the three bits cannot help the fitted decision. Even when they disagree, solving a large combinatorial problem just to see whether to ask could be expensive. We proved lower and upper limits on the value of the information. We charge each omitted paragraph a share of the loss of replacing it by a weaker one, then sort the charges to lower-bound unavoidable conflicts between states. The upper limit compares the eight informed readings to the actual automatic one. Numerical tests include independent enumeration of the source sets and of every small display. [Calculations](../src/rooted_value.py) · [Checks](../tests/test_rooted_law.py)

On uniquely located requests at 32, the limits on average model value were 0.000357 to 0.000427 utility units. The measured difference was **0.008314**. These bounds concern the fitted probabilities. They do not constrain real outcomes. The model was also poorly calibrated on the four-source subset. With the true count hidden it forecast 30.92% completion there and achieved 8.08%. Miscalibration, selection by actual difficulty and sampling variation matter much more than the numerical error. [Bounds](../results/rooted_test_value.csv) · [Predicted and observed gains](../results/rooted_test_calibration.csv)

We interrupted the highest priority requests within each edition, rounding up. Each interruption supplied three perfect judgments. At the half allowance this cost 2,943 binary answers instead of 5,859.

| Priority for 981 interruptions | Complete / 1,953 | Work-average utility |
|---|---:|---:|
| Random, in expectation | 909.52 | 0.85449 |
| Smallest score gap at 32 | 913 | 0.85741 |
| Uncertainty of the three judgments | 914 | 0.85659 |
| Lower limit on value | 915 | 0.85804 |
| Upper limit on value | **916** | **0.85882** |
| All 1,953 interrupted | 916 | 0.85859 |

The upper rule's descriptive paired utility advantage over random was 0.00433 [0.00177, 0.00703]. Against uncertainty it was 0.00223 [−0.00112, 0.00591]. Equal completion totals can reflect different successes. Feedback sometimes made a reading worse. A human or automatic substitute for these judgments would also have errors. [Charges](../results/rooted_test_bids.csv) · [Differences](../results/rooted_test_price_paired.csv)

**Cost of the calculation.** On 994,077 proposed tail positions, the eight conditional branches took 4.74 seconds versus 0.30 for the single pair reader, after common inputs. Posterior formation took 1.03 seconds and the bounds took 0.26. This was an exploratory single-thread CPU run during a separate local model job. It omits the original search, and no real person was interrupted. The current case for using this method is as a diagnostic of what uncertainty is worth resolving. The first operational control to try is an inexpensive rule that sees only the initial probabilities.
