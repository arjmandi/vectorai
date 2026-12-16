# Can we trust the answer to improve as the view expands?

**On average, yes. For a particular question, there is no such guarantee.** We paid for 7,424 independent requests on 464 questions. Showing all four marked passages gave 30.16 mean F1. The average with just one was 13.25. But for **156 questions**, even a reader who knew all the scores in advance could not find a route from no passages to all four, one extra passage at a time, without a drop somewhere.

[Try the experiment offline](../output/Vectorai-Passages.html) · [Study design](../CUBE.md) · [How to predict the changes](../CUBE-READ.md) · [Mathematics](../THEORY.md#471-which-information-does-this-response-field-encode) · [Reproduction](../REPRODUCE.md#eg-learn-a-gradient-and-decide-which-screens-to-pay-for)

## A concrete case

Take question **3500026**. Label the four paragraphs A, B, C and D in book order. With no passage, the score was zero. In the presence of BC, adding D raised the score from 40 to **100**, an exact match. In the presence of ABC, adding the same D reduced it from **100 to 44.44**. A fixed positive or negative weight for D would be wrong on one of the two decisions. [The numerical record](../results/cube_test_responses.csv) includes the question key, bit mask, score, generation length and answer digest for every call. This example was selected to illustrate a failure.

We took the [493 requests for four sources](../results/cube_test_panel.csv) from 19 primary test works in NovelHopQA. We required an answer and four distinct, unambiguous addresses. The locations come from the supplied references. **Retrieval was solved for the reader.** The short instructions and paragraph order remained fixed. A local four-bit Qwen3 4B reader answered the same question with each of the 16 subsets, greedily and with no earlier call in its cache. Each score is normalized word F1 against the recorded answer. The same words can support a different conclusion. The measure can also penalize a good paraphrase.

| Passages shown | Calls | Mean F1 | Best with the key | Exact match | Mean prompt tokens | Seconds per call |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 464 | 10.44 | 10.44 | 0.22% | 124 | 0.85 |
| 1 | 1,856 | 13.25 | 32.64 | 1.67% | 313 | 1.48 |
| 2 | 2,784 | 19.63 | 40.48 | 3.48% | 502 | 2.18 |
| 3 | 1,856 | 25.24 | 38.77 | 4.74% | 691 | 2.87 |
| 4 | 464 | 30.16 | 30.16 | 5.60% | 880 | 3.58 |

The [mean](../results/cube_test_levels.csv) gives every question equal weight, averaging over choices of the same size within each question. “Best” picks the highest scoring subset **on that question** before averaging. A real decision maker does not get to see those grades. The full intervention took 3,724,960 input and 89,928 generated tokens. Model calls totaled 16,206 seconds, about four and a half hours. Nineteen generations hit the limit of 80 tokens.

## What happens between adjacent views?

Each of the 16 views is one corner of a four-dimensional cube. Each of its 32 directed edges adds a passage while preserving the original order. On the [14,848 edges](../results/cube_test_changes.csv), 5,558 additions improved the score, 5,849 tied and 3,441 reduced it. Only 2,295 left the literal answer unchanged. Of the 1,856 [last steps](../results/cube_test_omissions.csv), 732 helped, 668 tied and 456 hurt.

| Question about an expansion | Result out of 464 |
|---|---:|
| Every addition maintained or improved the answer score | 56 |
| At least one of the 24 orders avoided a drop | 308 |
| Some order attained the best score available at every size | 344 |
| All four beat every smaller set, including the empty set | 24 |
| At least one smaller set beat all four | 315 |
| At least one passage had negative average credit over insertion orders | 365 |

The two path questions differ. It is possible to achieve the best value at **each** size and still lose quality between sizes. On 120 questions, keeping all earlier selections prevented reaching even the best value at every size. The smallest possible worst shortfall averaged 1.69 points across all 464 and reached 33.33. On average, a function constrained to increase with every added paragraph must miss some score by **at least 12.61 points**. The [proof](../THEORY.md#473-the-smallest-possible-error-of-a-monotone-account-of-zoom) uses half the worst decline between comparable views. A [witness and a matching construction](../results/cube_test_witnesses.csv) for each question agree with enumeration of all 24 orders.

## How much does the definition of zoom matter?

Starting from the empty prompt includes a model answering from memory. It got 10.44 F1 without any of the passages. In an [additional check](../results/cube_test_reversals.csv), we let an all-knowing reader **start at a freely chosen single passage**. Now 44 rather than 156 questions forced a decline on every possible path to all four. That is 9.48% [6.35%, 12.50%] when resampling the 19 works. The value 156 includes all transitions from no passages. A perfect choice of the opening can remove many avoidable setbacks.

Even starting from one passage, 404 of the 464 questions had at least one harmful step on some path. On 24, an exact match was lost. On 13, this happened specifically at the fourth passage. Excluding every edge with a generation hitting the length cap still left 407 questions with a decline when starting from empty. These additional comparisons are descriptive. A repeated answer under a different prompt can change for several reasons, including position and phrasing. We cannot infer which of the four passages a human reader could safely omit.

## What does the equation describe?

Let $y(S)$ be the answer score when we show the paragraphs in $S$. At location $p$ in the unit cube, include each paragraph independently with probability $p_i$. Then

$$
F(p)=\sum_{S\subseteq\{A,B,C,D\}} y(S)\prod_{i\in S}p_i\prod_{j\notin S}(1-p_j).
$$

A component of $\nabla F$ is the expected change from adding one passage, averaging over the other three. Solving $z'(t)=p^\top\nabla F(tp)$ with $z(0)=0$ yields $F(p)-F(0)$ at time one. We need the starting score to recover absolute scores. Along this ray the derivative is at most cubic. Three evaluations using Simpson’s rule give the exact integral in real arithmetic. The [offline experiment](../output/Vectorai-Passages.html) lets you compare that solution with up to 65,536 numerical steps.

The [exact expansion](../results/cube_test_precision.csv) can use 16 numbers, as many as the original scores. Keeping a constant and four main effects gives 9.35 F1 points of root mean squared error over the 7,424 measured scores. Keeping pairs too lowers that to 5.38 with eleven numbers. Fifteen numbers through triples still leave 2.26 points of error. The full expansion recovers all 7,424 scores exactly. **None of these numbers encodes the wording of an answer.** Keeping earlier evidence and keeping the best answer are separate obligations.

## Can another AI predict this field?

On each new work we gave a small tree ensemble the questions, paragraph features, lengths, overlaps and prices. It learned from the **other 18 works**, including actual scores there. We compared it with another ensemble predicting the 16 scores directly from similar features. Neither saw the grades of the work it had to serve. With directed differences $D$ and 32 predicted increments $g$, solve

$$
\dot u=D^\top(g-Du),\qquad u(0)=0.
$$

At equilibrium, $Du$ is the closest consistent set of edge predictions in squared distance. The equation removes path dependence. The removed part was only **0.063%** of [total squared edge prediction error](../results/cube_test_bound.csv). The important errors agreed with one another. On question 3500026, the reconstructed field predicted that adding A to BCD would **raise** the score by 5.21 points. The actual change was **−55.56**. An exact numerical solve keeps this error.

## What did we buy at 60% of the full token cost?

The main comparison shares a separate integer token allowance across the questions of each work. The reader chooses at least one source for every question. The [interactive example](../output/Vectorai-Passages.html) instead lets you set an allowance for one question to inspect a particular decision. We checked [1,254 work-level allocations](../results/cube_test_allocations.csv) against exact rational optimization. No decision changed and none of the caps needed to be raised to fit the cheapest choices.

| Decision | F1 | Exact match | Prompt tokens | Model seconds |
|---|---:|---:|---:|---:|
| All four, no restriction | 30.16 | 5.60% | 408,199 | 1,663.2 |
| Predict each score directly | **28.30** | 5.60% | 244,682 | 1,065.5 |
| Predict the field, then integrate | 26.84 | 5.82% | 244,724 | 1,067.1 |
| Buy an initial response, then decide | 25.24 | 4.96% | 244,455 | 1,116.7 |
| One call chosen with the answer key | 44.98 | 10.13% | 228,970 | 1,009.5 |

The [two-stage policy](../results/cube_test_plans.csv) first bought one response per question at a 35% budget, then spent on 157 new, larger prompts. Both prompts and generations count for each amendment. F1 rose from 18.95 after the first call, but buying the best predicted view directly was more effective. A policy allowed the true **second** scores to decide where to spend after those same first calls reached 35.78. That policy is unattainable without extra information.

The predicted field lost 1.46 F1 points to direct prediction. The simultaneous 95% work-resampling interval was **[−2.85, −0.24]**. Its [four predeclared differences](../results/cube_test_effects.csv) also include −1.03 [−3.27, +0.96] against the best fixed mixture at its spend, −3.32 [−5.98, −0.80] against the full view and −1.60 [−3.44, +0.58] for the two-stage policy relative to the field. The [mixture](../results/cube_test_mixtures.csv) combined two paragraphs selected for joint question coverage with three selected greedily. It knew test averages in hindsight. The intervals use 20,000 resamples of 19 whole works with fitted predictions fixed. The same books occurred in previous studies.

| Nominal allowance | Direct scores | Integrated field | Known grades |
|---:|---:|---:|---:|
| 40% | 21.80 | 21.24 | 40.35 |
| 50% | 26.04 | 25.01 | 44.07 |
| 60% | 28.30 | 26.84 | 44.98 |
| 70% | 29.01 | 29.28 | 45.04 |
| 80% | 29.89 | 30.00 | 45.05 |
| 100% | 29.81 | 29.90 | 45.05 |

At 80%, the field was close to the full prompt on this sample, spending 81.64% of its model seconds. The 60% test failed the predeclared within-one-point claim. Even the direct policy's 1.56× speed ratio at that allowance is for the logged model calls with a quality loss. It excludes retrieval, acquiring training labels, fitting and the chooser. [Training](../results/cube_test_models.csv) over 19 fits took 37.25 seconds for edges versus 18.18 for direct scores. Producing the main forecasts from prepared features took 0.024 and 0.014 seconds. [Common and additional features](../results/cube_test_overhead.csv) took 0.35 and 0.46 seconds for edges, and 0.35 and 0.001 seconds for direct prediction. Integer planning took about 0.6 seconds per method across the works.

## What is the room for improvement?

Using the answer key, the cheapest pooled way to stay within one F1 point of the full reader spent [112,906 tokens](../results/cube_test_minimum.csv), **27.66%** of full cost. The next cheaper efficient point fell short. Requiring each work separately to reach the target raised the cost to 116,060. This is potential under privileged selection. A better predictive model would have to locate the good subsets at question time. The 60% gate leaves a large gap between **locating** useful evidence and merely **representing** its scores.

[Where to measure the gradient](PROBES.md) · [Decision precision](../CUBE-PRECISION.md) · [All choices](../results/cube_test_paid.csv) · [Question outcomes](../results/cube_test_questions.csv)

## Can we stop paying for precision once the choice is certain?

Yes, once a forecast already exists. The sender and receiver share all token bills and a specific 60% allowance for each work. After each part of the predicted scores arrives, we search for the strongest possible challenger over all remaining bits. If the planned choice wins even then, we stop. Otherwise the interactive version requests greater precision just for questions on which the challenger and incumbent disagree. The [exact argument](../THEORY.md#494-when-does-a-low-resolution-field-force-exactly-one-purchase-decision) includes ties.

We compared two messages for the **same forecast**. Send its 32 increments per question, or solve at the sender and send the 14 independent score differences among 15 legal screens. In this experiment “direct” means transmitting those differences. It does not involve the separately trained direct model above.

| Message | Full bits | One common precision per work | Adaptive bits including requests | Receiver seconds for adaptive rounds |
|---|---:|---:|---:|---:|
| Predicted field | 858,304 | 197,216 | 155,243 | 4.28 |
| Solved differences | 421,518 | 88,640 | **70,506** | 3.30 |

[All four methods](../results/cube_test_transfer.csv) reproduced every single decision using exact arithmetic. The interactive field needed 1,419 return bits and the solved differences 1,690, included above. On solved differences the interactive approach saved 20.46% over stopping at a common precision for each work. It also took longer than 2.17 seconds for the common-precision rounds or 0.50 seconds for a single ordinary exact decision. These are local computations without transport latency. Forecasts, prices, question order and the list of candidate screens are assumed available at the appropriate endpoint. If only these final choices matter, transmitting four bits per question directly costs **1,856 bits**.

These [certificates](../results/cube_test_rounds.csv) protect a purchase decision at one budget. They do not make a wrong estimate correct, provide all the underlying text or avoid computing the original field. For a new price the optimum may change and require further bits.
