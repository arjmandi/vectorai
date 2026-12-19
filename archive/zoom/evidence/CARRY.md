# Can we save reviews without losing what they would show?

**Yes, under a specific reading contract.** Across 1,953 requests the scheduler kept every paragraph that a full review would have selected at each of three reading depths. Allowing at most one, two and four extra paragraphs at depths 8, 16 and 32 reduced the expected review bill to **25.53%** of three reviews up front. It used 24.44% fewer review tokens than the best preselected schedules and 5.40% fewer than a simple adaptive rule. The additional reading cost 8.54% more words under the same stopping assumption.

This is a measurement of one **secondary review stage**. With one abstract cost unit per review token and per final displayed word, the 3.92× ratio shrinks to **1.09×** even before paying the common search cost. At zero extra passages the review ratio was only 1.37×, though the displayed sets then agreed exactly.

[Plan](../CARRY.md) · [Proof and examples §§503–505](../THEORY.md#503-necessary-and-sufficient-conditions-for-a-safe-expanding-display) · [Scheduler](../native/carry.cpp) · [Independent replay](../src/carry.py) · [Run instructions](../REPRODUCE.md#ek-schedule-a-second-reader-without-losing-its-passages)

## 1. Replace simulated human feedback with a real machine prediction

A book question has three initial passages. An additional reader can return one yes/no judgment on each, at the price of reading that question and passage. The [previous experiment](ROOTED.md) already computed how to continue under each of the eight possible replies. Here a second model actually scored the pairs during [earlier measurements](INFLUENCE.md). We replayed those recorded numerical responses. A development sweep of 161 thresholds selected 7.8, with 1,806 correct bits among 2,247. For the new evaluation only the corresponding input lengths were visible to the scheduler. All possible routes were [sealed](../CARRY-ROUTES.sha256) before using the recorded responses in this comparison. [Threshold curve](../results/carry_thresholds.csv) · [Review checks](../results/carry_reviews.csv)

At evaluation the extra model agreed with paragraph membership on **4,856 of 5,859** bits and on all three for 1,117 requests. Simply comparing the initial scores to zero reached 4,833 and 1,109 respectively. One reason this is a difficult speed claim is that there is little separating these two readers in the first place.

## 2. How can the reader skip a review with a guarantee?

If the possible eight-paragraph replies differ only in which of two final paragraphs they show, one extra slot can preserve both possibilities. If the alternatives disagree more, the reader may need another observation. Every new view must also keep all paragraphs already shown. An extra paragraph at eight can consume a needed slot at 16. The [worked example](../THEORY.md#505-when-it-pays-to-ask-before-any-deadline-requires-it) shows why sometimes it is worth asking a question even when all alternatives fit today.

The scheduler compares showing the union now against asking each still-open question and following the best continuation on either answer. It sums observation costs with the probabilities estimated by the first reader. It checks feasibility **for every possible reply**, including unlikely ones. It does not need to estimate the chance that the reply is correct for the retention guarantee. It does need a good reply distribution to minimize actual work.

The separate verifier replayed 749,952 possible transcripts and 2,249,856 level checks over both types of review, all four allowances and six schedules. For each action it checked that replies still indistinguishable elicited the same next action. No unbought answer was used to choose the next review. There were **zero** missing reference passages, previously displayed passages lost or capacity violations. The guarantee concerns sets at display boundaries. It does not require the same order within a level. The experiment has three optional tests. Exhaustive scheduling generally grows exponentially.

## 3. What did adaptivity itself save?

Reach level eight for sure, then move to each next level independently with probability one half. We charge the actual unpadded input tokens of a review once, weighted by the probability of reaching the stage at which it first occurs. The continuation probabilities are assumptions. No actual user sessions are implied. The machine comparison used this rule for every method. A fixed schedule for each individual request could choose when to buy each review, including never, from all 64 schedules. It could adapt the displayed set but could not revise its review schedule from the answers.

| Review schedule with at most 1, 2 and 4 extras | Expected review tokens, pooled | Share of full | If all reach 32 |
|---|---:|---:|---:|
| All three immediately | 1,205,321 | 100.00% | 1,205,321 |
| Best fixed per request | 407,235 | 33.79% | 640,479 |
| Cheapest first when necessary | 360,202 | 29.88% | 571,098 |
| Expected immediate reduction per price | 325,282 | 26.99% | 525,813 |
| Adaptive with uniform probabilities | 323,180 | 26.81% | 515,080 |
| **Adaptive with fitted probabilities** | **307,710** | **25.53%** | **493,835** |

At equal weight for each of the 19 underlying works the adaptive policy saved **50.57** review tokens per request versus fixed, simultaneous interval [41.93, 59.93], and **8.89** versus the immediate rule [6.88, 11.09]. The latter was cheaper on 56 requests and more expensive on 320. Intervals use 20,000 paired resamples of the books and a family error budget of 5% over these two comparisons. Training variability and reuse of the same benchmark are outside the calculation. Using the eight probabilities as uniform cost 7.80 more tokens on average. [Bills](../results/carry_costs.csv) · [Paired uncertainty](../results/carry_paired.csv) · [By work](../results/carry_works.csv)

For an idealized reviewer paid per correct binary response, the adaptive schedule bought 1,539 responses in expectation instead of 5,859. In both replays 1,156 of 1,953 first displays needed no review. With zero extras and all sessions continuing to 32 the adaptive reader still bought 5,738 of the 5,859 machine judgments.

**Computation.** Computing the six main schedules and the lower bound took 0.025 seconds in aggregate for 1,953 machine requests with cached inputs. Separate exhaustive checks took 0.101 seconds. These were single-thread measurements during another model run. They exclude preparation of all eight candidate orders, pair inference, GPU dispatch, reading the text and answer generation. No wall-clock speed ratio follows. The [planning table](../results/carry_compute.csv) gives a zero discrepancy between the main forecast and the relaxation allowing earlier extras to be discarded on this sample. The distinction does matter on some wider views and in the example above.

## 4. How good were those displays?

A full three-review decision completed 687, 792 and 908 evidence sets at depths 8, 16 and 32. The adaptive versions completed **692, 804 and 919**. The wider display could only add evidence. At the final level it averaged 34.59 paragraphs by work. Give other methods the same observed number of slots per request, including the knowledge of that number for free.

| Last view | Complete / 1,953 | Four-source complete / 509 | Previously complete requests lost versus full review |
|---|---:|---:|---:|
| Full three reviews, 32 slots | 908 | 38 | 0 |
| Adaptive and retained | 919 | 39 | 0 |
| Blind mixture | 922 | 40 | 8 |
| Threshold the initial scores | 923 | 40 | 6 |
| Local reader | 925 | 43 | 17 |
| Strong unrestricted original | 946 | 47 | 26 |

The unrestricted reader won on total completion and lost 26 requests that the three-review reference had completed. For an application that needs continuity with a prescribed reader, the guarantee is useful. If the only priority is finding evidence, better initial retrieval remains a stronger opportunity. [All display results](../results/carry_quality.csv)

## 5. Put the additional reading on the bill

Suppose a common preparation costs $K$ review-token equivalents, a final displayed word costs $\lambda$ and earlier reading can be reused. Let $R$ be review tokens and $W$ the expected final word count, summed across the workload. Then the modeled bill is $K+R+\lambda W$. With subscript 0 for full review, a twofold reduction requires
$$
 K+\lambda(2W-W_0)\le R_0-2R.
$$
This accounting identity cannot assign an actual exchange rate between an Ettin input token, a downstream model's input and a person's time.

With the assumed continuation and the main allowance, $R_0-2R=589,902$ units. Even with **zero** common cost, doubling requires $\lambda\le0.1035$. Break-even is 2.159. Charging for the entire view again at every step reduces the doubling limit to 0.0689. If every reader goes to the last level, final-view-only break-even falls to 0.891. With one unit for each word then, the extra words outweigh the review savings. [Price sensitivity across 40 scenarios](../results/carry_net.csv)

| Extra paragraphs allowed at the three levels | Review ratio | More words, final view in expectation | Ratio with each word priced at one, no common cost |
|---|---:|---:|---:|
| 0, 0, 0 | 1.37× | 0% | 1.06× |
| 0, 1, 2 | 1.59× | 1.80% | 1.06× |
| 1, 2, 4 | 3.92× | 8.54% | 1.09× |
| 2, 4, 8 | 16.01× | 15.28% | 1.07× |

A stronger comparison should decide whether to pay for review **or** for extra context at each step. Optimizing only the review bill leaves that tradeoff unresolved.
