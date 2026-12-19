# Can we plan verification with the model's own forecast?

[Question](../VIOLET.md) · [Earlier check](ASTER.md) · [Why the forecast helps in expectation](../THEORY.md#933-when-is-a-one-step-change-to-an-inspection-order-useful) · [Paired results](../results/violet_summary.csv) · [Time](../results/violet_times.csv)

**Planning after each reply saved 745 perfect checks.** It also took about 15 extra seconds in the reference implementation. The best a system of this kind could ever do is below 2×, even if a check took all the service time.

The comparison stays fixed. At each of three widths, did the selected AZALEA reader gain or lose an exact quotation relative to the direct leader? Each paid observation is a yes/no question about a single physical interval. The test scorer simulates an **ideal** verifier. Any complete occurrence counts. Inference cannot look up a reference while planning. The result is a number of required observations, with no speed claim for real answer generation.

## Use probabilities for order, proof for stopping

The existing estimated span probabilities imply probabilities for the combinations of possible hits under a single occurrence assumption. A miss or hit can change the best next question. The planner tries each useful probe, prices its two conditional continuations using the cheapest of seven complete orders, asks one probe and repeats. It still proves all three differences even for replies outside its forecast. The strongest direct competitor chooses an order separately for each question using the same forecast and has the same early stopping and containment logic. The seven alternatives are original, short, long, seeded random, decreasing or increasing estimated hit probability and decreasing estimated probability per word.

On [512 small instances](../results/violet_exact.csv) per price, test all 3,758 possible cases used in the check. On the [60 books](../results/violet_books.csv) preserve 1,800 requests and all five original reader comparisons. For every run, check the actual signed differences against the earlier grades. No changes were allowed. The following results use the three direct leaders. Show 95% paired intervals for the cost saved per request against the best direct rule, reselected on each of 10,000 resampled sets of whole books.

| What is priced | Best direct cost | Replanning cost | Mean saving [95% interval] | Ratio |
|---|---:|---:|---:|---:|
| Calls | 6,922 | 6,177 | 0.414 [0.357, 0.470] | 1.12× |
| Words | 365,512 | 317,250 | 26.81 [23.49, 30.17] | 1.15× |
| Words plus 64 per call | 830,102 | 732,492 | 54.23 [48.38, 60.19] | 1.13× |

Cost depends on the price. Minimizing calls used 349,506 words, while minimizing words used 6,801 calls. Pricing both used 6,319 calls and 328,076 words. For the call comparison, the planner improved on the best forecast-chosen order on 494 questions and did worse on 149. The one-step forecast budget totaled 5,585 calls, lower than the 6,177 actually spent. All 15 combinations of prices and reader comparisons had positive pointwise lower limits. They concern reused books and ideal bits.

## Why this cannot halve the bill

- Longest first spent 7,591 calls. Choosing one direct order for each question already used only 6,922. Even with hindsight, the current menus require at least 4,991. Allowing **any** single physical interval gives a lower bound of 3,616, still above half of 6,922.
- With call pricing the reference planner took 16.871 seconds versus 1.811 for the direct chooser, excluding shared upstream prediction. At 745 avoided checks, a hypothetical uniform check would have to cost more than **20.2 ms** to pay for that difference. These component times were recorded under concurrent load. They are insufficient to establish end-to-end gains.
- A different observation could ask if one of several separate quotations contains the entire target. To test it fairly, charge both the work to read all pieces and the overhead of the question. Never allow a match started in one excerpt to finish in another.
