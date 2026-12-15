# Does it matter which sentences belong together?

**Yes on these questions.** The new reader improved first hits from 717 to 776 of 953 and completed 1,536 displays out of 2,859, up from 1,500. Both totals beat the earlier protected policy. The reader also completed **28 more displays** than one given the same probabilities for every sentence and every possible evidence count, with only the interactions erased. That difference was +0.98 points [0.29, 1.75] after adjustment. We designed this follow-up after measuring the same questions in [the transfer study](TRANSFER-ZOOM.md).

[Model](../PARTNERS.md) · [Decision rule](../PARTNERS-FIT.md) · [Mathematical argument](../THEORY.md#309-a-flow-over-explanations-with-no-repeated-sentence) · [Implementation](../src/partner_basis.py) · [Independent checks](../tests/test_partners.py) · [Resampling correction](../PARTNERS-REPAIR.md)

## A two-sentence example

Two sentences say who entered a room. Two more say where a missing envelope went. Suppose there are two possible explanations, each pairing an arrival with a destination. Each pairing has probability one half. Every individual sentence has probability one half of being needed. A predictor that knows only those four probabilities and that two sentences are needed could spread probability uniformly over the six pairs. With room for two sentences, choosing either correct pair succeeds half the time. A uniformly chosen pair succeeds only one time in six. **A sentence's importance does not determine its partner.**

## How an equation changes what appears

Learn rates from the 400 MultiRC training documents. Given the question and a first sentence, what are the probabilities of choosing each possible second sentence? The equation sends probability from each partial evidence set to its extensions. It can never choose a sentence twice. At a proposed count of two, three or four, the flow stops. A second model chooses a distribution over stopping counts without seeing the answer. We sum the probability of every order that can lead to each final set. Nothing requires the system to produce a picture and read arrows back from it.

On validation, choose the tradeoff between completing the answer and showing at least one source. The [chosen rule](../output/partners.json) gives both equal weight at first, with a low relative hit floor for every question, then optimizes completion alone. All answers use the same fixed budgets as in the transfer study, 32, 64 and 128 words. Allow a fourfold individual maximum while holding each document's total under the fixed cost at each stop. The selectable list has at most 14 sentences, including the first fixed view. It contains every required sentence for 928 of 953 questions. The other 25 contribute to the denominator. The solver counts the probability of missing sources even if they are outside the list. None of the 83 documents needed a fallback.

| [Display](../results/partners_scores_test.csv) | First hits | Empty | First complete | All complete views | Words |
|---|---:|---:|---:|---:|---:|
| Fixed | 759 | 15 | 118 | 1,303 | 199,553 |
| Earlier flexible, no protection | 545 | 361 | 291 | 1,588 | 199,209 |
| Earlier protected | 717 | 14 | 216 | 1,500 | 199,289 |
| Independent marks, retuned | 761 | 10 | 193 | 1,471 | 199,287 |
| Product with estimated counts | 779 | 10 | 192 | 1,488 | 199,267 |
| Keep marginals, erase interactions | 778 | 12 | 193 | 1,508 | 199,295 |
| Partners, common count frequencies | 781 | 11 | 190 | 1,530 | 199,294 |
| **Partners, predicted counts** | **776** | **12** | **197** | **1,536** | **199,281** |
| Partners, no protection | 442 | 494 | 324 | 1,666 | 199,169 |

The new policy recovered 48 first hits over fixed and lost 31. It protected the first view better than the earlier protected policy but completed 19 fewer first views. Across three levels the gain was 36. If only complete coverage matters, the unprotected partner system achieved 58.27%, with over half the first displays empty. Choosing a first quotation has a real cost.

## How to isolate the contribution of the relationship

Erase interactions using a maximum-entropy distribution over evidence sets, separately at each possible count. [Marginal discrepancies](../results/partners_balance_test.csv) were below $2.1\times10^{-10}$. The control uses the learned partner model and the same word constraints. A full grade permits 10,000 paired document resamples. Intervals below are adjusted for six measures. They are conditional on this follow-up design, fit and panel. [Comparison table](../results/partners_effects.csv).

| Measurement | Comparator | Change | Adjusted 95% interval |
|---|---|---:|---:|
| Complete | Fixed | +8.15 points | +6.55 to +9.69 |
| First hit | Fixed | +1.78 points | −0.71 to +4.25 |
| Complete | Earlier protection | +1.26 points | +0.23 to +2.33 |
| Complete | Partners, common counts | +0.21 points | −0.40 to +0.86 |
| Complete | Interactions erased | +0.98 points | +0.29 to +1.75 |
| True-set log score | Interactions erased | +0.262 nats | +0.184 to +0.348 |

The gain over fixed clears five points, and the first-hit difference stays inside the two-point loss limit. The count predictor gives no clear advantage over using common frequencies with the learned relationships. All 953 observed requirements fit the modeled counts. Log scores would need an explicit unsupported category for a broader task. The [timers](../results/partners_time_test.csv) are for replay after the first forecasts. This tests better selection. It does not show cheaper inference than the controls.

## The resolution experiment

A unit-rate process that stops after three jumps has a 76.19% chance of being finished at time four. Four Euler steps predict 100%. Using 16 steps predicts 80.29%, 64 steps gives 77.13% and 1,024 gives 76.25%. These [errors](../results/partners_clock.csv) are exact discrepancies in the state law up to numerical evaluation, confirmed on small cases by exponentiating the transition matrix. The eventual evidence probabilities have a direct calculation that bypasses this integration. Improving a time-grid approximation cannot change which conditional probabilities the learner missed.
