# Can we cut 160 calls and still protect low-ranked evidence?

[Reason](../APRICOT.md) · [Schedule](../APRICOT-RULES.md) · [Derivation](../THEORY.md#986-an-optimistic-score-for-paying-to-test-one-more-source) · [Previous decision](MINT.md)

**The strongest first-queue allocation failed on the second queue’s hardest cases.** The primary, which put much more weight on low-ranked sources, failed on overall F1 instead. The setting of 1,504 calls for 2,048 requests would be 2.042× cheaper in counted calls at the second queue’s one-point quality floor. No reported choice reached both requirements there.

## What changed?

Every policy has the same four possible purchasing paths and the same final answer choices as before. After a response, update the source probabilities using the information actually paid for. Estimate an optimistic gain for one more call or for a group of calls that must include the next address. Allow that bid to compete with the first call for every other question. Replacing all hidden reply estimates and permuting future ranks left all 10,485,760 measured bids unchanged on the two queues. We priced the same 131,316 fixed choices in the same 10,000 paired article draws, repeating the assignment as well as the selection of the best mixture. Total service time is still unmeasured.

| At 1,504 calls | F1 | Source % | Low search F1 | Low locator F1 | Gain vs mixture in F1, 95% |
|---|---:|---:|---:|---:|---:|
| First, primary | 85.02 | 92.19 | 81.37 | 64.62 | +2.88 [1.99, 3.44] |
| First, selected | 86.29 | 92.48 | 82.97 | 66.54 | +4.14 [3.23, 4.74] |
| Second, primary | 83.95 | 91.50 | 64.78 | 58.73 | +2.51 [1.04, 3.12] |
| Second, selected | 84.96 | 91.89 | 54.94 | 34.00 | +3.52 [2.50, 3.98] |
| Second, required | 85.15 | 91.24 | 58.29 | 50.72 | — |

The first-queue choice searched 23,040 combinations plus eight earlier policies. The winner discounted the posterior update halfway in log odds, omitted the rank premiums **from the new offer**, and retained the larger follow-up proposal at a reduced scale. Its acquisition path and earlier response still use rank information. Selection is exploratory and the first-queue interval does not account for that search. Neither this rule nor the primary had a strict twofold win. With 1,664 calls the selected rule scored 85.52 overall but only 46.14 on the low-locator cases. The earlier allocation at that same budget met all four averages.

## Where the calls went

With the original eight-read reference, low-locator F1 was 51.72 on 27 requests in the second queue. The primary’s change was +7.01 [−15.56, 22.44]. Its improvement over random reassignment of the same depth counts in that group was 29.19 [18.87, 40.89]. It spent 347 follow-up calls. That left 891 questions answered by the compact model alone and its overall F1 was 0.71 points lower [0.33, 1.46] than the previous allocation at identical cost.

The selected rule spent only 129 follow-up calls, leaving 673 questions to the compact model. It was better than uniformly permuting those depths by 4.95 overall F1 [4.17, 5.79]. Its change on the low-locator group versus eight reads was −17.72 [−38.10, −3.35]. A policy can allocate work effectively on average yet do lasting harm to precisely the group it needs to protect.

The unresolved question is how to recognize a safely answered request using the compact words and their alternatives, so the cost of protecting a difficult request can be paid by genuinely unnecessary work elsewhere.

[First fits](../results/apricot_tune_scores.csv) · [Second scores](../results/apricot_check_scores.csv) · [Depths](../results/apricot_check_allocation.csv) · [Intervals](../results/apricot_check_paired.csv) · [Offers](../results/apricot_check_offers.csv) · [Checks](../tests/test_apricot_grade.py)
