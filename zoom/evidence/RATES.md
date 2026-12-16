# Can we solve all quotation prices at once?

[Study guide](../STATUS.md) · [Rule fixed in advance](../RATES.md) · [Proof](../THEORY.md#379-one-field-for-every-quotation-price) · [Browser example](../output/Vectorai-Quotations.html)

**Yes, under a specific model of disjoint excerpts.** For a given source and question the neural reader scores every possible opening and closing. The best response can contain zero, one or several quotations. A price controls how willing the model is to start another. A stack can compute, in time linear in the number of source positions, the exact price at which each opening or closing should enter the solution. No trial price grid is needed. This changes how we read a learned representation. It cannot determine whether the learned scores are accurate.

## Two different things can happen on zoom

Imagine a sentence containing **Mia not Jo**. Set the opening scores to 5, −20, 1 and the closing scores to 1, −20, 5. At a cost of 4 for each quotation, selecting all three words scores 6, against 4 for the two outside words separately. At a cost of zero, the two outside words together score 12, beating the full span at 10. Showing only the selected words would now present *Mia Jo*. This is a [constructed test](../tests/test_rates_view.py).

An opening or closing already selected must stay selected as price falls. They can still change partners. We can compute the smallest additional field that keeps every previously visible word on the page. Display the old words as context, clearly separate from the current answer. This prevents a word from vanishing. It cannot establish that the answer correctly interprets the negation.

On the [ten existing test folds](../results/rates_paths.csv), the writer produced **4,418,932 token positions** for 120,000 question occurrences. Across every possible transition, 457,947 positions disappeared at least once. At least one wordpiece disappeared on **94,106** requests. This calculation includes extreme negative prices that pay for each split. On the fixed nine-price schedule between +8 and −8, there were **7,906** affected requests, including 23,184 disappearing positions. These counts measure a change in highlights. They do not measure changes in meaning.

We compared the endpoints with an ordinary maximum recursion, a reduced recursion using the lowest supported price, a sparse index and an indexed tree. Across **1,313,900 request and price combinations** there were [zero differing answers](../results/rates_parity.csv). The [reconstructed original decisions](../results/rates_issued.csv) also agreed on all 131,390 instances including the fixed-property set. These checks cover measured rows. The [rounding argument](../THEORY.md#381-what-precision-is-really-necessary) and [boundary tests](../tests/test_rates_native.py) cover distinctions masked by ordinary binary64 addition. The first compilation of the gate failed because its C++ function had the name of a system function. We [renamed the symbol](../RATES-PACE-BUILD.sha256) before timing and retained [the first source](../history/rates_gate.cpp.txt).

## Does the solution make the answer better?

The [earlier writer](ABSENCE.md) was fitted independently for each set of withheld relationships. We kept each fit and changed only how to interpret it. A common price charges the same for the first answer and each additional quote. A separate price preserves the original **refusal** decision and charges separately for extra quotations. Select prices on each writer's previous development set without the new grades. The benchmark gives credit for exact equality of the normalized set of words. Even a single quotation can occasionally contain two required values.

| Policy | Mean F1 | Correct positive responses | All required words on 1,434 multiple-value requests | Negative rejection |
|---|---:|---:|---:|---:|
| Previous, extra fee zero | 66.06 | 40,673 | 241 | 80.65% |
| Only the best single | **66.69** | **41,062** | 56 | 80.65% |
| One price for all | 64.71 | 38,492 | **414** | 83.96% |
| Separate fee selected on development | 66.67 | 41,050 | 57 | 80.65% |

On the [four prespecified contrasts](../results/rates_effects.csv), the selected separate price beat the previous decision by **0.61 points** [0.35, 0.87] and the common-price version by 1.96 [1.40, 2.55]. It trailed the single by 0.019 [−0.051, 0.000]. The common price lost 1.35 [−1.81, −0.92] against the previous decision. These are paired intervals adjusted for all four comparisons. They vary the 120 properties together across both appearances. A zero upper bound on the difference against the single gives no evidence of improvement.

**Why did F1 improve when so many lists got worse?** The [selected extra price](../results/rates_selection.csv) forced a single answer in nine of ten folds. Of 60,000 positive occurrences, 58,566 have only one value. The separate-price rule fixed 561 more of these on net, while getting 184 fewer complete lists. The metric rewards the trade. A reader who specifically asks for every child or every author has a different priority.

On 11,390 fixed-property requests, separate pricing moved F1 from 82.16 to 83.54, while the number of completely correct lists fell from 62 to 17 of 133. The single reached 83.35 with only two complete lists. Reusing the same source representation allows a different tradeoff, but it does not choose one. The [follow-up](PLURAL.md) found that 866 of the 1,434 open lists could already be answered from the available options. Deciding which one to show remains difficult.

[Full grade table](../results/rates_grade.csv) · [By fold](../results/rates_detail.csv) · [Official evaluator check](../results/rates_judge.csv) · [Words retained at each screen](../results/rates_retention.csv) · [Timing design](../RATES-CLOCK.md)

## Time to change the price 257 times

[Plan](../RATES-CLOCK.md) · [Timings and memory](../results/rates_test_profile.csv) · [All repetitions](../results/rates_test_totals.csv) · [Output agreement](../results/rates_test_verification.csv) · [Large sequences](../results/rates_test_scale.csv)

The test now covers every one of 120,000 question occurrences at 257 prices between −2 and +6, requested one at a time in a fixed order. The nine implementations returned the same row pointers and ordered endpoint addresses for **30,840,000 request and price combinations** in all three repetitions. Each delivered 14,946,588 active endpoints across the whole schedule. The recorded hashes cover both the row pointers and addresses.

The table reports median total milliseconds on one CPU thread, **including** data structure construction. The clock starts with the neural scores available. It ends with actual arrays of addresses. The memory column counts retained arrays in decimal megabytes. The required text and the common, previously computed neural read are separate.

| Algorithm | 1 price | 9 prices | 33 prices | 257 prices | MB |
|---|---:|---:|---:|---:|---:|
| Solve directly each time | 23.06 | 197.25 | 720.51 | 5,607.35 | 35.83 |
| Skip empty outputs | **18.83** | 40.84 | 108.89 | 735.40 | 36.79 |
| Also recognize single quotations | 22.14 | **27.60** | **42.26** | **171.51** | 39.67 |
| Scan all compiled rates | 76.78 | 130.13 | 290.30 | 1,780.65 | 71.18 |
| General tree of rates | 121.48 | 129.27 | 152.08 | 358.75 | 141.89 |
| Solve again on survivors at −2 | 25.92 | 35.41 | 63.54 | 311.90 | **1.77** |
| Compile only survivors at −2 | 26.80 | 33.62 | 53.60 | 227.43 | 2.42 |

At 257 prices the general tree took **15.63 times less time** than a fresh solve each time. The [two-threshold shortcut](../THEORY.md#384-a-direct-shortcut-for-zero-or-one-quotation) took **32.69 times less**. It re-solved only 341,345 of 30,840,000 cases. A method that handled the hard cases efficiently was slower overall because the easy cases dominate. Restricting the contract to a known minimum price cut the field to 2.42 MB. The direct shortcut preserves the original 35.83 MB in addition to its small table. A warm memory saving and a latency gain are different claims.

## How large did the field get?

At **16,777,216 synthetic positions**, the largest run assigned rates to 33,554,432 potential endpoints. Each row below is one fresh process, including a direct check at the same high price. The direct time solves from scratch. The read time assumes the field and the tree have both been built. The test stresses the numerical algorithm, including deep stacks, without simulating a book of that length or the cost of predicting the input values.

| Pattern | Compile | Build tree | Read | Direct | Returned endpoints | Tree visits |
|---|---:|---:|---:|---:|---:|---:|
| Constant, tied | 175 ms | 122 ms | 0.013 ms | 94.6 ms | 0 | 1 |
| Increasing | 137 ms | 85 ms | 0.015 ms | 101.5 ms | 4 | 5 |
| Late cascade | 163 ms | 114 ms | 0.017 ms | 92.3 ms | 2 | 3 |
| Irregular | 352 ms | 229 ms | 0.648 ms | 97.3 ms | 4,234 | 8,469 |

The irregular query attained the proven upper bound of twice the returned endpoint count plus one. The complete rates, pairing and context arrays occupied 536.87 MB before discarding the latter two. The threshold array alone took 268.44 MB. The tree used a further 536.87 MB. The largest observed process high-water mark was 1.38 GB. On this test the index paid for itself only after repeated queries. None of these times includes the language model.
