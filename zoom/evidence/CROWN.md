# Can we choose a quotation without enumerating half a trillion intervals?

**Yes, once the forecast of how many answers exist is known.** For a field of $n$ pairs of opening and closing scores we proved an $O(n\log^2(n+1))$ search with linear working storage in exact arithmetic. It works for arbitrary finite scores in this specific model. A different forecast can require another search. Every supported display price for the same forecast uses the same winning answer.

[Question](../CROWN.md) · [Proof](../THEORY.md#527-why-two-candidate-starts-can-exchange-first-place-at-most-twice) · [Code](../native/crown_tree.hpp) · [Previous obstacle](CHORD.md)

## Why it works

Hold the end of a proposed quotation fixed and compare two possible starts. Move the end across the passage. In our model the two starts can change order **at most twice**. That is a statement about one exact source address. It uses four possible counts of disjoint answers, with all counts of three or more grouped together. No assumption of smooth input scores is necessary.

We can keep a short list of winning starts over a range of possible ends. Merge two such lists, finding the switches by binary search. A separate linear calculation for a fixed positive minimum charge finds all the quotations that could merit additional space. If any of those items or silence already reaches the minimum charge, the special search for first place can be skipped.

## How far did we push it?

We reached **one million positions** for all nine synthetic families, including the smooth concave case where each of the 500,000,500,000 intervals had previously survived. The following counts are measured on that concave field.

| Assumed number of intervals | Pair score evaluations including comparisons | Additional slope comparisons | Longest list of winners |
|---|---:|---:|---:|
| Ordinary, with no count override | 11,066,432 | 0 | 1 |
| Exactly one | 11,066,432 | 0 | 1 |
| Exactly two | 18,415,846 | 0 | 384 |
| At least three | 11,066,432 | 0 | 1 |
| Equal weight on the three nonempty classes | **23,570,196** | **18,638,356** | **386** |
| Mostly one | 29,519,168 | 15,864,695 | 2,420 |
| Mostly three or more | 22,239,404 | 19,048,696 | 384 |

The [independent price search](../results/crown_prices.csv) on that field also tested 5,999,993 tree positions, evaluated 1,999,993 pairs and kept two rows at minimum charge 0.20. The [full measurements](../results/crown_queries.csv) force every winner search even if the price check would allow skipping it. The ordinary and exactly-one forecasts also have a simpler one-pass solution using just one candidate per end. This shortcut agreed on all 144 synthetic comparisons. Counts here do not include writing neural scores, serving text or reading a million-token input with a model.

## What carried over to text?

On [1,574 MultiSpanQA training-reserve questions](../results/crown_real.csv), with seven count forecasts per question, the winning exact interval agreed with the previous reader on **11,018 of 11,018** comparisons. All **44,072** price decisions agreed, including order. The test uses the same previously computed MiniLM scores as the previous address study. This measures agreement on quotation selection. It supplies no additional labels about whether those quotations answer the question.

At the chosen floor, the special search could be skipped on 10,594 of the 11,018 forecasts, or **96.15%**. That would reduce its pair score evaluations from 13,377,656 to 647,690. The above-price table held 6,413 rows across the reserve, compared with 6,661 in the earlier menu. The earlier method already covered **all** count forecasts without requiring additional endpoint scores. On this material it can still be preferable to keep the 248 extra rows. A worst-case computational improvement does not imply a cheaper repeated service.

## Did rounding pick the wrong address?

The [integer check](../results/crown_integers.csv) used the same search tree on 13,020 exact problems, including 2,045 with tied best answers. It matched direct enumeration throughout. There were 662 two-switch comparisons, so assuming one switch would be unjustified.

At ordinary floating-point precision, [126 small synthetic comparisons](../results/crown_dense.csv) found two different first-place addresses but all 504 ordered displays agreed. In both cases the affected addresses were already in the price table. A [follow-up](../CROWN-PRECISION.md) established what happened using positive rational and integer bounds.

* At 64 positions, the first word was uniquely best by about $5.21\times10^{-19}$. The tree preferred the last. The [independent verifier](../results/crown_certified.csv) refused to decide at 16 decimal places, then certified the first word at 20.
* At 256 positions the two end words tie exactly by reflection. The earlier address wins under the declared convention. Additional digits alone could never prove this tie. The tree again preferred the last word.

The verifier used 194 and 715 range bounds respectively and checked three individual leaves in each case, in addition to the proposed answer. The [exhaustive high-precision reference](../results/crown_precision.csv) used 2,080 and 32,896 pairs. Its address columns identify one interval attaining the largest lower bound. Only rows with `unique=1` certify a unique leader. The reflection check resolves the 256-position tie separately. These targeted repairs apply to the specified log scores and forecast. They do not certify every floating-point operation on the million-position fields.
