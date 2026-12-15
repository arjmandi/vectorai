# Can we compile **every** level of a quotation without reading the passage again?

[Endpoint model](ABSENCE-FIELD.md) · [Reader decisions](ABSENCE-DECIDE.md) · [Proof](THEORY.md#379-one-field-for-every-quotation-price)

**Starting point.** The writer learns opening and closing rates along a sentence. A previous fixed decision could be stored for each named property including the decision to withhold. We now ask for all solutions as the price per quotation changes. The first Python check passed 51,660 small comparisons with a conventional two-state solver. We have seen the aggregate results of the earlier readers. No measurement of this new compilation on real examples is available at registration.

## What a level asks for

For each paid quotation add the learned log score of its start and its end, each relative to the same endpoint at the null position. Subtract the same price per quotation. Charge every quoted fragment even when two touch. The empty answer has score zero. Solve for any set of disjoint nonempty intervals, breaking ties in favor of omission of the last differing endpoint. The original form of the answer still needs source coordinates and the text. Prices may be negative. A subsidy can encourage an implausible number of short quotations.

Output **two** fields. The first selects exactly the endpoints of the optimum at any price. The second keeps the smallest nested word display containing all words ever quoted so far as the price decreases. Old words lost by the optimum are context only. Report how often this distinction matters, both on a fixed screen sequence and through every attainable transition. Include an example of a negation lost by a split. Never treat a numerical approximation as a reason the model should change the proposition it asserts.

## Numerical tests

- Check every combination of three-valued opening and closing weights through at least five words, including repeated scores, many prices, and degenerate cases. Use an independent exact-integer solver, an enumeration of every interval set at smaller sizes and strict traceback. Include finite binary32 edge cases comparing exact rational sums against neighboring binary64 prices, widely separated powers, zeros and subnormals.
- On actual neural fields compare the compiled decision against an optimized direct recurrence. Report disagreement, including at ties and extreme prices. Verify raw **boundaries**, the claimed protected union and reversibility back to source coordinates. Check the original calibrated answer rule on the regenerated fields. Run the new linear calculation at up to at least a million words, including a long surviving stack and a long cascade of cancellations. Report time and peak storage separately.
- Measure costs at one and multiple display changes, including compilation and output, for both a fully general record and the smaller record supporting a declared price range. Include a direct maximum recursion and strong direct alternatives. A result for the readout after neural encoding is distinct from a service saving. Timings for the full initial service and for revisiting a stored result must stay separate. Exact agreement is the main numerical endpoint. Treat timing curves as descriptive.

## Language tests

Take the unchanged ten open folds with 120,000 occurrences of the [Levy task](ABSENCE.md) and 11,390 fixed-property questions. Use the existing set model throughout with no new training. Compare

- The previous refusal cut, then the best positive-score collection or best single quote if none has positive score. Also keep the single-phrase-only control.
- The uniform price decoder on a common schedule $+8,+4,+2,+1,0,-1,-2,-4,-8$ in log-score units and at the earlier refusal cut. Also evaluate the price selected by maximum official F1 from the nine fixed prices and that fold's cut on the existing development (or fixed-property selection) split. Resolve ties by the highest price. Choose without access to new test grades.
- A second independent fee for **additional** values, retaining the original refusal decision and at least one quote on every accepted request. Select the fee on the same nine-point grid plus the single-phrase control, with the highest price winning ties. Always retain refusal on the same inputs. Compare selection of a set to the earlier positive-score decision. The model and the information it received are identical across the comparison.

Report exact word-set F1, correct answers, negative rejection, the fraction of multi-value requests recovered in full, disjoint fragment count and evidence changes. Include both the one-price and two-price variants even if one clearly fails. Use 5,000 paired resamples of the 120 properties, reusing property weights across both appearances as before. Four planned contrasts in open F1 are the new two-price selection against the previous decision, single-only and new one-price choices, and the one-price choice against the previous decision. Adjust those intervals using Bonferroni. Additional comparisons are descriptive. This follow-up on known data can diagnose a representation problem. It cannot certify a new state of the art.
