# Can we compile the easy and hard quotations separately?

[Earlier timing and scale](evidence/RATES.md) · [Earlier pricing rule](RATES.md) · [Shortcut for zero or one answer](THEORY.md#384-a-direct-shortcut-for-zero-or-one-quotation)

This is a response to an observed bottleneck. A general tree could skip huge portions of an artificial array. In the 30,840,000 actual question and price combinations, a direct shortcut for zero or one result had to restart the underlying algorithm just 341,345 times. It beat every compiled field we measured. We have seen the performance and sizes of all these inputs.

## A faster control

Derive the exact optimum at one price as an online update. The two best prefixes, one with an unfinished quotation and the other with no open quotation, can differ only at the last event. Keep that event pending. A transition that accepts the opposite endpoint commits the pending one. Nothing earlier will change, even if the remaining source is unknown. This eliminates the traceback table. It also permits a numerical comparison using just the sum of two binary32 weights, avoiding cancellation against a very large accumulated score.

## A different layout

Keep the first two critical prices and the first pair together on each row. When these suffice, write the two coordinates speculatively into output space and advance the counter only if that pair is active. When the second price is exceeded in the downward direction, either emit directly from the compiled array or re-solve only that row with the online algorithm. Test both. A compact version receives a declared price floor. It may keep only the endpoint events present at the floor. A direct competitor can do the same, retaining the original weights of those events and solving again. Give each that same opportunity.

## Decision and checks

Use the complete 120,000 occurrences of the [recorded request](RATES-CLOCK.md). Each clock starts with raw learned scores and an index of rows. Return one prefix count per row and every active endpoint in the original order at each price. Keep the 257-price schedule, one price at a time. Repeat five times on one CPU thread in varied orders and compare all output digests with the earlier results. Include the first, third, ninth, 33rd, 65th and final price counts. Use medians of total times across passes, including preparation. Report bytes retained. Also include an adversarial order of independent fees for different rows at each step. The reader receives only the current vector of prices. Recheck this second schedule against individual full-field scans.

Compare the following systems.

1. The earlier two-threshold shortcut and the best field implementation for each access contract in the earlier [table](results/rates_test_profile.csv), measured again for the common price.
2. The new one-price method alone. Also test a direct decision table for the easy cases with a fresh one-price scan on other rows.
3. Compute the critical prices and store the special directory. Compare that with re-solving on demand, in separate groups with and without a price floor. For the restricted contract the price floor is −2.
4. Use small exact tests at critical prices, both their immediate floating neighbors, empty rows, subnormals, extreme separations and exact ties. A valid method must agree on every boundary and reject out-of-contract requests.

The primary clock is 257 successive prices including construction. The aim is at least 2× against the fastest equivalent direct method. Also show ratios against the previous leader and simple recursion, whatever the new controls achieve. The heterogeneous-price workload tests a different contract. The follow-up measures a deterministic computation under repeated use of the same scores. There is no language-quality or new-neural-inference claim.
