# Can an unseen last answer rule out large savings?

The two policies [that shut down](evidence/SHIELD.md) and [that can resume](evidence/RESUME.md) used most of the available reads. How much could a different **valid** policy possibly save? Compute the [lower bounds in §§610–612](THEORY.md#610-how-many-answers-can-possibly-leave-before-the-last-check) on the same familiar streams.

## Assumptions

Keep the same deterministic feedback order, with a choice after every purchase. Require at least one purchase and the return of a purchased address. No later free information is revealed after an early answer. A different last score can win on any chosen set of requests without changing any of the earlier observations or side information. Require the probability bound for all such inputs. The result is conditional on this freedom. A representation that excludes some hidden possibilities could permit better performance.

Use the same overall final discrepancy limit of 1% with failure probability 5%. Compare that promise by itself, the two promises with both checked at the end, and the same two promises with the late group of §603 protected at every prefix. Use the actual number of late members only to **evaluate** the bound on each underlying stream. The reader receives no such information.

## Calculations

- For each of the eight deployments, bound average inspections for all prefix policies. Also restrict the earliest release to the first qualifying depth over all possible states of the original arrival-order controller. Allow any longer read, any checks and any changes of policy after this minimum. This additional constraint includes the two protected comparison rules.
- Use the exact piecewise linear upper bound and the partition recurrence of §611. Check both combined and separate bounds. Take all 36 price combinations in §612 as allowed by the contract. Retain the intermediate charges, the winning prices and exact rational totals. Verify tiny cases by enumeration and compare the bound against every relevant measured expectation from both previous studies.
- Weight requests equally within the four primary sets and within all six transfer sets. Check which lower bounds already exceed four, and how far the measured rules still stand from the lower limits. Do not treat this difference as achievable. No restrictions on a model which obtains its own certified evidence are implied.
