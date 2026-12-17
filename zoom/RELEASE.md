# Can we reach the same reading decision in fewer rounds?

[What the reader did](evidence/CONDUIT.md) · [Earlier schedule](CAPACITY.md) · [Question and quality targets](PROTOCOL.md)

A synchronous reader waits after releasing a group of independent requests. Moving a purchase into an earlier group is safe when we can show it will still be needed after the other replies arrive. Otherwise, a guessed purchase can displace an important late source. Keep a separate receipt for any work spent correcting such a guess.

## Contract

Use the frozen primary `span_queue` and the full budget of one passage per request on average. Reuse its first offers, paid replies, search rule and final vote. Model calls are replayed through a metered function. Cross-check all final purchase masks, within-question sequences, bills and word codes with the original decisions and a separate sort over all possible depths. Count a wave of calls as **one round** no matter how many batches the device would actually need. Report counts below 32 calls, complete bill, changed answers, rounds and the time of the host replay. **This is a concurrency test.** Only a subsequent experiment on a live device can measure a total time improvement.

Use the five familiar queues independently. They contain three 10,000-request samples, 10,570 SQuAD development requests and 3,000 AdversarialQA requests. No score, difficulty flag, reference, unbought answer or address of a future purchase enters the scheduler. The original score and cost results are known. Additional trials on new domains, if run, use the same frozen choices, without changing the new-domain quality test.

## Schedules

* **Original.** Reserve every remaining slot of earlier questions before admitting a head. The rank along a question can only decrease. Always complete the original schedule without extra reads.
* **Bound.** Respect the same limit and exact decision. For an unseen successor ignore prospective harm, retain all known posterior mass, remove the next address optimistically and grant each remaining address the chance of beating the current best answer. Simulate the most favorable possible removal order. Admit all visible heads guaranteed among the best remaining purchases. Compare each bound with the actual chain independently after service.
* **Geometric.** Try the most valuable visible two fifths of the remaining budget each round, rounding up. This is the primary speculative alternative. It has a predetermined number of rounds for a given budget. Check after the last round whether the full queue agrees. Compute lower and upper bounds on displacements without seeing any more replies. Also test a second version that buys the missing calls to recover the exact original selection, charging every call including discarded guesses.
* **Alternatives.** Repeat with a one-third or one-half fraction, with two fifths or one half but no more than eight rounds before checking, and with an even pace over eight rounds. Use a single simultaneous release as a stress test. The tests of equality and upper and lower bounds include the unsuccessful cases. A corrected schedule with extra calls fails the one-read contract even if the answer is exact.

The first schedule and the guaranteed bound were developed on 432 and 3,072 design questions. The bound took 33 rounds against 43 on the latter. An offline calculation on that sample tried fractions from 0.35 to 0.70 and horizons from 6 to 24. A half fraction with eight rounds happened to match there. Two fifths left more room for later purchases and recovered the selection when given twelve rounds. These trials informed the choices above.

## Measures of success

The guaranteed scheduler must never exceed its allowance and must recover every logical decision for every admissible response. The speculative schedule succeeds on a particular queue without correction only with an exact final certificate. Seek a twofold reduction in rounds with complete agreement. Report the correction cost separately. A smaller host workload, a smaller passage count and a shorter wait between groups of purchases answer different questions.
