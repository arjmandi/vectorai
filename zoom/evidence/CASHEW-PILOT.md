# Can the adaptive reader run from a collection and new questions alone?

[Experiment](../CASHEW.md) · [Unmarked inputs](../results/cashew_inputs.csv) · [Serving code](../src/cashew_run.py) · [Independent checks](../results/cashew_pilot_audit.csv) · [Changes from replay](../results/cashew_pilot_drift.csv)

**Yes on the 17-question engineering pilot.** Two fresh index builds and independent deliveries produced the same private trace, including every answer location, probability, decision and bill. The reader bought 13 full reads in five rounds. Ten questions received a full read, including two that needed more than one. The other seven were answered at their single compact location. All 17 returned literal, correctly located words. Answer correctness was outside this engineering test.

## What enters the reader?

A collection of 2,177 unmarked passages, 17 distinct questions and the generic checkpoints. The input package contains only the two lists of strings. A separately reconstructed [40,125-byte calibration file](../results/cashew_parameters.csv) contains the means, scales and coefficients for the 80-column opening rule, and two sorted training score distributions. The first-queue training inputs, previous observations and answer keys are absent. The compact forecasts share one document encoding with the search index. Each question pays for retrieval, location forecasts at eight candidates and both compact answer models at one of them.

[Building and reopening](../results/cashew_pilot_clock.csv) took 14.506 seconds. The index occupied 311,120,677 bytes, including 252,511,744 bytes for the contextual states and normalized vectors. These additions accounted for four fifths of storage. Serving the 17 requests took 1.465 seconds, including 0.953 for preparation, 0.360 for the two compact forecasts through bidding, 0.140 for full reading, and 0.012 for scheduling and formatting. The synchronized outer interval was 15.971 seconds, plus 0.152 seconds for generic assets. The device was also running another experiment. This tiny cold pilot neither compares speeds nor supports scaling these times to 10,000 requests.

## What was independently verified?

- The first and second compact predictors visited the same 2,386 passage tokens. The second paid for 4,080 slots with padding. The full reader used 2,069 active tokens and 2,768 padded slots in its 13 calls.
- A one-at-a-time allocator used just the purchased observations and agreed on every action and decision. Two independent full readers supplied 26 comparisons of decoded positions and scores at the actual payment batch shapes. All matched. Direct enumeration of permitted spans gave exactly the reported peak probabilities.
- Comparing the sealed result to a previous all-candidate archive is a different test. The 136 addresses, blended probabilities and all ten compact decoding rules' locations agreed. Every one of the 17 opening bids changed, by at most 0.000814. Of 1,360 input features, 595 differed. All 13 purchased locations returned the same words but each full score vector had at least one difference, up to 0.0215. The corresponding peak probabilities changed by up to 0.000948. This comparison combines encoder and batching differences and cannot identify one cause.

[The larger trial](../CASHEW-CHECK.md) fixes the live budgets and opening shuffle. A [separate audit](PECAN.md) will charge the extra observations needed by the article resamples after live answers are sealed.
