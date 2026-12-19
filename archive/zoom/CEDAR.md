# Can a field of possible replies decide whether a question is worth another read?

[Earlier decision rule](POOL-VIEWS.md) · [Reading cost after accelerating search](evidence/SPRUCE-LIVE.md) · [Why keep both fits?](evidence/BIRCH-CROSS.md)

The earlier rule always buys one region. Then it compares the score of the best reply with that of the next unseen region. A new alternative starts with a different question. If the reader could see one, two or several more replies, how much might the best available answer improve? Include the option of buying **nothing**, even at the beginning. Preserve the earlier book, question, reply and phrase models. We study which observations to request.

## A model of the possible information

Use the original one-pass Bekko reader with 32 candidate regions from the [stored comparison](POOL-REPORT.sha256). Prior and observed scores define a temporary probability distribution over the locations of one useful piece of evidence. The score for a paid location is capped at its prior plus two units as before. Use a temperature to allow for miscalibration. The toy problem gives one unit for identifying that location and recovering the evidence, and a fraction of that if its region was never read. Previous replies set the current scores. Anticipate future replies by a family of hypothetical observations drawn from a drifted diffusion. This model never obtains the actual next reply early. After paying, use the actual reader to update the scores and predict the display as usual.

A region's hypothetical observation at unit time has unit noise and a positive drift if it is the useful region, a negative drift of the same size otherwise. The difference in the two means measures the assumed separation. Observe a bin of that scalar, using nested intervals with equal probability under a standard normal. At one bin no location information arrives. At 2, 4, 8, … bins the location likelihood ratios become more informative. An additional useful refinement is that seeing the region can help find the exact words even if the right location was already obvious. We model this with the credit given to a correct but unread choice.

The [knowledge gradient](https://people.orie.cornell.edu/pfrazier/pub/CorrelatedKG.pdf) gives a precedent for estimating value from the expected best decision after measurement. [Margin-gated cascade reranking](https://arxiv.org/abs/2611.38368) and [retrieval budget allocation](https://arxiv.org/abs/2606.29959) motivate the comparisons with fixed counts, mixtures and permuted budgets. We study the decision to read a region when its current estimate can still support a quotation even if we decline to read it. The conditional law and single-useful-region objective are deliberately simple. Their optimal policies need not be optimal for the actual neural reader or for the three evidence widths.

## Primary comparison

Use only the original signed numerical records and fixed-prefix grades to choose counts and evaluate excerpts. No new calibration on evaluation books. For each policy the implementation must be replayed as a causal reader with a callback that releases only observations that have been bought. Never use a future input length, text label, score or grade to make a stopping decision. The selection objective is the count of words in the neural reader's tokenization including repeated question inputs. The paid token count can be evaluated after stopping. Count a purchase as one unit inside the planning problem. Use the actual, possibly unequal, input costs in the final evaluation.

Consider these decision families with a maximum of eight reads.

1. Choose the most valuable prefix net of its price and buy it in one batch.
2. Use the same rule to decide whether to pay anything. If yes, buy the highest-prior observation, replan once and buy the remaining prefix in a second batch.
3. Replan after each reply, looking ahead over all remaining prefixes. Commit only to the first read if a positive number is preferred.
4. Use the same feedback loop but look ahead only one step.

At each decision prefer the shortest prefix among equal net values. Fit no additional weights. Set the main resolution to eight bins. Vary temperature over 0.75, 1 and 1.5, drift separation over 1, 2 and 3, unread credit over 0.90, 0.975 and 1. Prices are 0.001, 0.002, 0.003, 0.004, 0.005, 0.0075, 0.01, 0.0125, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.06, 0.08 and 0.10 per region. Choose one rule per family and a primary rule over all four by the first of the following criteria that distinguishes them.

- At least 700 complete matches on 1,440 validation views in the 16 validation books. If none pass, prioritize the largest number of matches.
- Least actual joint input. Then most hits, fewest total rounds across questions, and the order of the four families and parameters above.

Seal the selection before evaluating the 60 books. These books have been used many times. This is a new intervention on a familiar benchmark. Report the full sensitivity to 1, 2, 4, 8, 16, 32, 64 and 128 bins for all four validation winners without changing the price or any other parameter. Compare with the original validation winner, the two-round transfer, each of 33 fixed counts, the updated teacher with the same weights and different fitted heads, and the earlier fixed cost frontier. Shuffle budgets among the questions in each book 10,000 times for the primary policy, keeping the per-book count histogram. Report the changes in both match count and token count. A shuffle is a diagnostic of allocation, not an alternative with identical token costs.

## Proof and evaluation

Prove optimality of the static ordering and compute the expected maximum without enumerating all response sequences. Check those identities against enumeration on small discrete cases and against the continuous Gaussian solution for one observation. Check that refinement increases expected utility in the planning model. The same guarantee does not apply to observed hits or chosen depth. Bound the opportunity with perfect foreknowledge of each question's grade at all prefixes. Keep all 5,400 evaluation views and resample whole books together 10,000 times with seed 201247. Use seed 201248 for the shuffles.

Use the original 2,682 floor and the stricter floor within 54 hits of the best fixed score or the original exhaustive reference, whichever is higher. Compare unpadded joint tokens against fixed counts of the original reader. When including all 1,418 earlier fixed choices with different neural sizes, price the principal multiply-accumulates per input as in [the smaller-model study](BIRCH-VIEWS.md). Compare the most favorable expected fixed mixtures at equal work, at the same achieved evidence and at each floor. Recompute floors and mixtures in each book resample. Seek both a positive lower bound at the same cost and a lower ratio at least two at the stricter floor, with no missing comparisons and a lower quality bound of at least −1 point at both floors. A cost result in these units cannot establish a service speedup. Any later time claim must include planning, fresh calls and delivery against the strongest available fixed service on the same machine.
