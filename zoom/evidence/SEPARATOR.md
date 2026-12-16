# Let evidence change the value of the first answer

**On the same 3,072 synthetic decisions the refined test certified 1,075 of the 1,092 optimal stops, up from 879.** It made zero false assertions. In 17 cases the best test within this family of independent prices was inconclusive even though stopping was optimal. We prove that such a gap is sometimes unavoidable. A good certificate for a model does not establish that the model was right.

[Plan](../SEPARATOR.md) · [Proof and verification rule](../SEPARATOR-PROOF.md) · [Original experiment](CEILING.md) · [Results](../results/separator_exact.csv) · [All rational witnesses](../results/separator_proofs.jsonl.gz) · [Reproduce](../REPRODUCE.md#hd-allow-the-initial-answer-to-lose-value)

## Why the first bound was loose

Suppose only one location can be returned. It has a one-third chance of being the source. Reading it can reveal that it is wrong, but no rival can replace it. In this example reading cannot improve the answer we give. The earlier upper limit credited the current one-third even after a negative result, while still allowing a positive result to raise the value. At a cost of 1/12 it computed an upper value of 5/12. The revised test proves the true value of 1/3.

We use a single number between the two best initial values. If the leader goes unchecked we can still use its original estimate. If the leader is checked, the best **unchecked** answer left has at most the second-best initial value. This lets us reduce the optimistic value assigned to opening that leader, in exchange for a possible increase in the values of the other investigations. The [mathematical condition](../SEPARATOR-PROOF.md#2-what-is-the-strongest-independent-price-test) solves the tradeoff exactly for recognizing a stop under independent lower prices and local transformed rewards.

## Isolating the changes

The same 512 combinations of source, response and payment laws appear at each of six prices. Across them, 1,073 decisions require stopping and 19 include it among tied optima. These are constructed problems with known laws. A certificate means a checkable mathematical upper bound on all future adaptive strategies under those laws. An inconclusive result leaves the decision open.

| Treatment of the initial estimate | Simple lower fee at each site | Joint constraints on fees |
|---|---:|---:|
| Retain its value forever | 747 | 879 |
| Allow evidence to discredit it | 943 | **1,075** |

Both changes matter. Keeping the original joint prices and changing only the treatment of the answer sufficed for 1,068 certificates. Re-optimizing the new stop criterion found seven more. In the revised model the 1,075 certificates represent 98.44% of the possible stops here. This percentage depends on the price grid. At the two highest prices the model certified 885 of 889 possible stops. At the lowest four prices it certified 190 of 203.

| Price | Optimal to stop | Earlier proof | Revised proof |
|---:|---:|---:|---:|
| 0 | 18 | 0 | 18 |
| 1/256 | 21 | 0 | 21 |
| 1/64 | 41 | 5 | 35 |
| 1/16 | 123 | 54 | 116 |
| 1/4 | 383 | 317 | 379 |
| 1 | 506 | 503 | 506 |

### Resolution needed for a decision

At each threshold we compute a worst-case subset score divided by the work in that subset. Its maximum over subsets is convex in the threshold. A supporting line gives a lower bound everywhere. Minimizing the largest lower bound while refining the threshold needed an average of 2.23 subset maximizations and at most eight in this experiment. Each final proof needs only one maximization at the proposed minimum and one or two stored lines. Of 3,072 joint proofs, 741 used two lines. The [verifier](../src/separator.py) also checked all 3,072 proofs with the simpler independent fees.

| Bisections before the midpoint test | Stops certified | Mean width of the threshold score interval |
|---:|---:|---:|
| 0 | 977 | 0.172770 |
| 1 | 1,029 | 0.060763 |
| 2 | 1,052 | 0.026636 |
| 4 | 1,066 | 0.006303 |
| 8 | 1,074 | 0.000380 |
| Exact | 1,075 | 0 |

The [grid results](../results/separator_location.csv) show one more useful decision from solving the threshold exactly after eight bisections. Finer numerical work cannot resolve all 17 remaining cases. For general upper values the mean gap to the true optimum was 0.047922 for the original bound. Adjusting the rewards at the original prices brought it to 0.001205. Using the better of this bound and the feasible scaled prices proposed by the new test brought it to 0.001118. This better bound equaled the optimum 2,350 times. The worst remaining excess was 0.116287. Optimality for a **zero** value of continuing does not imply the best estimate of a **positive** value.

## An explicit failure of the converse

Two candidates have equal probability of being correct and no outside source. Both give a perfect answer if correct. When correct the inspection is positive with certainty. When wrong it is positive with probability 1/2. Under the independent auxiliary law either candidate's strength after inspection is 0 or 1, equally likely. The current strengths are both 1/2. A first observation raises the expected best value to 3/4. The second cannot improve that expected value in either branch. At a fee of 9/32, inspecting one therefore leaves $3/4-9/32=15/32$, below $1/2$.

The tie forces the comparison threshold to 1/2. The two positive-part charges are each 1/4. Their total is 1/2. The joint price lower bound for two checks is only $(9/32)(2-1/2)=27/64$. It cannot cover the required total. The [test](../tests/test_separator.py) checks this example against a direct Bayes decision tree. Stopping is correct, even though no independent-price certificate in the stated class can establish it.
