# Can 448 bytes carry the successful 512-byte measurements?

**On the first development excerpt, yes.** The field and a single direct update both recovered 320/320 first choices from 448 B. The [earlier field](state-results.md) at the same rate had changed “not” to “never” in “his rendition was not released until 1992”. The new packet restores “not”. The savings come from coding predictable observations. Neither an exclusive field recovery nor a population gain follows from this one example.

[First pilot](sign-pilot.json) · [Coding and restoration](sign_packet.py) · [Exact interval](sign_interval.py) · [Scheduling and weights](sign_stream.py) · [Packet tests](test_sign_packet.py)

## What is transmitted?

Use the [checked embedding writer](front.md) to create the full set of continuous angular measurements allowed at 512 B. The 512 B candidate is temporary writer work. Keep one 448 B packet. Its first 32 B pay for the method, geometry, dimensions, region coding option, number of expanded signs and integrity checks. Ordered coarse regions use the same bytes as before. Some of the remaining bits are sent literally. The rest select a point in a binary probability interval. No token ID, private state, location list, answer or free copy of the large record is retained. The coarse regions and measurements are strongly lexical and can distinguish individual vocabulary entries. This is a form of vector quantization with entropy coding.

For this first source the original 512 B cost 32 B for the header, 252 B for regions and 1,824 sign bits. In one 448 B layout, 544 sign bits remain literal. An interval index of exactly 768 bits carries the next 1,280 signs for the field, the single update, frozen forcing and every tested recurrence except the independent prior. The prior carries 848 additional signs, expanding to 458 B and 307/320 correct pieces. With a 512-bit index, the field and the single update again carry all signs. The prior expands to 454 B, with 305 choices correct. All 16 pilot packets were written to disk and decoded. Their expanded bytes were compared with the original prefixes. This was an in-process development pilot.

The common writer took 0.897 s. At a 768-bit interval the field spent 0.324 s extra on coding and 0.590 s on restoration through first choices. One direct update spent 0.185 s and 0.290 s respectively. Peak process RSS was 788,938,752 B. No new weights were fitted. These times omit the final public lift and question head.

## How can the decoder know which plane was measured next?

The original [angular schedule](angular_planes.py) depends on the paid groups, fixed integer tables and previous signs. Its decision at each step is available to the decoder before that step's sign is known. The [streaming implementation](sign_stream.py) replicates the same ordering and thresholds. [Tests](test_sign_stream.py) check signs and offsets under different batch sizes. The probability model for coding a sign is independent of the scheduling rule.

Given the common literal prefix, the [coupled reader](cavity.md) or one of seven direct rivals supplies masses $q_{ia}$ over public candidates $a$ for position $i$. Use a normalized mixture of conditional Bernoulli predictions. If a scheduled projection has public response $z_{ia}$ and cut $c$, let $p_a=\sigma(48(z_{ia}-c))$. Predict $P(b=1)=\sum_a w_a p_a/\sum_a w_a$, then multiply $w_a$ by $p_a$ for a one or $1-p_a$ for a zero and normalize. Update only that position. The hidden alternative is shared across its signs. The deployed implementation rounds the masses at scale $2^{22}$ and probabilities at scale $2^{16}$ with positive support for either sign. Integer arithmetic after the initial probabilities prevents drift. The restored measurements have a separate checksum. Floating-point calibration and scheduling assumptions still require compatible shared assets and kernels.

In this experiment the coupled law runs on the initial prefix, then once more at the completed endpoint. While decoding the entropy stream only local evidence weights change. No continuous model is trained to approximate a solver.

## Exact fixed-cap stopping rule

For a width of $B$ bits there are $2^B$ possible integers $k$. A path of $t$ binary measurements corresponds to a half-open interval $[L,R)/2^{16t}$. Begin at $[0,1)$. For an integer mass $f$ for a one and $M=2^{16}$, split at $ML+(M-f)(R-L)$ in the next denominator. A zero takes the lower interval and a one the upper. The reader can reproduce the split before deciding which child contains $k/2^B$.

The smallest possible index is $\lceil 2^B L/2^{16t}\rceil$. It works exactly when it lies strictly below $2^B R/2^{16t}$. Descendant intervals are subsets, so failure cannot reverse later on the same path. Save the longest feasible byte-aligned prefix and its smallest index. The original measured count field is repurposed for this count. The decoder rejects a noncanonical index. Induction on the shared decisions recovers all signs of the selected prefix. [Exhaustive small tests](test_sign_interval.py) compare against rational arithmetic.

For a fixed prefix length, an interval of width at least $2^{-B}$ always contains a grid point. A smaller interval can also contain one by alignment. A negative spare-bit estimate is possible, as for the prior on this example. The exact length charge is still $B$, including unused capacity. This is a coding claim. It gives no guarantee of exact reconstruction from a shorter path.

## What the probabilities predict

[Diagnostic lengths for known targets](sign-price.csv) · [Raw target checks](sign-price.json) · [Actual sign estimates](sign-law.csv) · [Per-record observations](sign-law.json) · [Paired uncertainty](sign-estimates.csv)

First inspect the surprise of the correct alternatives as a diagnostic only, never as the transmitted stream. Then [evaluate](sign_law.py) the log probability of the actual measured suffix using a shared hidden candidate at each position. The measured sign order is adaptive, but conditioning on past observations determines the next index and cut. Along a realized path the product of conditional probabilities can therefore be grouped by position and marginalized independently for this fixed-prefix model. The resulting ideal binary lengths omit finite probability rounding and the grid alignment above.

| Interval bits available | Mean ideal field bits | Best direct, eight phase steps | Field advantage, bits | Paired 95% | Records within estimate, field / direct |
|---|---:|---:|---:|---:|---:|
| 256 | 304.69 | 294.85 | −9.84 | [−18.85, −2.93] | 12 / 12 |
| 512 | 485.46 | 475.83 | −9.63 | [−18.41, −2.76] | 12 / 12 |
| 768 | 722.42 | 706.60 | −15.83 | [−28.50, −4.00] | 12 / 14 |
| All after regions | 1,307.95 | 1,286.04 | −21.91 | [−65.49, −3.35] | 12 / 14 |

Each row covers the same 20 development versions, in five source quartets. The last row has 1,300 bits available on average and a separate cap per version. Even when the mean fits, slack from one document cannot pay another's excess. Use 10,000 paired source resamples, seed 214714, reselecting the best of seven direct programs per draw. The linked intervals cover all 32 diagnostics across four slopes, four budgets and two outcomes. Slope 48 was chosen on these development examples.

**Next test.** Independently try literal-only, 256, 512, 768 and all-remaining-bit layouts for every method. Minimize state error before asking a question and keep one record. Verify the exact recovered sign prefix and score both readers in isolation with the [forward-checked projection](state-results.md). Include the strongest earlier measured direct controls. This remains a development comparison.
