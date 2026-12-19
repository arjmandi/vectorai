# Can repeated words help each other?

**Development result.** Changing which directions were measured at each occurrence made recurrence useful. With fixed region coding at 12 bits per position, evolution recovered 4,774 of 5,451 choices. The strongest independent row model recovered 4,569. Six direct transformations recovered 4,773, and a matched-cost Euler calculation recovered 4,775. This does not distinguish an advantage of continuous evolution. Paying fewer bytes for region order helped far more.

[Development table](turn-development.csv) · [Settings](turn-settings.csv) · [One passage per packet](turn-dev/) · [Numerical audit](turn-audit.json) · [Frozen next test](turn-registered.md)

## Why try different planes at each position?

The [earlier diagnostic](drop-development.md) found 148 errors on repeated directions but just 27 errors with a correctly decoded copy elsewhere. Consider a region with likelihood vector $L_i$ at each site. If two rows in the same region have proportional likelihoods, swapping them preserves the law and the initial state below. By uniqueness their marginals agree at every time. A common per-row decision must be identical. Their true choices can differ. This is a restriction on the discrete stage, before the final contextual lift.

We tried two interventions, keeping the region stream and rate unchanged.

1. Restrict each row to a different public subset of 32 or 16 planes. A stable position-based seed is common to all documents. Under the scheduling rule a masked plane receives a neutral probability. This encourages different observations but sacrifices good planes. [Results with five prior strengths](repeat-pilot.json).
2. Keep all 48. At each position, permute the coordinates with a fixed generator, replace every pair by its sum and difference, and divide by $\sqrt{2}$. Repeat zero, one or three times. This orthogonal change preserves the full measurement energy. The signs available for purchase and their information can change. The deployed [implementation](turn_planes.py) uses unscaled sums for signs, public integer centers in units of 1/1,024 and a fixed-point inverse scale for scheduling. Plane selection uses the prefix of paid signs. [Rotation grid](turn-pilot.json).

The same public seed and position order are available to all competitors. No seed or hidden permutation is fitted to a passage. Choosing the transform costs a header field. The reader needs the paid regions and the signs. The writer projects continuous contextual inputs, never the target labels.

## An exchangeable prior and a directed field

For every region separately, put a Dirichlet prior on the possible public directions. Its mean $\pi$ is the normalized smoothed NewsQA frequency and its total concentration is $\alpha$. Each site has likelihood $L_i(a)$ from measured signs. The simple exchangeable model treats latent directions in a region as conditionally independent given their shared prevalence. It is an assumption. Two numbers in the same region may describe opposite sides of a comparison.

Let $N(v)=v/\sum_a v_a$ and $b=\alpha\pi$. The [field](repeat_law.py) has a vector for each directed pair of distinct sites in a region. Initialize $m_{j\to i}(0)=N(L_j\odot b)$. Then

$$
\dot m_{j\to i}=N\left(L_j\odot\left[b+\sum_{k\ne i,j}m_{k\to j}\right]\right)-m_{j\to i},\qquad
q_i=N\left(L_i\odot\left[b+\sum_{j\ne i}m_{j\to i}\right]\right).
$$

All sums stay within the region. The reverse message is omitted from the update. Each derivative uses the evolving distributions. This is a different law from the earlier pooled minimum measurements, the offset means, and the full-attention equation. The shared lift maps $q_i$ to either its highest-probability public vector or its weighted vector and runs the three public self-attention blocks to recover the contextual states.

**Existence and direction.** On the product of simplices the positive prior keeps each denominator bounded away from zero. The smooth normalized update points into the simplex at the boundary and preserves total mass. A unique solution therefore exists to the requested finite depth. For three distinct sites $k,j,i$ and a live direction $a$, the derivative from $m_{k\to j,a}$ to $\dot m_{j\to i,a}$ equals $L_j(a)(1-T_{j\to i,a})/Z$, where $T$ is the normalized target and $Z$ is its denominator. The reverse derivative vanishes. This is asymmetry in the ambient message coordinates. In the 377-byte example the measured forward and reverse entries were 52.383005 and 0, with predicted forward 52.383396. The audit perturbs one coordinate and uses a one-sided difference.

**An exact limit.** A singleton has no messages. A pair's outgoing targets have an empty sum and equal their initial conditions. Thus every such row is stationary. One direct accumulation produces its exact continuous answer for any positive depth. In fact for a pair the other site's observation alone changes the Dirichlet predictive mean to $(b+N(L_j\odot b))/(\alpha+1)$. Applying $L_i$ and normalizing gives exactly the same result. A test of evolution must include groups of at least three. In the four isolated examples 738 of 1,102 positions are in groups of at least three. The dynamics can also be ineffective when many more positions qualify.

**A stronger direct alternative.** With more sites, the message approximation need not equal exact Bayesian inference. For a subset $B$ of sites let

$$
v_B(a)=(|B|-1)!\,b_a\prod_{i\in B}L_i(a),\quad w_B=\sum_a v_B(a).
$$

Let $F(\varnothing)=1$. For a nonempty set $S$, fix a site $j\in S$ and sum $w_B F(S\setminus B)$ over $B\subseteq S$ containing $j$. This enumerates each partition of $S$ once by starting with the block of $j$. To see why it integrates the prior, expand the Dirichlet moment for any fixed assignment. For each label, the rising factorial $b_a(b_a+1)\cdots(b_a+n_a-1)$ is the sum over partitions of its $n_a$ sites of $\prod_B (|B|-1)!\,b_a$. Induct by adding a site either as a singleton or into one of the existing blocks, with total insertion weight $n_a$. The common denominator depends only on the group size. Sum over labels of each block to obtain the recurrence. The marginal of site $i$ is $\sum_{B\ni i} v_B F(S\setminus B)/F(S)$. The code checks this against [independent enumeration](test_drop.py). The direct method uses this computation through size nine, then a 24-update half-relaxed fallback on larger groups. The exchangeable posterior is exact only where enumerated, under the stated likelihood model.

## Where the gain came from

The figures below count discrete first-stage directions on the same 20 development passages. They do not measure verified answers. Every cap includes 32 header bytes and the rounded-up payload. The [summarizer](turn_summary.py) resamples 16 source groups 10,000 times and reselects both best fixed settings in each draw. Intervals are exploratory. The [CSV](turn-development.csv) also gives simultaneous checks for 24 comparisons and separate results for independent rows and Euler.

| Change | Rate | Field | Best direct | Paired field gain, pp [95%] |
|---|---:|---:|---:|---:|
| Restrict planes | 12 | 4,646 | 4,650 | −0.07 [−0.40, −0.02] |
| Restrict planes | 13 | 5,245 | 5,244 | +0.02 [−0.17, +0.06] |
| Rotate planes | 12 | 4,774 | 4,773 | +0.02 [−0.10, +0.16] |
| Rotate planes | 13 | 5,278 | 5,279 | −0.02 [−0.11, +0.04] |
| Rotate planes | 16 | 5,450 | 5,451 | −0.02 [−0.03, 0] |
| Also adapt region coding | 12 | 5,271 | 5,274 | −0.06 [−0.62, 0] |
| Also adapt region coding | 13 | 5,415 | 5,417 | −0.04 [−0.13, 0] |
| Also adapt region coding | 16 | 5,450 | 5,451 | −0.02 [−0.07, 0] |

With the best rotation at rate 12, the field fixed 324 positions and broke 65 compared with its own local rows. Against the best independent setting the gain was 3.76 points [1.60, 6.10]. With the best adaptive stream, it fixed 84 and broke 13 at that rate. The direct one-pass update fixed 83 and broke only nine.

The [adaptive coder](turn_range.py) shortens the region stream using only already decoded counts. At position $i$ its predictive weights are a fixed prior of mass 32, 128, 512 or 2,048 plus region counts in the preceding $i$ positions. Integer cumulative frequencies reserve one count per region. Choose the shortest actual encoded stream from these four, the fixed model and ten-bit packing, with the choice paid. [On development](turn-range.json), region bytes fell from 5,462 to 4,729. The 733 B saved bought 5,864 more signs. None of the three rates can credit evolution for this advantage.

## What happened on real questions?

The [four isolated trials](turn-rehearsal.json) use a shared frozen reader with the [independently fitted choices](turn_write.py) specified in the next protocol. These are individual examples at different rates. There is no population interval. Error is centered relative root squared error. The strongest direct can differ by endpoint. The question columns include answer text, annotated range and the correct pieces at that range.

| Passage, bytes | Field error | Best direct error | Verified field | Best direct verified | Full-state verified |
|---|---:|---:|---:|---:|---:|
| [0, 419](turn-dev/000-12.json) | 23.476% | 23.379% | 3/5 | 3/5 | 3/5 |
| [1, 377](turn-dev/001-13.json) | 16.226% | 15.065% | 11/20 | 13/20 | 12/20 |
| [4, 508](turn-dev/004-16.json) | 0% | 0% | 0/25 | 0/25 | 0/25 |
| [7, 623](turn-dev/007-12.json) | 22.871% | 21.789% | 0/2 | 0/2 | 0/2 |

Only passage 1 had an exact 48-word view with evidence, one each under the field and the best direct method. Neither had any exact 112- or 224-word view across the four. Eightfold RK4 refinement on these field packets changed zero choices, final pieces or graded question records. Maximum change in an individual probability was 0.0000912 or less. Only two first-stage winners across the four field packets differed from one direct accumulation on that same geometry. Numerical refinement does not explain the missing answers.

**Two wrong words, one lost relationship.** In passage 1, the question asks whether Tyler or Clayton had more passing yards. The full states and independent row reader answered Clayton. The field chose Tyler. It missed four pieces overall, versus five for the row reader. A [grader-only intervention](turn-audit.json) tried all 16 subsets of the four field repairs. It got the verified answer exactly when both “tables” was changed back to “yards” at position 15 and the comma back to “He” at 90. No single correction worked. This equivalence applies to the tested replacements on this passage. No oracle repair is available at deployment.

The direct reader also gained an answer the teacher missed in a comparison of Clayton and Clark. Across all 32 subsets of its five errors the direct answer was verified precisely when the incorrect “meant” at position 137 **remained** in place of “caught”. Restoring the correct verb lost that verified answer. That is one reason to report survival and newly gained answers separately from total accuracy.

**The writer had a better option.** A [replay of all six paid choices](turn-lesion.json) for each of four readers found two measurement settings that retained the passing-yards answer. Four of the six field packets succeeded, with two hard and two soft lifts. The selected rotated soft packet gave three signs to the pronoun and assigned 99.91% mass to the comma. It failed. An unrotated soft packet gave six signs there and assigned 96.54% mass to the correct “He”. That packet retained all 12 teacher successes and added the accidental thirteenth answer. Its writer loss was 0.046066 against 0.045197 for the chosen packet. This is a failure of the trade-off in the selection criterion, even with no rate or model change. The same six-step direct method displayed the same trade-off. The intervention uses labels only to diagnose the choice and cannot select a packet for an unseen question.

At 377 B the field paid 32 B for the header, 190 B for regions and 1,240 signs. There was no padding. Its writer took 0.555 s and its isolated read including 20 questions took 1.800 s. The independent row reader used the same categories and took 0.478 and 1.774 s. The common encoder took 0.022 s. Peak process memory was 1,457,127,424 B for writing and 1,405,960,192 B for reading on an M1 Pro CPU during concurrent work. [Shared costs and direct quantizers](RELATED.md) are separate. The [registered study](turn-registered.md) tests three caps on all 261 reserved passages.

## What can a writer change without seeing a question?

In passage 1, use the squared state distortion divided by centered energy, plus $\lambda$ times the fraction of winner disagreements with the inverse of the input states. The two leading soft fits have losses

$$
L_{\rm original}=0.02248119+5\lambda/212,\qquad
L_{\rm rotated}=0.02632873+4\lambda/212.
$$

Their order changes at $\lambda=0.81568$ to five decimal places. This is [calculated from the unrounded scores](confidence-probe.json). The registered weight of one favored the rotated fit. State distortion alone chose the original geometry. A separate proposal replaces the count by mean negative log mass of the full-state choice. That penalty was 0.04987 versus 0.05640. The worst individual penalties were 3.45 versus 8.17. Both log rules selected the packet preserving the relationship. Brier and linear probability penalties each kept the failure. The six-step direct control made all the same selections. The [probe](confidence_probe.py) diagnoses one development case and cannot establish the better policy on other passages. The [frozen protocol](turn-registered.md) is unchanged.

## Reproducibility

A [fresh fit](turn-replay-refit.json) reproduced 49 of 52 packet byte strings and 50 complete answer traces. All three changed packets were neural controls. The 12- and 13-bit learned weights differed after retraining. The resulting answer counts with evidence were unchanged. The refit's shell launcher had been edited while it was running and returned a parsing error after its final freeze printed. The per-packet audit independently validated those receipts. A [clean end-to-end rerun](turn-replay-repeat.json) then completed normally and again matched 49 packet hashes and 50 complete answer traces. [Restoring the archived weights](turn-replay-restored.json) in a new directory reproduced all 52 packet hashes, all 52 state errors and all answer traces, with the original protocol digest. [Instructions](REPLAY.md#recurrence-study).
