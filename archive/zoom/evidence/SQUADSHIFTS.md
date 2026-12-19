# Can we transfer the one-read result?

**Only two of four new collections passed the quality test. None passed the full test of adaptive advantage.** Pooling 36,419 new questions gave 61.83 answer F1 against 61.94 with eight full reads. That small difference concealed losses in the two difficult groups. At the same one-read allowance the strongest fixed reader reached **62.06**. The right next question is how to recognize a request on which a low-ranked paragraph deserves a read.

[Plan fixed before scoring](../SQUADSHIFTS.md) · [Earlier 30,000 questions](CONDUIT.md) · [Four tests and uncertainty](../results/squadshifts_criteria.csv) · [Rebuild](../REPRODUCE.md#iu-transfer-to-four-new-collections)

## Why this test is different

We used [Miller et al.'s SQuADShifts](https://proceedings.mlr.press/v119/miller20a.html), [version 1.0](https://github.com/modestyachts/squadshifts-website/tree/master/datasets), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original task supplies the paragraph. Here the reader searches every paragraph in the domain, receives no title and gets a single chance to return a quotation with source positions. These scores describe our changed task. Comparing them directly with published results for supplied paragraphs would be misleading.

Remove 1,230 repeated questions within collections and 42 previously encountered ones. Keep all 7,681 distinct paragraphs. Use the same networks, prices, one extra small proposal and hard budget of one full read on average as the previous primary. A separate queue handles each domain. The four panels come from the release. They were unused in developing the policy. Prior exposure of downloaded weights is unknown. The answer keys were used to check file integrity, then kept out of serving, policy selection and validation of the decisions.

## What changed at the same price?

| New collection | Requests | Source in first eight | Eight reads F1 | One-read queue | Best fixed at one | Difference to fixed, 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| Wikipedia | 7,730 | 96.92% | 82.62 | 83.62 | 83.19 | +0.43 [−0.07, +0.82] |
| New York Times | 9,777 | 92.66% | 78.83 | 79.34 | 79.08 | +0.26 [−0.17, +0.67] |
| Reddit | 9,574 | 69.16% | 49.68 | 49.31 | 50.06 | −0.75 [−1.23, −0.33] |
| Amazon reviews | 9,338 | 56.30% | 39.72 | 38.31 | 39.14 | −0.83 [−1.33, −0.36] |
| **Pooled** | **36,419** | **78.06%** | **61.94** | **61.83** | **62.06** | **−0.23 [−0.46, −0.008]** |

Differences are in percentage points before rounding. For each of 10,000 paired resamples, reallocate all four budgets and let the fixed competitor choose a new mixture to maximize F1 with the same allowance. Resample 48, 797 and 413 article groups for Wikipedia, news and reviews. The Reddit release puts everything under one article. We used its 2,033 paragraphs, which may still be correlated. Two of these groups contain just one eligible question. The released numerical totals therefore include two single-request scores per method. They contain no question identifiers, prompts, source text or quotations. The pooled 99% interval is [−0.51, +0.03]. The evidence for a pooled loss is weaker than for the two individual losses. No domain shows a positive lower endpoint.

[Input counts](../results/squadshifts_inputs.csv) · [All 22 rules](../results/squadshifts_summary.csv) · [Equal-work competition](../results/squadshifts_envelope.csv) · [Article resampling](../results/squadshifts_intervals.csv)

## Would a deployment meet the quality requirements?

Each entry below is the change in points from the eight-read comparator. A mean loss beyond one point on any column fails. The two difficult groups contain the annotated paragraph in the eight but rank it fourth or worse by retrieval or by the word locator. They can overlap.

| Collection | F1 | Right paragraph | Low retrieval F1 | Low locator F1 | Least qualifying fixed work |
|---|---:|---:|---:|---:|---:|
| Wikipedia | +1.00 | +1.94 | +5.09 | +9.06 | 0.981 |
| New York Times | +0.51 | +1.91 | +5.95 | +11.33 | 0.971 |
| Reddit | −0.37 | +1.56 | **−4.37** | **−6.97** | 1.516 |
| Amazon reviews | **−1.41** | +0.40 | **−4.08** | **−5.77** | 1.464 |
| **Pooled** | **−0.11** | **+1.44** | **−1.36** | **−1.71** | **1.262** |

Wikipedia and news also passed the stricter lower-percentile checks. Both already have fixed mixtures meeting all four observed requirements for **less than one** full read. Even a policy which had perfectly preserved quality at one read could not have attained the twofold goal here. It would have needed at most 0.491 and 0.485 respectively, using rounded limits.

The last column solves a separate problem. Give the 6,346 fixed choices full knowledge of the grades to choose their mixture, then draw the choice independently of the request. This is a lower limit on expected work **within this menu** at the four observed targets. A trained score may still determine a fixed-depth reader's order. A common mixture needs 1.2624 reads pooled. Letting each domain choose its own mixture and insisting on all four observed targets per domain gives 1.2429 on average. The [certificates](../output/squadshifts-mixtures.json) bound these optima from both sides. The old independent reader with the best pooled F1 among the 22 measured rules reached 63.13. It spent 1.804 reads plus its other work.

[Reference levels](../results/squadshifts_reference.csv) · [Quality and work](../results/squadshifts_decision.csv) · [Minimum costs](../results/squadshifts_minimum.csv) · [Shares](../results/squadshifts_shares.csv)

## Where do we lose the answer?

**Retrieval determines the possible sources.** Of 11,378 wrong paragraph choices, 7,990 had no annotated paragraph in the eight. The other 3,388 missed it despite its presence. When absent, queue F1 was 4.16. Repeated words and defensible alternate answers can score even from an unannotated source. With the source available, F1 was 78.04 against 78.02 for exhaustive reading. A diagnostic that knows the correct address and always reads that paragraph reaches 86.61 on those requests.

**Missing the important purchase is the clearest issue on difficult queries.** Among 1,190 low-locator requests, the queue paid for the correct paragraph on 522 and retained its address on 380 of those. Another one returned the correct address without buying it. The fraction buying the right paragraph was 78.05% on Wikipedia and 69.80% on news. It fell to 36.63% on Reddit and 30.14% on reviews.

| Cases, as a contribution to the whole group's F1 change | Low retrieval, 2,519 | Low locator, 1,190 |
|---|---:|---:|
| Did not pay for the annotated paragraph | −8.08 | −11.00 |
| Paid for it but chose another paragraph | −1.95 | +0.06 |
| Paid for it and kept that address | +8.67 | +9.23 |
| **Total** | **−1.36** | **−1.71** |

Each row adds the actual differences against the eight-read baseline for those requests divided by the entire group size. The decomposition is descriptive. Buying a specific new paragraph may alter the answer and displace another useful purchase. Knowing the annotated address in advance on the low-locator cases would give **72.59 F1** with one full read, versus **29.97** in the real queue and **31.68** in the exhaustive vote. More paid replies alone are insufficient when the vote chooses the wrong one.

**The new proposal still helped the earlier queue.** At the same one-read budget the gain was +0.215 F1 points [+0.084, +0.354]. Changing the allocation contributed +0.147 or +0.196 depending on which change came first. The remainder came from the returned quotation. A better version of the original system can still lose to a simple fixed choice.

[Where the points went](../results/squadshifts_stages.csv) · [Ideal information diagnostics](../results/squadshifts_ceiling.csv) · [Crossed changes](../results/squadshifts_effects.csv) · [All moves](../results/squadshifts_transitions.csv)

## How much work did this take?

The primary bought no full read on 14,532 requests, exactly one on 14,772 and multiple on 7,115. It used 6,964,791 full input tokens, about 191 per question. All 36,419 proposals were charged separately. The experiment physically recorded all 291,352 potential full replies first. The policies could see only each answer they paid for. The earlier menu reproduced every one of 276,495,220 known decisions before this test.

The [device capture](../src/squadshifts_device.py) shares layer nine of the encoder for the 96-coordinate locator and 64-coordinate word codes. It uses MLX half precision, stores 8-bit document codes and retains character positions. The separately recorded small readers use the earlier implementation. Grading compares delivered words. Even if the same source address is bought, different batch padding in a live trial can change that reader's scores. The collection recordings used 236.51 MB of indexes, 30.64 seconds writing them and 1,137.18 seconds retrieving candidates and recording all full replies. These figures pay for the complete research record. They are **not a measured adaptive service time**.

The [scheduling comparison](RELEASE.md) had a first failure of its two-fifths shortcut on reviews. It proposed two incorrect purchases. The certificate identified the problem. Two extra calls restored the reference result on the recorded replies. Including correction took 72 rounds across the collections, down from 192. The guaranteed rule needed 95 rounds with no extra purchases. A one-third shortcut took 87 rounds and incurred no correction here. Only the guaranteed policy has that property by construction.

[Recorded work](../results/squadshifts_device.csv) · [Menu parity](../results/squadshifts_parity.csv) · [Decision audit](../results/squadshifts_audit.csv) · [Synchronization](../results/release_shift_summary.csv) · [Live cost plan](../QUEUE-LIVE.md)
