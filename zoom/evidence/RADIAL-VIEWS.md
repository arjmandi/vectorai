# Does the static field work better after reading?

[What the field stores](RADIAL.md) · [Choice rule](../RADIAL-VIEWS.md) · [Validation](../results/radial_validation.csv) · [Sealed choice](../output/radial-choice.json) · [Final scores](../results/radial_summary.csv) · [By width](../results/radial_changes.csv)

**The strongest static system missed by 21 complete quotations.** It needed 2,682 among 5,400 views. A model learned to select evidence from the local decay field, read up to sixteen regions and stop as the evidence improved. It got 2,661. Giving the same system all 32 neural replies recovered 2,658. Seeing every forecast did not give the reader a reliable way to recover the missing words.

## What the comparison holds fixed

For each of four static memories train six heads on the same 24 books, including separate forecasts before and after the neural reader is called. The [collector](../experiments/radial_capture.py) computed a shared set of 134,276 distinct question and region pairs across all 100 books. Each tested policy still pays for every input it would need. A paid score can rise by at most two logit units. Unobserved regions keep their original estimates. The solver chooses three nested views at 48, 112 and 224 words. An independent check grades complete phrases against the delivered text, including a check on 22,339 distinct evaluation screens across 712,800 outcomes.

The validation criterion was 700 of 1,440 views. None of the 1,356 settings met it. The predeclared fallback chose the highest score and then the smallest input. The winner got 699, opening one region first and deciding after every observation whether another candidate lay within three units of the highest observed revised score. No test displays entered the choice.

| Method | 48 | 112 | 224 | Total | Joint input tokens |
|---|---:|---:|---:|---:|---:|
| Static and lexical evidence, decide after each | 624 | 885 | 1,036 | 2,545 | 1,158,369 |
| Add the pair field, decide after each | 644 | 907 | 1,061 | 2,612 | 1,198,521 |
| Add flat local signals, decide after each | 637 | 916 | 1,076 | 2,629 | 1,131,784 |
| **Chosen decay field, decide after each** | **656** | **930** | **1,075** | **2,661** | **1,597,205** |
| Decay field, two rounds | 656 | 930 | 1,075 | 2,661 | 1,710,204 |
| Decay field, all 32 reads | 654 | 928 | 1,076 | 2,658 | 9,041,000 |
| Earlier contextual vectors, four reads | 654 | 928 | 1,102 | 2,684 | 1,120,855 |
| Earlier contextual vectors, two rounds | 663 | 941 | 1,121 | 2,725 | 735,660 |

Rows with different adaptive settings have different prices. The chosen rule and the two-round version had identical hit indicators in every view. That does not establish identical excerpt text. Across 156 tested static systems, including every fixed budget, none passed. The best result with no contextual vectors in the [earlier lexical study](SPARSE-VIEWS.md) was 2,613. The new improvement of 48 reflects 210 gains and 162 losses, +0.89 points [−0.22, +2.02]. This exploratory difference allows no clear conclusion about generalization.

## Where did the misses occur?

Against the earlier 32-read contextual result, the chosen system gained 57, 71 and 48 while losing 70, 88 and 93 across the three levels. The largest shortfall was at **224 words**, a net loss of 45 or 2.50 points [−4.06, −1.11]. Overall the difference was −1.39 [−2.74, −0.13]. Relative to the selected flat rule, the decaying field gained 137 and lost 105, +0.59 [−0.26, +1.46]. It also paid for 465,421 more input tokens. Only 2,408 of 10,000 book resamples met both quality thresholds, with seed 201236. These are paired percentile intervals on already studied books.

## What could the same neural input buy?

The [fixed alternatives](../results/radial_winners.csv) include 132 new prefixes and 230 previous ones. The strongest got 2,737, making the stricter floor 2,683. The earlier four-read contextual system was the cheapest qualifying single choice. At exactly 1,597,205 tokens an independent mixture of five and seven reads could expect 2,709.58 hits. At 2,661 hits, a mix of two and four could expect to use only 915,189 tokens. The choices use evaluation outcomes to locate the tradeoff. An actual service would have to select its weights without that knowledge. See [the price comparison](../results/radial_prices.csv) and [mixture endpoints](../results/radial_mixtures.csv).

These figures cover model input to the joint reader, excluding preparation of the book, standalone question encoding and delivery. A new measurement of wall time for a failed replacement cannot establish a saving at the required evidence level. The next controlled comparison keeps contextual information but computes it once for both reading scales.
