# Can we cut both story memory and question work?

**We crossed two different thresholds with different readers.** A single-pass writer used 30.02 times less space and scored 39 of 66. Its ready speedup was 1.44×. Of all the readers that doubled ready speed, the most accurate scored 34. The original, full-size cache scored 44. Including the time to write the story, no competitive method halved the bill.

[Question and reference differences](../MATCH.md) · [Plan](../MATCH-TRIAL.md) · [Numerical investigation](MATCH-DRIFT.md) · [All 43 readers](../results/folio_mixed_summary.csv) · [Each story](../results/folio_mixed_frames.csv) · [Local errors](../results/folio_mixed_heads.csv) · [Prior study](FOLIO.md)

## Which information went into the memory?

The model read a story and saved the keys and values it normally uses for each word in each layer. We kept the first sixteen and last eight positions. Across the 288 key-value heads we also kept an average of 192 interior positions. Three choices matter.

- **Where the probes come from.** We can ask the full model to read the story a second time. We can also save a sample of its layer inputs on the first reading and rotate the query coordinates to likely future positions. In this pilot the recorded and unrecorded versions of the complete story produced identical keys and values. No reader saw the question during writing.
- **Which words to keep.** We can give every head the same budget, follow a published allocation or compute one from the attention energy in this story. Positions are ranked separately within each head. Two heads can keep different parts of the text.
- **What to fit.** A retained word's extra log weight changes its competition with the question. Its value controls the message passed on when selected. The local comparison with [Attention Matching](https://arxiv.org/abs/2602.16284) uses the fast highest-attention, repetition-only variant, with the original relative allocation as a comparator. We also try a regularized value displacement and fit changes under a rotary displacement of half a token. The public schedule could have seen related data. This is a local implementation of one variant, with the differences [listed here](../MATCH.md).

We reran the original **43 readers** on four training stories with 27,974 prefix and 6,088 question tokens. There were 2,838 full question calls. The earlier stopping attempt and the shortened interface check contribute no score. The earlier pilot on these same examples is a diagnostic comparison on overlapping observations. We froze the new panel before opening its grades. The choices highlighted below include exploratory leaders on this training panel.

## What changed when we varied the writer?

Correct and agreed are counts out of 66. Hard counts correct answers among 31. KL measures divergence from the original distribution over the four letters in natural units. A lower value means a closer match to that distribution. Write covers all four stories. Read covers all 66 separate questions with the story already prepared.

| Writer | MB per story | Correct | Hard | Agreed | KL | Write, s | Read, s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Eight-token header | 1.18 | 32 | 14 | 37 | 2.816 | 1.41 | 26.05 |
| Original cache | 1,031.23 | 44 | 20 | 66 | 0 | 118.84 | 40.75 |
| Four-bit cache | 290.03 | 44 | 20 | 66 | 0.040 | 119.05 | 42.23 |
| KeyDiff | 31.85 | 31 | 15 | 37 | 2.477 | 119.28 | 26.51 |
| Highest peak on rereading | 31.85 | 35 | 18 | 42 | 2.306 | 305.64 | 26.51 |
| Reference, equal counts | 32.10 | 32 | 14 | 44 | 2.126 | 343.19 | 26.75 |
| Reference, public allocation | 33.15 | 33 | 16 | 35 | 2.389 | 366.61 | 28.32 |
| Same keys, relative fit | 33.15 | 35 | 16 | 49 | 1.384 | 316.98 | 28.27 |
| Same keys, angular fit | 33.15 | 35 | 16 | 49 | 1.360 | 326.53 | 28.30 |
| Energy allocation, relative fit | 33.50 | 34 | 17 | 48 | 1.515 | 315.36 | 28.00 |
| **Single pass, energy allocation** | **34.36** | **39** | **16** | **51** | **1.402** | **135.46** | **28.24** |
| Single pass with angular selection and fit | 34.42 | 37 | 15 | 49 | 1.448 | 154.51 | 27.92 |

**The single-pass reader** corrected four mistakes of the original and introduced nine. Its four story scores were 12, 8, 11 and 8, against 10, 10, 12 and 12. It took 163.69 seconds including setup, versus 159.59. With the same distribution of future questions and costs it would reach time parity at about 22 requests per story. We measured 16.5. Even an unlimited number of requests would only amortize the fixed cost. The ready speed remains a separate limit.

**The matched comparison** is more informative about the fit itself. Holding the selected keys and allocation fixed, moving from the public reference to the relative fit lowered KL on every one of the four stories. It increased agreement from 35 to 49. Adding the angular term then lowered mean KL from 1.384 to 1.360, with no change in the number correct or agreeing. The first-request relative error in the angular response fell from 12.48% to 12.05%. At a different, single-pass allocation, changing both selection and fit to include angular information lowered accuracy. These comparisons do not support a universal advantage for derivatives. Every reference solve used the requested procedure without falling back.

## What happens if we keep only a few question states active?

The same 32.10 MB story memory, written from forecast probes with an angular fit, served each row below. It kept the 192 highest peaks in each head, in addition to the protected ends. A one-position continuation updates the last question word while still giving it keys and values from other positions where indicated. This comparison uses a different writer from the single-pass energy allocation above. The speed denominator is always the ready native reader of 40.75 seconds.

| Upper-layer calculation | Correct | Agreed | KL | Read, s | Ready speed |
|---|---:|---:|---:|---:|---:|
| All question words, all layers | 31 | 47 | 1.618 | 26.73 | 1.52× |
| Immediate decision at layer 24 | 21 | 29 | 1.890 | 17.86 | 2.28× |
| Keep story but omit earlier question words | 13 | 21 | 2.300 | 18.35 | 2.22× |
| Copy states after layer 24 | 34 | 43 | 1.062 | 18.76 | 2.17× |
| Predict from current state | 32 | 48 | 1.079 | 18.81 | 2.17× |
| Predict from state and change | 32 | 48 | 1.073 | 18.83 | 2.16× |
| Predict, continue on four words | 32 | 48 | 1.316 | 19.61 | 2.08× |
| Predict from layer 20 | 30 | 30 | 1.273 | 16.19 | 2.52× |
| Predict from layer 16 | 17 | 14 | 2.032 | 13.58 | 3.00× |

Using state and change at layer 24 reduced the error of predicted normalized states from 65.76% for copying to 50.32% at identical inputs. A predictor with just today's state reached 50.35%. The more elaborate method matched five more original letters than copying but answered two fewer questions correctly. Including writing, it took 158.05 seconds, a speedup of just 1.01×. It does not satisfy the cost or quality requirement.

The simple exact-arithmetic shortcut at the final layer of the full model preserved every choice. The largest score change was 0.25. It took 39.95 seconds to read after setup, a 1.02× speedup. It illustrates how a theorem about an unchanged mathematical result can coexist with a numerical difference.

## Which numbers can be trusted?

The original native and immutable controls agreed exactly on every letter score. Four extra uncached prompts, the first per story, took 120.69 seconds versus 2.38 for those same requests against a ready native cache. The answers and scores matched. That 50.76× difference shows why the relevant baseline already has its story cached. The regular measurements used pretokenized requests on one local GPU. They exclude one 0.58-second shared model load and post-run diagnostics. They charge each deployment for all the writing steps it would need. Storage counts the physical reusable tensors including grouping indices, padding, weights, quantization data and any prediction maps, excluding the common model and diagnostic buffers.

The [original numerical failure](MATCH-DRIFT.md) reproduced. Compared to the primary public grouping, removing padding moved at least one score by more than 0.5 on **all four stories**, changing two decisions in total. Padding every head to its layer maximum also exceeded the threshold in every story, changing three decisions. These are overlapping comparisons. The primary reader was held fixed. The same three groupings were evaluated in full. See the [first](../results/folio_mixed_check_0.csv), [second](../results/folio_mixed_check_1.csv), [third](../results/folio_mixed_check_2.csv) and [fourth](../results/folio_mixed_check_3.csv) checks.

The [bounded fit trial](../BARY-TRIAL.md) will repeat the grouping test with each suffix placed first in physical memory. The [early decision study](../VELOCITY-RULES.md) asks which questions can stop early while the others keep all their words. The 86 development stories remain separate.
