# Correcting a missed word twice

**Development experiment, outside the locked study.** The [ferry example](PIER.md) left one error, “had went soft”. Why did the field and the best direct method agree? The [trace](pier-diagnosis.json) showed two failures. The field had no candidate for “gone”. The uncompressed public readout itself slightly preferred “went”. Fixing only the writer could recover the correct states and still lose the word. Giving more time to a fixed list could never include the omitted candidate.

## A public, continuous correction

Let $A$ denote the fitted linear inverse with position correction, centering and row normalization. Let $E$ be the first three public transformer blocks, $v_k$ each ordinary public input vector, $c$ the public mean and $N$ row normalization. Given contextual states $H$, set $x=A(H)$ and

$$
m_i=\sum_k \operatorname{softmax}_k(32\,x_i^\top N(v_k-c))\,v_k,\qquad
x'_i=N\left(x_i+\tfrac14\{N(m_i-c)-A(E(m))_i\}\right).
$$

This estimates the bias of a round trip through the encoder using a continuous mixture of public vectors. At the writer use $x'$ to vote for the region and $x$ for the original signed projections. Those signs retain their original meaning. Use the same hard/soft and rate choices, the same writer objective on states and the old public head, and the same 32-byte header. At the reader apply the same fixed correction to the reconstructed states before predicting words and sending a fresh question to the QA model. The correction is global to this trial, with no fitted document-specific choice. The three public blocks and vocabulary scores incur work at both ends.

A [preliminary sweep](bias-pilot.json) on the 15 earlier development passages and both ferry versions checked six continuous settings and two conditional rescoring rules. All eight gave the same result on full states. The corrected head recovered 9,775/9,775 development pieces compared with 9,772. Region coverage rose from 9,771 to 9,775. This says nothing by itself about the quantized reconstruction. See [pilot](bias_pilot.py), [correction](bias_model.py), [isolated comparison](bias_trial.py) and [raw outputs](bias-trial.json).

## Same cap after serialization

Each version was written independently at 2,048 bytes. Use 32 bytes of header, 562 of region information and 11,632 measured bits for the field and single update, with no padding. Five methods shared the new writer and head. The corrector receives no question. The isolated worker has no passage. In the table, “before” and “after” refer to the original and the edited source. State error is relative Frobenius error in percent.

| Reader | State error before / after | Pieces before / after | Verified before / after | Exact normalized 224 words before / after |
|---|---:|---:|---:|---:|
| Field | 0 / 1.106 | 666 / 666 | 8 / 8 | 8 / 8 |
| Single direct update | 0 / 0 | 666 / 666 | 8 / 8 | 8 / 8 |
| Direct stack | 1.122 / 1.125 | 666 / 666 | 8 / 8 | 8 / 8 |
| Sixteen updates | 1.107 / 1.109 | 666 / 666 | 8 / 8 | 8 / 8 |
| Local plus public lift | 4.008 / 5.343 | 660 / 661 | 7 / 8 | 0 / 0 |

Out of 666 pieces in each version the **old head on the newly reconstructed states still got 665** for the field and one update. It returned “went” even when the states were exact. The new head returned “gone”. All six changed pairs remained verified for the field and one update. Both got all eight 48-, 112- and 224-word windows per version in normalized coordinates. **All raw surface windows still failed.** The same answer and token counts coexist with different embedding errors. One seen source gives no population interval. The result supports the two interventions and supplies no evidence that evolution is required.

The field took 5.08 / 5.17 s to write and 3.50 / 3.53 s to read. A single update took 0.93 / 1.04 s to write and 1.59 / 1.45 s to read. Reader times include eight questions and the new correction, excluding the additional diagnostic old-head pass, whose cost and wall time are in the receipts. Peak process memory was 1,077,510,144 B at the writer and 1,271,349,248 B at the reader. These are shared-machine timings. No new weights were fitted. Shared costs are listed with the [open-question controls](qa-registered.md).

## Limit of literal wording

Under this uncased encoder, two strings that normalize to the same pieces, for instance “Nora” and “nora”, have identical contextual arrays in identical surrounding text. Any fixed deterministic writer seeing only those arrays, purpose and cap must emit identical bytes. A fixed reader given the same question can then output only one original spelling. Incoming information has already been lost. The same equal-prior limit follows for a randomized procedure by averaging its identical output distributions. A universal guarantee on raw case from this encoder alone is impossible regardless of budget. To test full surface preservation change the encoder or explicitly charge any extra source information. The locked panels keep their original definitions.
