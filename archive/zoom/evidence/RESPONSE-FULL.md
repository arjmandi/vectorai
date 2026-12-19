# Can we blame compression for missing the passage?

[Question](../RESPONSE-FULL.md) · [Calculation](../RESPONSE-FULL-RUN.md) · [Controls](../RESPONSE-FULL-CROSS.md) · [Original compact comparison](RESPONSE-AUDIT.md) · [All outcomes](../results/response_full_ranked.csv) · [Paired uncertainty](../results/response_full_effects.csv)

**Restoring the original attention operation on both sides found evidence for 4 of 406 questions.** The same simple hidden-state average as before found 231. With unrounded passage vectors the comparison became 10 against 232. The operation and choice of similarity score can fail together even if no information was lost fitting a smaller record.

## What was restored?

We used the identical four novels, 537,196 source positions, 10,912 question positions, 12 heads and 9,058 paragraph addresses. The encoder has already read short blocks. Its final projections are fixed. For every position, let its query attend to **every original key and value in the book**, including the position itself for source tokens. This is the original virtual global attention operation. A transformer run end to end on a book can produce different features.

There are two points where compression might have mattered. The writer averages attention responses to the source tokens to obtain an address for each paragraph. The reader averages attention responses to question tokens to get a search vector. They meet in a cosine score. We replaced either or both sides by the exact uncompressed operation. Whenever one or both use a compact record, we kept the four existing writers and either direct evaluation or the original 33-node generated grid. In a fully compact method the two sides always use the same writer. Each method knew which novel it could search.

## Does changing either side help?

| Question has a marked paragraph in the first three | Four bits | Float32 | Centered float32 |
|---|---:|---:|---:|
| Compact paragraph, compact question, range over 16 methods | 4–7 | 10–12 | 6–9 |
| Compact paragraph, exact question, range over eight | 4–7 | 10–12 | 8–10 |
| Exact paragraph, compact question, range over eight | 4–5 | 9–10 | 5–7 |
| **Exact paragraph, exact question** | **4** | **10** | **7** |
| Average original hidden states instead | 231 | 232 | 212 |

Precision labels refer to the paragraph address. Exact attention uses the original stored binary16 projections in binary64 arithmetic. With both sides exact, increasing the passage precision again to binary64 changed no top-three set with or without centering. Centering subtracts the book's mean paragraph vector from both query and passage before normalizing.

| Endpoint | Full operation less hidden-state control, points | Paired 95% by question | Paired 95% by book |
|---|---:|---:|---:|
| Four-bit addresses | −55.91 | [−60.59, −50.99] | [−59.64, −51.67] |
| Float32 | −54.68 | [−59.36, −49.75] | [−57.55, −51.46] |
| Centered float32 | −50.49 | [−55.42, −45.57] | [−57.23, −45.66] |

The four-bit comparison changed every top-three set. All four full-attention successes also worked with the hidden-state control. The reverse happened 227 times. [By title](../results/response_full_books.csv), the full operation found a supporting paragraph for 1 of 120, 0 of 89, 2 of 77 and 1 of 120 questions. Only one of the 105 four-source questions had *any* support in the top three and none had all four among eight. We used 20,000 paired within-book question draws and 10,000 paired book draws. Four familiar titles offer limited evidence about transfer.

**What about a perfect selector?** Adding the 17 new four-bit choices to the 184 compact rankings raised the [answer-key maximum](../results/response_full_bounds.csv) only from 14 to 15. Across all 269 finite choices including unrounded versions the maximum was 21. The [earlier all-grid limit](GRID-LIMIT.md) of 16 concerned a different set, the four-bit compact records at every uniform resolution. It did not include full attention or unrounded addresses.

At **48, 112 and 224 words** the full field-free reference operation with four-bit addresses completed 0, 0 and 1 entire evidence sets. The hidden-state average completed 13, 26 and 47. Even a perfect selector among the 201 four-bit alternatives could get only 0, 0 and 4. We kept the 406-question denominator although only 24, 81 and 176 whole evidence sets could fit even with their locations supplied. [All allowances](../results/response_full_budgets.csv).

## Why small approximation error can be deceptive

Within each book consider the sum of squared lengths of the vectors used to decide between passages. It splits exactly into a shared mean and variation about it. With full attention the shared component accounts for **97.81%** of paragraph energy and **98.90%** of question energy. For hidden states the corresponding figures are 21.99% and 38.78%. A predictor that repeats the same book mean everywhere would capture most of the first measure without distinguishing a single paragraph.

In the fixed derivative-trained record evaluated directly, paragraph approximation error was 2.21% relative to the whole response but 14.93% relative to the variation between paragraphs. Packing the unit directions of the exact full responses produced 11.81% error relative to their total, or 80.39% relative to their spread. The hidden-state control had similar total rounding error at 11.97% but only 14.03% relative to its spread. [Energy accounting](../results/response_full_pooled.csv) separates approximation of the operation from packing its outputs.

The concentration helps explain why errors measured against the whole response can look small. It does not explain the retrieval failure by itself. Subtracting the common vector still found only seven supports. This test leaves open other ways of representing or reading the information.

## Work and numerical checks

* [The complete computation](../results/response_full_teacher.csv) involved 874,547,378,040 source-to-source and 17,939,941,176 question-to-source attention pairs per pass. One CPU thread took 4,627.84 seconds for the main numerical operation and 4,793.06 seconds for a second pass in a different order under concurrent work. We did not store the full square matrices. These costs exclude other stages.
* Blocks of 64 rows used normalization after the value product, while blocks of 96 normalized first. Maximum coordinate discrepancies were below $7.4\times10^{-14}$. Both passes reproduced the earlier [title score](../results/response_full_mass.csv) within $1.5\times10^{-13}$. The first interrupted export exposed a missing digest in the temporary metadata for one head. We retained the failed metadata separately and checked that a corrected export reproduced the numerical data. The [sealed code](../RESPONSE-FULL-CODE.sha256) validates the digest before accepting a head.
* Both orders [reproduced the forecasts](../results/response_full_forecast_check.csv) for 101 variants and the earlier [48 overlapping cases](../results/response_full_replicated.csv). We rechecked source order, address codes, earliest display allowances and word counts. The public aggregates reproduce the grades.
* Across all four books, [resident coefficient and address costs](../results/response_full_components.csv) for this comparison were 826,872,192 bytes at full size and 3,336,576 bytes at compact size, a 247.82-fold difference. These totals consist of 825,133,056 or 1,597,440 bytes of keys, values and optional biases plus 1,739,136 bytes of addresses. The hidden-state comparison needs those addresses and no book keys or values for its ranking. Shared models, mapping to source words, source storage and training costs are separate. A savings on an operation that misses nearly every answer is insufficient to recommend it.

**Decision.** Stop trying to fix this passage score by better approximation of the same average. A compact writer may still be useful if the preserved responses carry the *distinctions* a reader needs. The [same-question edit test](../SCOPE-PAIR.md) asks this separately.
