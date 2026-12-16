# Can an earlier token depend on a later word?

**Yes, in a particular calculation on the pinned local GPU.** In a synthetic test with 97 cached positions, 63 new words and width 128, the first new position put one eighth of its attention on words it should not see. Its own output was then available to the following layers. Using explicit masks removed all forbidden contributions in our tests. We applied the correction to the whole-story reader and its cache-based controls before the first full pilot.

[Checks and audit plan](../TRIANGLE.md) · [Formula](../THEORY.md#594-checking-what-a-cached-token-can-see-without-a-trained-model) · [Tests](../results/folio_triangle.csv) · [Initial discrepancy](../results/folio_implicit_gpu.csv) · [Corrected synthetic check](../results/folio_validate_gpu.csv) · [History](../results/triangle_counts.csv)

## Why it escaped a comparison of two readers

Both the immutable memory and the usual mutable cache could use the same shortcut. Comparing them gave differences below one millionth, even as the difference from a full prompt reached 0.05220. An independently implemented mask with **zero added bias** should leave the answers alone. Its disagreement exposed the problem.

We set queries and keys to zero, made every stored value zero and assigned each incoming word a different basis vector. The direction of each term in the result tells us exactly which word contributed. A word with no permitted path to the answer must contribute zero.

| Environment and mask | Cases with a later word | Largest probability on later words |
|---|---:|---:|
| CPU, implicit triangular rule | 0 of 58 | 0 |
| CPU, explicit | 0 of 58 | 0 |
| GPU, implicit triangular rule | 26 of 58 | 0.234375 |
| GPU, explicit | 0 of 58 | 0 |

These are deliberately chosen dimensions in 16- and 32-bit floating point. The proportion has no interpretation as an error rate on ordinary questions. The combined experiment used MLX 0.27.1, MLX-Metal 0.27.1 and MLX-LM 0.26.2. The [dispatcher](https://github.com/ml-explore/mlx/blob/v0.27.1/mlx/backend/metal/scaled_dot_product_attention.cpp#L25-L47) and [inner loop](https://github.com/ml-explore/mlx/blob/v0.27.1/mlx/backend/metal/kernels/steel/attn/kernels/steel_attention.h#L219-L294) explain why the full key length can be aligned while a cached prefix begins the new words part-way through an unchecked tile. The count from §595 matches every case in this table.

On all twelve synthetic model checks the maximum discrepancy from a direct prompt fell below 0.00000219. The CPU validation file remained unchanged. In a separate [interface check](../results/folio_interface.csv), two real 432-token prompts had identical candidate scores with and without caching. Those two short prompts alone cannot establish equivalence for longer tasks.

## What about earlier experiments?

We inspected every saved call using these two generation programs, including pilots, uncached comparisons and repeated prompts. A request can be affected directly or by keeping an earlier calculation in its prefix. A token position here is inside a fully supplied prompt. The model was never given its withheld reference answer by this condition.

| Study, including pilots | Calls | Direct exposure | Possibly inherited | Either |
|---|---:|---:|---:|---:|
| Expanded passage comparison | 9,887 | 0 | 0 | 0 |
| All sixteen views | 7,456 | 0 | 0 | 0 |
| Progressive reading | 2,960 | 57 | 42 | 97 |
| Short book descriptions | 2,320 | 65 | 59 | 123 |
| Academic summary ladder | 576 | 24 | 0 | 24 |
| Accounts | 192 | 9 | 0 | 9 |
| Short summaries and questions | 300 | 0 | 0 | 0 |
| **Total** | **23,691** | **155** | **101** | **253** |

Three calls qualify both ways. These counts describe **possible exposure**, not observed changes in decoded text. They flag 151 chains for a paired replay. Treat the affected historical generation results as provisional pending that check. The [complete inventory](../results/triangle_groups.csv) separates study, role and resolution. A distinct error in any other numerical operation would need a separate investigation.

The [rotary projection comparison](../src/orbit_first.py) obtains queries and keys directly from first-layer input embeddings and compares them with explicit masks. The [mixture study](../src/seam_first.py) uses these same projections with a separately constructed mask. Neither uses earlier attention outputs from the affected routine. The 30,000-question [quotation trial](COURIER.md) uses a separate encoder.
