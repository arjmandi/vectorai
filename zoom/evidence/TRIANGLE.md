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

## A wider diagnostic

For each offset within a tile we tried lengths just below, at and above the boundaries. Each count includes a specific width, prefix length, suffix length and arithmetic precision. We included bfloat16 alongside float16 and float32.

| Shapes and device | Trials | Cases with exposure | Positions exposed | Cases after correction |
|---|---:|---:|---:|---:|
| [Grid on CPU](../results/triangle_grid_cpu.csv) | 3,870 | 0 | 0 | 0 |
| [Same grid on GPU](../results/triangle_grid_gpu.csv) | 3,870 | 405 | 10,512 | 0 |
| [Shapes from actual requests on GPU](../results/triangle_grid_gpu.csv) | 34 | 10 | 315 | 0 |

The model-shaped check used 32 query heads, eight key and value heads and width 128. It took up to two final-chunk dimensions per family in each exposure group, then removed duplicates. The test read the first head of identical synthetic heads and checked every suffix position with independent basis values. The mask formula agreed on both the number and the location of every affected position. The explicit correction also matched the permitted uniform weights to within one percent in relative units.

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

Three calls qualify both ways. These counts describe **possible exposure**, not observed changes in decoded text. We subsequently repeated all 151 flagged chains. The corrected results below supersede the affected generation scores. The [complete inventory](../results/triangle_groups.csv) separates study, role and resolution. A distinct error in any other numerical operation would need a separate investigation.

The [rotary projection comparison](../src/orbit_first.py) obtains queries and keys directly from first-layer input embeddings and compares them with explicit masks. The [mixture study](../src/seam_first.py) uses these same projections with a separately constructed mask. Neither uses earlier attention outputs from the affected routine. The 30,000-question [quotation trial](COURIER.md) uses a separate encoder.

## What changed when we repeated the requests?

**129 of 253 flagged answers changed.** The original control reproduced all 600 archived strings and generation lengths in the replay. On the corrected branch only the precise calls predicted to expose a position received an explicit triangle. Earlier computations could still carry a correction into later turns. The 347 additional calls needed to reproduce the histories and intermediate steps all retained their original answers. These are counts of trimmed output strings. They include pilots.

| Study | Replayed calls | Flagged | Changed text | Changed length |
|---|---:|---:|---:|---:|
| Progressive novel views, main | 193 | 94 | 48 | 35 |
| Progressive novel views, pilot | 7 | 3 | 0 | 0 |
| Additional novel questions and concise replies | 256 | 123 | 52 | 34 |
| Academic summaries | 126 | 24 | 20 | 17 |
| Legal accounts | 18 | 9 | 9 | 9 |
| **Total** | **600** | **253** | **129** | **95** |

[Replay method](../TRIANGLE-REPLAY.md) · [Control and token counts](../results/triangle_replay_all.csv) · [Scoring method](../TRIANGLE-SCORE.md) · [Changes by metric](../results/triangle_effects.csv)

A check with fresh inputs in the first 76-question wave gave four answers per question. Before correction, cached and fresh generations differed on 17 of the 304 answers. After correction, the 16 differences with a predicted exposure disappeared. The one remaining difference was on the 1,024-word view outside the diagnosed cases. The correction does not establish exact equality on every input. [Paired cache comparison](../results/triangle_cache.csv)

## How did the conclusions change?

- **Semantic zoom.** The expansion test with a concise instruction now passes the three adjusted word-F1 comparisons. The original implementation passed two. Across 228 questions the effect of 1,536 versus 256 words rose from 3.189 to **3.518 points**. The first generation panel still showed little average improvement and the independent meaning check still falls short. [Corrected results and full resampling distribution](TURN-REVISED.md)
- **Academic papers.** On the 96-paper comparison the length-directed generator's three ROUGE-L scores became 28.89, 25.85 and 22.05. Its mean went from 25.56 to 25.60. The selected nested quotations retained an advantage of **7.08 points** [5.07, 9.10] on this sample. The other instruction was unchanged. These are controls for [the larger extraction study](LADDER.md). The extraction results themselves do not use these generations. [Paper comparisons](../results/triangle_papers.csv)
- **Legal accounts.** On the short view of 96 accounts, unstemmed ROUGE-L went from 25.46 to 25.34. The change was −0.12 [−0.29, +0.04]. The tiny view did not change. The short replies matched 241 of 476 reference number occurrences, up from 232, while the number produced rose from 603 to 616. They matched 145 of 250 years, up from 140. These counts do not verify that a number was attached to the right event. [Aggregate counts](../results/triangle_ratios.csv)

We reproduced the original scores for all 3,848 novel answers and controls in these panels, 576 academic summaries and 192 legal answers. We evaluated 91 changed cases with the original semantic models on both branches. The largest numerical change in any diagnostic on an unchanged control string due to rescoring was below 0.0000006. Other stored values were retained. All output archives and original timers remain unchanged. The two branches share some computation. The replay does not give a new service time.
