# Vectorai • Can a book be a differential equation?

[Concept brief and answers to the five questions](output/Vectorai-Book-Fields.pdf) · [Offline experiment](output/Book-field-lab.html) · [Formal model and proofs](THEORY.md) · [Original study plan](PROTOCOL.md) · [Reproduction guide](REPRODUCE.md)

**[December 18 recheck of the original claims](ATTRIBUTION-RESULTS.md)** · The generated and exact nonlinear readers selected identical top-three passage sets on every question at 33 nodes. Both lost ten hits to direct weighting. A numerical issue reversed an apparent decoder training benefit. The results below preserve the original measurements.

The original pilot in the parent project fitted a numerical signal and inferred a law from a picture. This study starts with a book and a reader. The key question is which differences between possible stories must remain recoverable after the book and its original activations are withdrawn.

**The strongest positive result is a compact approximation of an attention response.** A separate model can generate a gradient field from equation coefficients. Solving a particular cubic-energy gradient flow gives softmax exactly in continuous mathematics. Storing a fitted approximation of that function took about 1.60 MB per novel across 12 virtual heads. Direct evaluation of the same small memory was faster and more accurate than sampling and solving the field.

**The stronger hypothesis about summarizing a book did not pass.** Coarsening a field did not reliably preserve the important parts. We could arrange for a particular sampling rule to expose progressively finer excerpts by encoding importance in advance. A direct hierarchy yielded the same selections.

## Start with the reader

The PDF and HTML need no installation. Open the HTML directly in a modern browser. It contains precomputed model outputs and both reference and recovered passages for comparison. No external service runs when you change a control.

| Lab view | What to try |
|---|---|
| Find evidence | Choose *Alice* question 18. Switch from reversible identities to inferred words. Then try the attention equation with two and three grid samples. |
| Change detail | Use the first three slider settings to compare excerpts, marked events, actual four-sentence summaries and their citations. Check a sentence against its own passage. |
| Check the field | Toggle between the language model and trained diffusion in the arrow drawing. Compare the terminal states. |
| Test attention | Compare original token queries with twice the question-vector magnitude. Change the state grid for the ordinary question tokens. |

The browser contains results for inspection. The Python reader is independent. A separate [isolation check](results/isolation.json) reconstructed every passage and the 72 recorded rankings in temporary directories without either novel, its source token IDs, teacher activations or evaluation references. Each of the two value channels was tested separately. The shared input vocabulary is needed for the contextual decoder. The reversible branch carries the equivalent of token identities. New questions need the shared encoder only for those questions.

### Read locally

Run from the `bookfield` directory. For a fresh clone, first follow the [installation instructions](REPRODUCE.md).

```sh
source .venv/bin/activate
python -m src.reader alice --preset 18 --count 1 --channel latent
python -m src.reader alice --preset 18 --count 1 --channel lexical
python -m src.reader oz --passage 44 --channel latent
python -m src.reader oz --passage 44 --channel lexical
python -m src.reader alice --preset 18 --ranker attention --nodes 3
python -m src.scale alice 1
python -m src.scale alice 4
python -m pytest -q
```

For a new natural-language question, install the verified MiniLM snapshot with `python -m experiments.setup_encoder`. Both the repository and the portable package omit the pretrained encoder weights. No source novel is needed for a fresh read.

```sh
python -m src.reader alice --question "What remains visible when the Cheshire Cat disappears?" --channel lexical --count 3
python -m src.response oz "What does the Scarecrow want?"
python -m src.response oz "What does the Scarecrow want?" --passages 3 --channel latent
```

The first command returns candidate evidence. The second returns information about a token-by-384 matrix computed by the fitted virtual heads. Add `--save new_response.npy` to preserve it. The third is an experimental route through those responses to an additional coded address index and word reconstruction. It is deliberately exposed even though retrieval was poor. These commands do not call the large language model. The lab shows separately recorded language-model answers.

The reader accepts one-based preset question numbers and zero-based passage IDs. The default `latent` channel intentionally shows the uncorrected 3-bit contextual reconstruction. `lexical` decodes 64 signs per token through the field. `exact` decompresses an explicit tokenizer-ID stream. `--span` selects 1, 4, 16 or 64 consecutive passages per address, never across chapters. `--nodes` controls the velocity grid. `--count` is the output budget. Without a question, `src.reader` uses the book center. Add `--stratified` for one passage per successive region. `src.scale` implements the separate, intentionally layered field with 1, 2, 4, 8, 16, 32 or 64 time intervals.

## What the tests established

The two test novels contain 84,765 normalized WordPieces in 1,063 nonoverlapping passages. MiniLM processes each passage locally. We tested the actual twelve-head last-layer operation inside its passage windows. We also built a **virtual global** extension from those local projections so each query could see every position in one book. This extension is an explicit design choice. It does not reproduce a Transformer that attended to the entire novel at every layer.

| Question | Measured answer | Where to verify |
|---|---|---|
| Is the scalar attention potential exact? | The largest checked discrepancy from direct double-precision attention was under 2.2 × 10⁻¹⁵. | [Automatic differentiation](results/heads.json) and [time integration](results/replicator.csv) |
| Could a second AI draw useful fields? | On 24 cases at 17 nodes, mean root error was 0.000422 for diffusion, 0.000470 for direct regression and 0.719561 for one four-bit LLM prompt. | [Common cases](results/field_comparison.csv), [prompts](data/field_prompts.json) and [answers](results/field_llm.json) |
| Which representation located evidence? | Pooled hidden states and their coded addresses each hit 39 of 72 top-three support sets. The nonlinear field hit 33. A direct weighted score hit 43. | [Rankings](results/retrieval.csv), [question-level outcomes](results/ranks.csv) and [paired differences](results/pairs.csv) |
| What did the literal Q, K, V route restore? | The field closely reproduced local AV. Its linear decoder restored 652 of 4,096 sampled positions. The direct AV decoder restored 656. | [Native heads](results/native.csv) and [probes](results/inversion.csv) |
| Could a different value channel do better? | The 3-bit contextual field restored 71,765 of 84,765 positions. A matched probe without the field restored 73,084. The reversible identity channel restored all normalized tokens. | [Full read](results/full_inversion.csv), [word grid](results/word_grids.csv) and [fingerprints](results/lexical.csv) |
| What happens at a very large grid? | 38,268 independent curves at 65,537 nodes gave 2,507,969,916 sampled velocities per method. The nonlinear equation still hit 33 of 72. | [Stress run](results/stress.csv), [smaller grids](results/grids.csv) and [timing](results/timing.csv) |
| Does coarsening summarize? | With 12 passages per book, 4 of 36 marked events survived at every tested state grid. Programmed time bands exposed 6, 12 and 20 events at 12, 24 and 48 passages per book. Direct indexing matched exactly. | [Fixed output](results/summaries.csv), [nested reads](results/scale.csv), [phase controls](results/phase.csv) and [prose audit](results/narrative.csv) |
| Is the model keeping track of who did what? | Field retrieval answered 195 of 256 mirrored role queries correctly. An explicit role parser obtained 256 using either a field or direct lookup. | [Swap cases](results/swaps.json) and [scores](results/swaps.csv) |
| Could a language model answer the questions? | My AI review accepted 39 of 72 for field search with inferred words, 48 for weighted search with preserved words and 65 with the marked evidence provided. | [Review decisions](results/review.csv), [individual outputs](results/qa_reviewed.csv) and [objective overlap](results/qa.csv) |

### The most promising result and its boundary

Group 512 keys per head and fit the output coefficients to teacher responses for queries drawn from two other books. The following all-head comparisons cover every narrative position. Errors are relative vector norms over the query population. The denominator for the size comparison is the original float16 K and V of the virtual final layer. The source text, other layers, the query encoder, word codes and solver are separate from that comparison.

| Quantity | Alice | Oz |
|---|---:|---:|
| Original keys and values | 55.63 MB | 74.57 MB |
| Fitted memory | 1.60 MB | 1.60 MB |
| Reduction factor | 34.8× | 46.7× |
| Relative error, mean values before fitting | 16.79% | 15.13% |
| Relative error, fitted direct attention | 2.46% | 2.04% |
| Relative error, fitted learned field | 2.89% | 2.38% |
| Field error on question tokens with double magnitude | 20.41% | 17.45% |

See the [all-head audit](results/all_results.csv), [per-head grid sweep](results/all_grids.csv), [matched CPU comparison](results/end_to_end.csv) and [derivation](THEORY.md). For batches of 256 supplied query rows, the fitted learned-field implementation was about 5–7× faster than optimized full attention on this CPU. Optimized direct attention over the fitted groups was about 60–83× faster than the same full baseline. The [first-head controls](results/sketch_controls.csv) show why grouping similar keys matters.

Averaging full virtual-head responses to locate evidence found only 4 of 72 support sets. The fitted field got the same total. Pooled contextual states got 42 in this no-special-token comparison. The main retrieval study includes special tokens, which accounts for the different pooling score. Adding a separately quantized response address index gave 3 of 72. See [the downstream comparison](results/downstream.csv). Matching a function to high precision is useful only if it answers the right question.

## Evidence standards

The [pilot plan](PROTOCOL.md) was written before measuring book retrieval, inversion and overview outcomes. It is a dated local plan, not an external preregistration. The primary architecture uses nonlinear passage ranking. The softmax-preserving gradient, fitted head memory, explicit time bands, extra language-reader evaluations and downstream tests are exploratory follow-ups. No later result replaces a failed primary threshold.

The 72 questions and 36 event windows were authored for this pilot. Markings may omit alternative evidence or count windows that mention only part of an event. Measures on a pair of well-known English novels do not establish population accuracy. The frozen language models may know these novels from pretraining. The short-answer and sentence reviews are my model judgments. There was no independent human assessor. [The reproduction notes](REPRODUCE.md) describe their procedure. [Data and attribution](legal/NOTICE.md) identify the public models and source editions.
