# Reproduction guide

This is a research snapshot, version 2026-12-13. The first PDF and tide study are separate. The package here includes all reader coefficients and a standalone lab. It excludes the original per-token activations, pretrained language-model weight downloads, caches and Python environments. Use the included [source manifest](data/sources.json), [model manifest](data/llm.json) and [attribution](legal/NOTICE.md) for provenance.

## 1. Run without model downloads

Use the supplied directory or extract the ZIP first. The reader and tests run from the project directory. A local environment is available in the original workspace. For a fresh install, CPython 3.13.2 was tested on an Apple M1 Pro. The numerical study uses CPU PyTorch and NumPy. The optional language generation used Apple Silicon and a second environment.

```sh
uv venv --python 3.13 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
python -m pytest -q
ruff check src experiments tests publications
python -m src.reader alice --preset 18 --count 1 --channel lexical
python -m src.reader oz --passage 44 --channel latent
python -m src.scale oz 2
```

With a standard Python virtual environment, use `python -m pip install -r requirements.txt`. The tests compare the word codes with a fresh tokenization of every included narrative. They check the gradient identities, variance under resolution, contraction bound, field table, chronology, paired references, reader regressions and global response dimensions. No source download or Qwen is needed for those checks. The ZIP also includes `SHA256SUMS`. On macOS, run `shasum -a 256 -c SHA256SUMS` from its extracted directory to check the original archive members before rebuilding anything.

## 2. Add a new question

```sh
python -m experiments.setup_encoder
python -m src.reader alice --question "Which animal vanishes while its grin remains?" --ranker weighted --channel lexical
python -m src.response alice "What did the Rabbit carry?" --method ddim --passages 3 --channel latent
```

The first command obtains the public MiniLM snapshot if missing and checks its SHA-256 digests. The download is approximately 92 MB. It is the only external dependency of new free-text queries after installing the Python requirements. A model change at the upstream URL results in a digest mismatch. The list of frozen question numbers, reference answers and zero-based evidence IDs is in [questions.tsv](data/questions.tsv). The 36 offline preset vectors for each book encode only the requests. They are separate from the book size.

## 3. Rebuild the numerical experiments

Use a copy if retaining the exact snapshot matters. Reproduction writes to `tmp`, `results` and `output` in the copy. Floating-point ties, training randomness and timings may vary by hardware and libraries. The PDF is an authored interpretation of the supplied recordings. Changing the data or model requires revisiting its prose.

The included chapter JSON is sufficient. Optional `python -m experiments.sources` redownloads upstream chapter XHTML and verifies the extraction against its frozen digests. Run `python -m experiments.setup_encoder` as above first when using the included books. The following commands reuse the released numeric field weights.

```sh
python -m src.encoder
python -m experiments.encode
python -m experiments.attention
python -m experiments.ranking
python -m experiments.inversion
python -m experiments.isolation
python -m experiments.native
python -m experiments.word_grids
python -m experiments.summaries
python -m experiments.swaps
python -m experiments.stress
python -m experiments.compress_head
python -m experiments.comparisons
python -m experiments.distill
python -m experiments.all_heads
python -m experiments.end_to_end
python -m experiments.downstream
python -m experiments.timing
python -m experiments.judge_fields
python -m experiments.scales
python -m experiments.qa_score
python -m experiments.review
python -m experiments.narrative_review
python -m experiments.storage
python -m publications.lab
python -m publications.report
python -m pytest -q
```

The experiments read the frozen language-model responses. No API is called. The isolation evaluation is separate from build-time operations. It starts clean reader processes with one value channel at a time, then compares their outputs with reference data in the parent evaluator. Full experimental caches take about 1.1 GB in addition to the environment, optional language-model weights and portable package. The 2.51-billion-point stress run streams samples. It does not write a ten-gigabyte grid. On another machine the compiled libraries, memory pressure and number of CPU threads may dominate. Run timing commands with other workloads stopped for a clean comparison.

To retrain the field models, run these before the numerical experiments. Each experiment has fixed pseudorandom seeds. The passage model saves the checkpoint of lowest validation mean state error. The quadratic gradient model uses the final step.

```sh
python -m src.field
python -c 'from src.field import train; train(regression=True)'
python -m src.attention_flow
```

A fresh model may change question rankings, prompts and outputs. Regenerate those in a separate study before interpreting different results. Existing review decisions apply to the supplied texts.

## 4. Inspect the language experiments

The recorded prompts and answers are included. Each named input file is aligned by zero-based row with its output. Language inference used a local four-bit Qwen3 4B Instruct 2507 model with greedy decoding and the repository chat template. The same weights served three purposes outside the direct numerical prompt, selecting passages at encoding time, answering questions and writing short summaries. The numerical field generators are different, trained-on-equations networks.

| Task | Inputs and outputs | Generation protocol |
|---|---|---|
| Numerical velocities | [Prompts](data/field_prompts.json) · [answers](results/field_llm.json) | Twelve bias tuples per book. Alternate between a random passage and the strongest coded match for every third question. Round biases to four decimals and request both 5 and 17 grid values. Use the same rounded inputs for all comparators. |
| Salience | [Prompts](data/salience_prompts.json) · [answers](results/salience_llm.json) | Twelve sections per novel at write time. Read only the numbered source passages in that section. All 24 replies supplied four distinct in-range IDs after parsing. |
| Short answers | [Prompts](data/qa_prompts.json) · [answers](results/qa_llm.json) | Six conditions for all 72 questions. A title-only control uses prior knowledge. Other conditions receive the actual decoded text from their selected addresses. The upper control receives marked evidence. |
| Narrative | [Prompts](data/narrative_prompts.json) · [answers](results/narrative_llm.json) | Four sentences requested per book at each of 1, 2 and 4 time intervals. Input is restricted to the solved reversible excerpts. The model may still have prior knowledge. |

The prompt builders are `experiments.prompts`, `experiments.salience_prompts`, `experiments.qa_prompts` and `experiments.narration`. Rebuilding them is optional. To repeat inference locally with Apple Silicon, install the public files with `python -m experiments.fetch_llm`. The observed model download is about 2.28 GB. The generation environment used Python 3.11 with mlx 0.27.1, mlx-lm 0.26.2, transformers 4.45.2 and huggingface-hub 0.25.2. These versions are separate from the main study environment. Run `python -m experiments.llm field` in that environment, or replace `field` with `qa`, `salience` or `narrative`. New recordings go to `tmp/*_new.json` for comparison. The released results are preserved.

### What the reviews mean

For short answers, exact match lowercases, strips punctuation and ignores English articles. Word F1 uses multiset overlap. Both can misjudge paraphrases and reversals. The additional semantic review is my AI assessment of the distinct candidate strings grouped by question and randomized within a group. Method labels were omitted from the grouping, though some outputs had already been seen during development. This was not a blinded human study. A correct essential answer or a relevant sufficient cause can qualify. An explicit contradiction or a wrong participant fails. The complete decision list in [review.csv](results/review.csv) makes borderline calls auditable. The frozen order and accepted IDs are checked against the prompt and answer digest.

For the prose check, the criterion is stricter. Every material claim of a sentence must follow from its own cited passage or passages. A detail that occurs elsewhere in the novel can therefore fail the citation check. Of 24 lines, 4 met the criterion, 16 added claims beyond the citations and 4 directly conflicted with the cited passage. [The sentence audit](results/narrative.csv) includes the words, citations, explanation and evidence side by side. These counts describe the particular prompts, model and assessment. The edited examples in [edited.json](data/edited.json) are separate illustrations I wrote using the first visible passages. They were never used in ranking or evaluation.

### Interpreting repeated trials

The reported retrieval score is a hit if any supplied supporting passage appears in the first three. A coarse cell containing such a passage receives credit only in the separate region metric. Output length, event-window overlaps, role assignment and exact text recovery are independent measures. Paired bootstrap intervals in [pairs.csv](results/pairs.csv) resample questions within each of the two novels. They are descriptive sensitivity checks for these particular questions. They do not measure across-book uncertainty or correct for selecting multiple methods. The general claims are mathematical identities and impossibility results with explicit assumptions. The measured accuracies are exploratory.

## 5. Inspect the deliverables

```sh
python -m publications.report
python -m publications.lab
python -m publications.bundle
```

The lab builder requires the isolated rows in `tmp`. The already built HTML runs without them. The PDF builder uses ReportLab with locally embedded fonts. For the optional browser checks use a Python environment with Playwright and installed Chrome, then run `python -m publications.check_lab`. This opens the generated file locally on desktop and phone sizes and checks all four views, controls, offline behavior and overflow. `pdftoppm -scale-to 900 -png output/Vectorai-Book-Fields.pdf tmp/page` renders individual pages for visual review.

## Retrospective audit of the field and the decoder

See [results](ATTRIBUTION-RESULTS.md), [plan](ATTRIBUTION.md) and [the numerical checks](ATTRIBUTION-PRECISION.md). Reuse the published records in `output`. Use the bookfield environment only. The optional encoder download is needed for recomputing question positions, full teacher responses and training probes. To recreate missing temporary token projections run `python -m experiments.setup_encoder` followed by `python -m src.encoder`. In a workspace with a frozen encoder and original projections these steps can be skipped.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export PYTHONWARNINGS=error::RuntimeWarning
shasum -c ATTRIBUTION-*.sha256
python -m pytest -q tests/test_attribution*.py
for mode in export verify
do
  for stage in inputs words search grade checks probe cross precision condition solver effects
  do
    python -m "experiments.attribution_$stage" "$mode" || exit 1
  done
done
```

Run with a clean `tmp/attribution` directory for an independent reproduction. Stages create their own local inputs there. After export, verify recomputes predictions from the beginning and checks them without changing any files. The controls read and grade separately. In particular, a full teacher response is read only after the compact predictions for the book have been completed. An integrity check on the frozen files is independent of prediction. Check receipts only for the historical conditions. The scalar scoring error, rank ties, decoder coefficients and saved predictions can differ with the numerical library, especially when using the original single-precision Gram matrices. Keep all differences visible when reproducing on another host. The reported double-precision checks use a separate code path. They do not replace the historical model.
