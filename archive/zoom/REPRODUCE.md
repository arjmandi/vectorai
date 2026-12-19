# Run Vectorai's third study

Use the `zoom` directory as your working directory. There are four ways to inspect the work, starting with the fastest.

1. Read the [findings](README.md) and open the linked CSVs. Scores in the CSVs are usually fractions. Tables in prose usually multiply by 100. A negative lower confidence limit is consistent with a loss.
2. Open one of the stored examples using only the Python standard library. The reader needs neither training data nor access to the original attention matrices.
3. Run the independent CPU tests. They exercise tiny exhaustive examples, invalid inputs, numerical checks, source recovery, portable files and comparisons with the native solvers.
4. Recreate individual experiments. Only this last step requires the original datasets or pretrained models. The full sequence includes extensive training, external downloads and repeated timing on Apple Silicon. Each section below can be used separately with its stated prerequisites.

## Open a record with no downloads

```sh
python3 -S -m src.semantic open output/tea.vzf --words 21 32 39 106 119 199 448
python3 -S -m src.record open output/route.vzt --level highlights
python3 -S -m src.record open output/route.vzt --level detail
python3 -S -m src.record open output/route.vzt --level sentences
python3 -S -m src.record open output/route.vzt --level source
python3 -S -m src.record open output/route.vzt --words 22
python3 -S -m src.atlas toc output/alice-planned.vza
python3 -S -m src.atlas open output/alice-planned.vza --book-words 256 --chapter 7 --words 64 --protect 64
python3 -S -m src.catalog search output/alice-planned.vza output/alice.vxl 'wine tea' --words 1 21 39 119
```

The first command expands a fixed literary search. Its display can end inside a price tie. The result states whether that happened and gives a reward upper bound. The second format stores groups of words to reveal together. The final format projects the same book order into a chosen chapter. The book-level view in the last command can spend up to 256 words while reserving enough room for a later 64-word chapter view. The chapter inherits its already displayed sentences. Output JSON reports which positions are inherited and any overrun when protection is absent. Character and token intervals are zero-based, end-exclusive. A SHA-256 digest checks accidental changes against the stored edition. It does not authenticate whoever wrote the file.

## CPU checks and the full environment

CPython 3.13.2 was used. Run in a fresh checkout when testing regeneration. Experiments write to `tmp/`, `results/` and `output/`. Some reuse existing forecasts and intermediates. Rebuilding can change timings, binary serialization, floating point ties and the original selection digests. Preserve a copy of the results when doing so. Keep the included examples and four public-domain books under `../bookfield/data/` in their relative locations. A C++17 compiler and Python headers are needed to rebuild native kernels.

```sh
mkdir -p tmp results output
uv venv --python 3.13 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
python -m pytest -q -rs
python -m src.semantic verify output/tea.vzf
python -m src.atlas write tmp/alice.vza --alice --writer source --promise
python -m src.atlas open tmp/alice.vza --book-words 256 --chapter 7 --words 64 --protect 64
python -S -m reports.audit
```

The [audit](reports/audit.py) checks study manifests and inline local Markdown links. The public checkout includes the readers and examples described in [ASSETS.md](ASSETS.md), aggregate results and supporting numerical tables. The local research workspace also contains fitted models and detailed evaluation files. The [local inventory](LOCAL_ARTIFACTS.tsv) names omitted products covered by study manifests with their reason, size and digest. A missing product can pass the public audit only for that same path and hash. An existing file is always checked. Externally downloaded models under `tmp/` have a separate, explicit list. After restoring everything use `python -S -m reports.audit --downloads` or `shasum -a 256 -c *.sha256`. These checks verify bytes against the recorded digests. A fresh training run can differ. The digests are local records, without a remote timestamp or an independent signature.

The small CPU install skips the tests that require PyTorch or MLX. On macOS arm64, use the larger pinned environment and an isolated reference environment for model conversions. The latter is a different Transformers version. In the following sections `python` means the active primary environment and `$REF` the isolated reference interpreter. Keep those shell variables when running groups separately. On systems without `uv`, use `python3.13 -m venv` and the environment's `python -m pip install`. The original host was an Apple M1 Pro with 16 GB of shared memory. The working cache grew to roughly 80 GiB before final comparisons, excluding the previous study and virtual environments outside it. A full rebuild that retains every intermediate needs additional storage.

```sh
uv pip install -r requirements-macos.txt
uv venv --python 3.13 tmp/verify-env
uv pip install --python tmp/verify-env/bin/python -r requirements-reference.txt
export REF="$PWD/tmp/verify-env/bin/python"
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4
ruff check src experiments tests
python -m pytest -q -rs
```

The downloader uses explicit URLs and checks previously recorded file digests in [sources.json](sources.json). The offline variable stops implicit model library downloads. Explicit fetch commands still contact their named public sources. Separate manifests and URLs accompany BookSum, Beam Retrieval, DensePhrases, the two summarizers, the small readers and LongNovel. The material in `tmp/` is not part of the deliverable. Check dataset and model licenses before reuse, particularly the noncommercial research conditions of [Multi-LexSum](https://huggingface.co/datasets/allenai/multi_lexsum). The examples use earlier [public-domain texts](../bookfield/legal/NOTICE.md) and an [original library notice](examples/route.txt). Do not treat generated outputs as gold labels.

### Bring a new book or a short source

**Write a new book on the CPU without downloading weights.** Supply an ordinary UTF-8 file and optionally a JSON array of chapters, for example `[[0,120,"Opening"],[120,310,"Evening"]]` for a book of at least 310 whitespace words. Ranges may have gaps. They must be ordered and disjoint. The archive stores full text, chapter boundaries and the reading order. To reserve room only for named chapters, pass `--supplied-only` on both write and open.

```sh
python -m src.atlas write tmp/book.vza --input my-book.txt --chapters chapters.json --writer source --promise
python -m src.catalog write tmp/book.vza tmp/book.vxl --format offline
python -S -m src.atlas toc tmp/book.vza
python -S -m src.atlas open tmp/book.vza --chapter 1 --book-words 256 --words 64 --protect 64
python -S -m src.catalog search tmp/book.vza tmp/book.vxl 'a distinctive phrase' --words 16 48 160
```

The [source writer](src/source_book.py) uses the current document's sentence and term graph. It gives [a deterministic baseline](THEORY.md#399-a-book-writer-that-needs-only-the-source). It does not use any of the trained BookSum or chapter-selection weights. It preserves arbitrary UTF-8, but the lexical features and word search target English. A phrase search scores its terms. It is not a literal substring search. Replace both file names by the supplied Alice example to try a question about tea.

```sh
python -m src.atlas write tmp/alice-source.vza --alice --writer source --promise
python -m src.catalog write tmp/alice-source.vza tmp/alice-source.vxl --format offline
python -S -m src.catalog search tmp/alice-source.vza tmp/alice-source.vxl 'wine tea' --words 1 21 39 119
```

For the trained book writer, recreate the two `story_flow_*` models and `story.json` in section A, then use `--writer order` (the original default). Its trained chapter scorer has a separate fit. With a trained archive, `src.catalog write --source-only` explicitly requests the simple lexical score.

**Write a short document with the fitted SciZoom sentence model.** Its small decision trees accompany the public reader.

```sh
python -m src.progressive write examples/route.txt tmp/reading.vz --title 'Library access project' --writer outline
```

**Optional research-only phrase writer.** The short account writer uses BGE and fitted sentence and word prediction heads. These heads are local products of section B. After fitting them, copy the files below into the writer directory. The supplied `route.vzt` example can be read independently. Inspect the excerpts in context before relying on them.

```sh
mkdir -p output/writer
cp tmp/accounts/head-{tiny,short}.cbm tmp/accounts/scale-{tiny,short}.npy output/writer/
cp tmp/accounts/phrases/word-{direct,graph}.safetensors output/writer/
python -m experiments.fetch bge
python -m src.record write examples/route.txt tmp/route.vzt --title 'The evening collection trial' --extended
python -S -m src.record open tmp/route.vzt --level detail
```

## Rebuild by experiment

The numbered sections are independent wherever possible. Use the individual [protocols](PROTOCOL.md) for what was fixed and what was exploratory. They are local provenance records. The test scripts read gold references only to measure outcomes, train on the specified earlier splits, calculate an explicitly labelled ceiling or optimize a labelled hindsight control. Several options were developed after inspecting earlier failures. They are not independent replications.

### A · Books, projection and recognition

The writer uses [BookSum](https://aclanthology.org/2022.findings-emnlp.488/) through the [pinned cleaned release](https://huggingface.co/datasets/ubaada/booksum-complete-cleaned/tree/ac3b2a4b161716d5611fcc98a50051f451d91ef7). Fetch, align and audit disjoint book ranges before fitting. The only pretrained model here is for independent evaluation. `val` selects parameters. `test_short` shortens the *query*, not the underlying chapter.

```sh
python -m experiments.fetch sentencecheck
python -m experiments.story_data fetch prepare
python -m experiments.story_features val train test
python -m experiments.story_fit train val --threads 2
python -m experiments.story_select base mix
python -m experiments.story_eval val
python -m experiments.story_extension val
python -m experiments.story_fit test --threads 2
python -m experiments.story_eval test
python -m experiments.story_extension test
"$REF" -m experiments.chapter_match test --threads 1
python -m experiments.chapter_stats test
python -m experiments.atlas_live test
python -m experiments.atlas_live test --distinct
python -m experiments.promise val test
python -m experiments.promise --supplied-only val test
python -m experiments.address_data train
python -m experiments.address_select
python -m experiments.address_eval val
python -m experiments.address_eval test test_short
python -m experiments.surprise_select
python -m experiments.recognition val test test_short
python -m experiments.normalization select test test_short
python -m experiments.threshold_eval val test test_short
python -m experiments.catalog_live test
python -m experiments.catalog_pocket test
```

Compare [the order](results/story_test_extra.csv), [quality intervals](results/story_test_extra_diff.csv), [protected budgets](results/promise_supplied_test.csv), [search keys](results/address_test_diff.csv) and [full write and load records](results/atlas_distinct_test_books.csv). An `axis` distinguishes book and chapter. `slot=-1` averages caps. In the chapter address tables `cap=0` means all entries and `cap=-1` averages the six finite caps.

### B · Expert accounts, word fields and exact ceilings

Training and selection use long accounts and expert targets from disjoint releases of Multi-LexSum. Article BGE features and independent MiniLM comparisons are produced by the isolated reference interpreter. The trained sentence and phrase selectors are intentionally evaluated separately. For speed, skip the two `accounts_oracle` commands if the exact reference-dependent ceilings are not needed.

```sh
python -m experiments.fetch lexsum-train.json lexsum-dev.json lexsum-test.json bge sentencecheck
python -m experiments.accounts_data train dev test
python -m experiments.accounts_fit train dev --threads 2
python -m experiments.accounts_selection
python -m experiments.accounts_rank train fit dev select
python -m experiments.accounts_eval dev
python -m experiments.accounts_fit test --threads 2
python -m experiments.accounts_rank test
python -m experiments.accounts_eval test
python -m experiments.accounts_review prepare
"$REF" -m experiments.accounts_cosine --threads 2
python -m experiments.accounts_oracle dev --iterations 2000
python -m experiments.accounts_oracle test --iterations 2000
python -m experiments.accounts_oracle test --anchors rank joint hierarchy single lock
python -m experiments.phrase_inputs train dev test
"$REF" -m experiments.phrase_encode train dev test --threads 2
python -m experiments.phrase_data train dev test
"$REF" -m experiments.phrase_learn train dev --models graph direct local --threads 2
for mode in shuffle step
do
  python -m experiments.phrase_data --mode "$mode" dev test
  "$REF" -m experiments.phrase_learn dev --mode "$mode" --models graph --threads 2
done
python -m experiments.phrase_policy graph direct local
python -m experiments.phrase_eval dev
"$REF" -m experiments.phrase_learn test --threads 2
for mode in shuffle step
do
  "$REF" -m experiments.phrase_learn test --mode "$mode" --models graph --threads 2
done
python -m experiments.phrase_eval test
python -m experiments.phrase_eval test --bench --repeats 5
python -m experiments.accounts_review extend
"$REF" -m experiments.accounts_cosine --name accounts_extend --threads 1
python -m experiments.scope_eval dev test
python -m experiments.witness_eval dev test
"$REF" -m experiments.accounts_cosine --name witness --threads 1
python -m experiments.core_eval dev test
"$REF" -m experiments.accounts_cosine --name core --threads 1
mkdir -p output/writer
cp tmp/accounts/head-{tiny,short}.cbm tmp/accounts/scale-{tiny,short}.npy output/writer/
cp tmp/accounts/phrases/word-{direct,graph}.safetensors output/writer/
python -m experiments.record_eval test
python -m experiments.record_eval test --online 48 --threads 1
```

For the matched [released generators](GENERATORS.md), use the development and test sets with the same long accounts. Both checkpoints are substantial, and beam generation over all 928 test references takes hours on the reference CPU. The model outputs remain in the private working cache. ROUGE-L in the main comparisons uses unstemmed tokens. Additional columns provide the stemmed variant. An unseen numeral is a diagnostic, not a judgment of falsehood.

```sh
python -m experiments.lexsum_weights
for split in dev test
do
  "$REF" -m experiments.lexsum_generate tiny "$split" --threads 2
  "$REF" -m experiments.lexsum_generate short "$split" --threads 2
done
python -m experiments.lexsum_eval --level tiny
python -m experiments.lexsum_eval
"$REF" -m experiments.accounts_cosine --name released --threads 2
python -m experiments.draft_fit tiny_tiny tiny_short short_short
python -m experiments.draft_eval tiny
for part in dev test
do
  "$REF" -m experiments.draft_requests "$part" --threads 2
  python -m experiments.draft_eval "$part"
done
"$REF" -m experiments.accounts_cosine --name draft_test --threads 2
python -m experiments.commitment expert draft
python -m experiments.coherent expert draft
python -m experiments.headline fit dev
python -m experiments.headline test
"$REF" -m experiments.headline_cosine
python -m experiments.position dev test
```

### C · Open-collection QA

Use [SQuAD](https://rajpurkar.github.io/SQuAD-explorer/), MRQA and the AdversarialQA comparison set, with the original article grouping. [Data assembly](src/data.py) defines the groups. The [replay](experiments/common.py) uses a common set of logits to compare different decisions on exactly the same neural inputs. [The service](experiments/live.py) repeats inference from the question. `prior.cbm` is supplied. [The ranking script](experiments/rank.py) fits it on the first `fit` invocation only when absent.

```sh
python -m experiments.fetch train.json dev.json v2.parquet adv.parquet bge reader roberta ettin ettin400 msmarco colbert
"$REF" -m experiments.reference bge reader roberta ettin ettin400 msmarco colbert
python -m experiments.parity
python -m experiments.embed bge fit tune check test adv v2 spare extra stress
python -m experiments.rank fit tune check test adv v2 spare extra stress
sh experiments/base_readers.sh
python -m experiments.candidates adv reader
python -m experiments.candidates v2 reader
python -m experiments.late_squad
python -m experiments.tune
python -m experiments.tune tune roberta
python -m experiments.qa_eval check
python -m experiments.qa_eval test
python -m experiments.bounded select
python -m experiments.bounded test
python -m experiments.bounded adv
python -m experiments.confidence_eval
python -m experiments.cascade choose test
python -m experiments.qa_detail
python -m experiments.stopping select test adv
python -m experiments.refusal select v2 adv format
python -m experiments.roles
python -m experiments.clock_test
python -m experiments.fetch TextbookQA.jsonl.gz NewsQA.jsonl.gz NaturalQuestionsShort.jsonl.gz
python -m experiments.mrqa TextbookQA NewsQA NaturalQuestionsShort
```

Run each timing suite on its own. [Method order](SERVICE.md) is interleaved by request block. Contention, hardware, thermal state, package versions and half precision can affect time and even close decisions. Paired resampling across blocks measures variation *within* a run. It does not recreate a second machine. Look at [the recorded host](results/live_host.json), [cost curve](results/live_curve.csv), [quality differences](results/live_quality.csv), [full frontier](results/live_frontier.csv) and [time ratios](results/live_time.csv) together.

```sh
sh experiments/service.sh
python -m experiments.live_check pilot online live
```

Two additional baselines are trained (or projected) outside the service clock. The split-reader check stopped at the earlier quality test. The compression sweep for DensePhrases reserves the questions outside the first 2,048 for confirmation. `--verify` compares the two query encoders and passage output to an existing cache and is useful only after initial encoding.

```sh
python -m experiments.split_eval probe
python -m experiments.split_train fit spare extra stress
python -m experiments.split_eval tune check --bits 4 8 16
# Optional service harness. The split-reader quality gate failed, so it was skipped.
# python -m experiments.split_live
python -m experiments.phrases_setup
python -m experiments.dense_encode tune test
python -m experiments.phrase_score tune test compress
python -m experiments.precision
python -m experiments.confirm
```

### D · Locate, compete, verify

Run C through the cached readers first. The fitted location head uses positive and hard-negative question-passage pairs. Reorder and competition are separate policies. The clip experiment combines pieces of a passage. The crop experiment chooses a contiguous window. The actual work includes the query pass and candidate forecasts even when the policy avoids a full read.

```sh
python -m experiments.aperture_data fit tune spare extra stress check test adv
python -m experiments.aperture_labels fit tune spare extra stress check test adv
"$REF" -m experiments.aperture_embed --threads 2 fit tune spare extra stress check test adv
python -m experiments.aperture_head fit tune check --threads 2
python -m experiments.aperture_head test adv --threads 2
python -m experiments.aperture_eval tune check test adv
python -m experiments.location check test adv
python -m experiments.pointer_eval tune check test adv
python -m experiments.reorder select tune check test
python -c 'from experiments.reorder import assess; assess("adv", "main")'
python -m experiments.challenge select tune check test adv
python -m experiments.challenge_frontier check test adv
python -m experiments.challenge_export TextbookQA NewsQA NaturalQuestionsShort
"$REF" -m experiments.challenge_transfer TextbookQA NewsQA NaturalQuestionsShort
python -m experiments.challenge_shift TextbookQA NewsQA NaturalQuestionsShort
"$REF" -m experiments.clip_qa tune --plan experiments/clip_candidates.json
python -m experiments.clip_eval tune
python -m experiments.clip_plan
"$REF" -m experiments.clip_qa check --plan output/clip_main_jobs.json
python -m experiments.clip_eval check
"$REF" -m experiments.crop_calls tune short careful w64 tight w96 w48 w128 w80
python -m experiments.crop_eval select tune
for split in check test adv
do
  "$REF" -m experiments.crop_calls "$split" careful short w128 w64 w96
  python -m experiments.crop_eval "$split"
done
```

The question-sized diffusion experiment shares the same head, except for a residual block. `once` restricts it to the first transport and `local` keeps the original unpropagated inputs. The distillation branch supplies distributions from the large reader only on fitting articles. Each report script also writes a new SHA-256 manifest for the training run.

```sh
python -m experiments.question_checks
python -m experiments.distill_source
for mode in flow once local
do
  "$REF" -m experiments.question_field "$mode" fit tune check --threads 2
  bash experiments/question_report.sh "$mode"
  "$REF" -m experiments.distill "$mode" fit tune check --threads 2
  bash experiments/distill_report.sh "$mode"
done
python -m experiments.head_comparison check test adv
python -m experiments.slim_setup fetch prepare
python -m experiments.slim_parity cpu
python -m experiments.slim_parity gpu
python -m experiments.slim_infer tune check test adv
python -m experiments.slim_eval tune check
python -m experiments.selective_read
python -m experiments.selective_eval select check test adv --models pointer --name decision
python -m experiments.selective_eval select check
python -m experiments.slim_eval test adv
python -m experiments.selective_eval test adv
```

For the larger fresh comparison use the supplied [34-method configuration](output/lens.json), including direct competitors. Keep `--profile` confined to profiling runs. The command with `--summary` can regenerate comparisons from the recorded arrays.

```sh
python -m experiments.lens_parity --device cpu
python -m experiments.lens_parity --device gpu
python -m experiments.lens_plan
python -m experiments.lens_live --n 512 --settings output/lens_pilot.json --profile
python -m experiments.lens_live --n 10000 --block 128 --name lens --settings output/lens.json --split test
python -m experiments.lens_decisions
```

The follow-ups require the score arrays and fitted heads above. Run the fixed-score decisions first. The live commands include their own actual forward passes. Each command runs separately and may take substantially longer than the corresponding replay. The queue's budget is measured in unpadded reader input tokens. It does not cover the query encoder, the cost forecaster, formatting or hardware padding. Those operations are timed.

```sh
python -m experiments.ledger test adv
python -m experiments.suggestions select test adv
python -m experiments.supplement select test adv
python -m experiments.protect_views select test adv
python -m experiments.protect_minimum test adv
python -m experiments.secondary select test adv
python -m experiments.fast_parity --device cpu --n 16
python -m experiments.fast_parity --device gpu --n 128
python -m experiments.action_data tune check test adv
python -m experiments.action_fit fit
python -m experiments.action_eval select check
python -m experiments.action_eval test adv hindsight
python -m experiments.hard_batch select check
python -m experiments.hard_batch test adv
python -m experiments.second_head fit select
python -m experiments.second_head test adv
python -m experiments.queue_parity
python -m experiments.supplement_live
python -m experiments.preview_live --smoke
python -m experiments.preview_live --profile
python -m experiments.queue_live --profile
```

### E · Two-hop retrieval and the price of checking a pair

Use the [HotpotQA distractor](https://hotpotqa.github.io/) panel. The task is title-set identification in supplied pools. The original paper's separate end-to-end answering scores have a different contract. `tune` is a subset of the original public training split, which the released Beam checkpoint can have seen. The tiny learned model uses within-training disjoint residual data. `hold` is an additional training-split check. `test` is the entire official public development split. The labels used in the five-fold calibration sensitivity test make it a secondary check, separate from the primary training-only policy.

```sh
python -m experiments.fetch hotpot.parquet hotpot_train0.parquet hotpot_train1.parquet ettin
python -m experiments.hot_data fit tune test
python -m experiments.hot_pair unary cover links tune test
python -m experiments.pair_data tune test residual hold
python -m experiments.pair_net tune test --tag frozen
python -m experiments.pair_eval frozen select tune test
python -m experiments.pair_net train tune test hold --tag fit
python -m experiments.pair_eval fit select tune test hold
python -m experiments.contrast fit select tune test hold
python -m experiments.support_data fit tune test hold
for prior in lexical fit
do
  python -m experiments.support_eval "$prior" calibrate tune test hold
done
python -m experiments.kernel_eval choose test-lexical hold-lexical test-fit
python -m experiments.kernel_native test-lexical hold-lexical test-fit scale
python -m experiments.tail_eval
python -m experiments.long_eval
python -m experiments.long_eval --aligned
python -m experiments.alignment
```

For the [authors' weights](https://github.com/canghongjian/beam_retriever/issues/1), use the explicit digest-verified [converter](experiments/beam_setup.py). Run the single-example Torch checks and precision audit before long comparisons. The additional cross scores represent proposals not already present in beam search. A score replay can access all of them for evaluation. The [live reader](experiments/guard_live.py) must request only what its current evidence justifies.

```sh
python -m experiments.beam_setup
python -m experiments.beam_check --cpu
python -m experiments.beam_check
python -m experiments.beam_inputs tune test
python -m experiments.beam_score tune --n 32 --batch 12
python -m experiments.beam_precision tune
python -m experiments.beam_score tune test --batch 12 --block 128
python -m experiments.beam_precision test --full
python -m experiments.beam_cross tune
python -m experiments.beam_policy select tune
python -m experiments.beam_live_check full
python -m experiments.beam_cross test
python -m experiments.beam_policy test
python -m experiments.beam_live
python -m experiments.duet_scores tune
python -m experiments.duet_eval tune
python -m experiments.duet_scores test
python -m experiments.duet_eval test
python -m experiments.guard_eval tune test
python -m experiments.routing tune test
python -m experiments.guard_live
python -m experiments.musique prepare infer eval
python -m experiments.ticket_eval fit tune
python -m experiments.ticket_eval test musique
python -m experiments.ticket_live --check --n 192
python -m experiments.ticket_live
```

Consult [the source release](CROSS_DOMAIN.md) for what transfers to MuSiQue. [Beam precision](results/beam_parity.csv) and [the correction to the two-title replay](CLARIFICATIONS.md) are especially relevant for comparing decisions that differ by only a few questions.

### F · Scientific articles and paragraph evidence

[Article summaries](READING.md) and [QASPER evidence](BUNDLES.md) use different definitions of success. Keep the two separate. The first experiment uses the early SciZoom groups. Additional groups test chronological generalization and venue transfer. The frozen independent encoder in `article_cosine` supplies no training signal.

```sh
python -m experiments.fetch sci0.parquet sci1.parquet sci2.parquet sci3.parquet sci4.parquet sci5.parquet sci6.parquet sci7.parquet bge sentencecheck
python -m experiments.scidata
python -m experiments.sci_fit
python -m experiments.zoom_eval tune
python -m experiments.zoom_eval audit
python -m experiments.inc_fit
python -m experiments.inc_eval tune
python -m experiments.inc_eval audit
python -m experiments.inc_eval test
python -m experiments.zoom_audit test inc
python -m experiments.native
python -m experiments.refinement
python -m experiments.cosine test inc
python -m experiments.joint_data
python -m experiments.joint_fit
python -m experiments.joint_eval tune
python -m experiments.joint_eval audit
python -m experiments.joint_eval reserve
python -m experiments.cosine reserve joint
python -m experiments.path_data
python -m experiments.path_eval select audit path
python -m experiments.potential_data
python -m experiments.potential_fit
python -m experiments.potential_eval select check icml neurips combined
python -m experiments.reading_data
python -m experiments.outline_fit
python -m experiments.outline_eval select check future transfer combined
"$REF" -m experiments.article_cosine outline --threads 2
python -m experiments.article_data
"$REF" -m experiments.article_encode --threads 2
python -m experiments.article_fit --threads 2
python -m experiments.article_rank --threads 2
python -m experiments.article_eval select
python -m experiments.article_eval run summary
python -m experiments.history
"$REF" -m experiments.article_cosine article --threads 2
python -m experiments.article_folds dev
python -m experiments.article_folds test
```

For the retrospective novel control, reproduce the two passage JSON files in the prior study. The following subshell reuses the main Python environment. Only the tokenizer and the chapter splitter are necessary to generate the comparison passages. This avoids re-running the earlier training experiments.

```sh
(
  cd ../bookfield
  python -m experiments.setup_encoder
  python - <<'PY'
import json
from transformers import AutoTokenizer
from src.encoder import ROOT, TEST, read, batch_text
cache = ROOT / "tmp"
t = AutoTokenizer.from_pretrained(cache / "minilm", local_files_only=True)
for book in TEST:
    rows = batch_text(read(book), t)
    (cache / (book + "-passages.json")).write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n")
PY
)
python -m experiments.fetch qasper-train-dev.tgz qasper-test-and-evaluator.tgz bge colbert ettin ettin400
python -m experiments.evidence_data
python -m experiments.evidence_cache dev test novels
python -m experiments.evidence_study choose test novels
python -m experiments.big_cross dev test novels
python -m experiments.big_policy choose test novels
python -m experiments.envelope_eval tune test
python -m experiments.allocation
python -m experiments.subset
python -m experiments.bundle_study choose test
```

When both C and F are present, run the common routing, exact-citation and source-edit controls with the same passages and question records.

```sh
python -m experiments.routing_controls
python -m experiments.expand test adv
python -m experiments.edition_eval
python -m experiments.focus_eval
```

### G · Missing quotations and large fields

The [quotation protocol](RELIC.md) describes the advisory ground-truth correction and differences from the original scoring. The shelf service uses extra requests on books that also contributed training data. The test literature panel contains different books. Never pool them. For the source URLs and supplied response logs see [the Long-context RELiC authors](https://github.com/katherinethai/long_context_relic/tree/dee7fce11cdec283dddf3bab7113ac0604f922a5). The filenames for the original RELiC splits are distinct from the train and development files in C.

```sh
python -m experiments.fetch relic_train.json relic_val.json relic_test.json long_context_relic_acl.csv relic_book_sentences_acl.json bge ettin
python -m experiments.relic_data
python -m experiments.relic_responses
python -m experiments.relic_fit train val fit score_val
python -m experiments.relic_eval select val
python -m experiments.relic_fit test score_test
python -m experiments.relic_eval test
python -m experiments.interval_fit fit val test
python -m experiments.wave_native real scale
python -m experiments.indexed books test
python -m experiments.volumes
python -m experiments.spaced
python -m experiments.shelf
python -m experiments.coverage_data training trial
python -m experiments.claim_fit fit cal trial hold
python -m experiments.claim_eval fit trial hold
python -m experiments.prices
python -m experiments.run_eval trial hold
python -m experiments.shelf_live trial hold
python -m experiments.letter_prices cal trial hold
python -m experiments.word_live trial hold
python -m experiments.extend gather score
python -m src.semantic build tmp/tea.vzf
python -m src.semantic verify tmp/tea.vzf
python -m src.novel --depth 16
```

The following follow-up trains a literary reranker. The first sentence encodings are frozen. The later trainable systems learn to rank positions and passages with criticism before and after the missing quotation.

```sh
"$REF" -m experiments.literary_bert val test
python -m experiments.literary_eval val test
"$REF" -m experiments.literary_cache adapt val test
"$REF" -m experiments.learned_text fit adapt val test --threads 2
python -m experiments.literary_tail
python -m experiments.annotation_fit
python -m experiments.annotation_eval val test
python -m experiments.intervals select val test
python -m experiments.consistent select test
python -m experiments.critical_data adapt val test
python -m experiments.critical_net train val --tag gap
python -m experiments.critical_eval gap select val
python -m experiments.critical_net test --tag gap
python -m experiments.critical_eval gap test
```

### H · LongNovel consistency and an optional generative comparator

The [LongNovel check](CONSISTENCY.md) tests whether an independently supplied draft is supported. It does not evaluate the act of writing a summary. English and Chinese articles are paired with both their own draft and a controlled wrong-source alternative. The setup commands pin the data and NLI reader. Logits are produced in a separate pass so the cost of each examined clause can be compared on the same inputs.

```sh
python -m experiments.longnovel_data valid train test
python -m experiments.evidence_profile valid train test valid-permute test-permute
python -m experiments.consistency_fit train select --threads 2
python -m experiments.consistency_eval valid test
python -m experiments.nli_setup fetch reference
python -m experiments.nli_parity cpu
python -m experiments.nli_inputs valid train test valid_wrong test_wrong
python -m experiments.nli_parity gpu
python -m experiments.nli_infer valid train test valid_wrong test_wrong
python -m experiments.nli_score pool
python -m experiments.nli_risk select
python -m experiments.nli_score fit select
python -m experiments.nli_risk fit valid
python -m experiments.nli_score valid test
python -m experiments.nli_risk test test_wrong
```

The optional Qwen3 4B comparison also needs sections B, C and F, and the previous study's [model manifest](../bookfield/data/llm.json). The third interpreter is used only to run the generative model. Reuse an existing verified checkpoint when available. Model output for this study stays in `tmp/`. The [small-article generative test](GENERATION.md) is not a full-collection competitor.

```sh
uv venv --python 3.11 tmp/generation
uv pip install --python tmp/generation/bin/python -r requirements-generation.txt
export GEN="$PWD/tmp/generation/bin/python"
(cd ../bookfield && python -m experiments.fetch_llm)
python -m experiments.generation_data
tmp/generation/bin/python -m experiments.generate qa summary
python -m experiments.generation_scores qa summary
tmp/generation/bin/python -m experiments.generate accounts
python -m experiments.accounts_review compare
```

### I · Finding the evidence for a question about a novel

This study uses only the question at inference with a known book, never the number of supporting passages. The same 44 title groups appear in the [pool study](NOVELHOP.md) and the [whole-book study](VOLUME_TEST.md). Use section A to train the chapter term model and retain `output/chapter_terms.cbm` with its corresponding scales in `output/chapter_terms.npy`. Reuse the pinned encoders from C. Start this panel with an empty `tmp/hop` if changing the edition or the digest of any model. Some commands skip the encoder if its output exists.

```sh
python -m experiments.fetch bge colbert ettin ettin400
python -m experiments.hop_data fetch build
"$REF" -m experiments.hop_encode --threads 2 bge colbert
python -m experiments.hop_features
python -m experiments.hop_fit
python -m experiments.hop_eval hop-val hop-test
python -m experiments.bridge_topics hop mixed lex dense
python -m experiments.topic_rank hop mixed lex dense val test
python -m experiments.topic_diagnostic hop val test
python -m experiments.package_pairs train apply
python -m experiments.package_order select val test
python -m experiments.hop_depth 32 64 10000 val test
python -m experiments.package_budget val test
python -m experiments.package_matched val test
python -m experiments.package_finish val test
```

The [source manifest](experiments/volume_sources.json) already specifies the chosen editions. `volume_editions` reproduces the choice by text alignment only. It also checks a separate title hypothesis. Inspect [the initial matches](results/volume_initial.csv), [the alternatives](results/volume_editions.csv), [cross-title overlaps](results/volume_overlap.csv) and [the final inventory](results/volume_inventory.csv) before evaluating claims. The benchmark excludes the mismatched title from primary estimates. Some follow-ups measure arithmetic outcomes on every question, with no reference to the correctness of its edition.

```sh
python -m experiments.volume_editions fetch select
python -m experiments.volume_data fetch build
"$REF" -m experiments.volume_encode --threads 2 bge colbert
python -m experiments.volume_features build train
python -m experiments.hop_eval volume-val volume-test
python -m experiments.bridge_topics volume mixed lex dense
python -m experiments.topic_rank volume mixed lex dense val test
python -m experiments.topic_diagnostic volume val test
python -m experiments.word_limits hop val test
python -m experiments.word_limits volume val test
python -m experiments.facet_design
python -m experiments.facet_fit fit val
python -m experiments.facet_eval val
python -m experiments.facet_fit test
python -m experiments.facet_eval test
python -m experiments.facet_resolution val test
python -m experiments.facet_precision val test
```

The more expensive [review](NOVEL_REVIEW.md) uses both Ettin models on a common shortlist of 32. The two `hop_cross` invocations are substantial MLX workloads. The remaining commands analyze the cached matrix with each policy seeing only its own requested scores. Run the small-only validation variant before the full run if reproducing the pilot.

```sh
python -m experiments.hop_cross ettin ettin400
python -m experiments.hop_combined hop fit1 val1
python -m experiments.hop_policy hop val1
python -m experiments.book_ledger hop val1
python -m experiments.hop_cross --volume ettin ettin400
for task in hop volume
do
  python -m experiments.hop_combined "$task" cache fit val
  python -m experiments.hop_policy "$task" val
  python -m experiments.hop_combined "$task" test
  python -m experiments.hop_policy "$task" test
  python -m experiments.book_ledger "$task" val test
  python -m experiments.word_limits "$task" val2 test2
done
```

### J · Build the offline reader

Click [Vectorai-Zoom.html](output/Vectorai-Zoom.html) or open the file in a local browser. It contains four complete normalized books with fitted, quantized orders. The page uses local JavaScript, makes no download requests and needs no server. Its chart uses measurements from [D](#d--locate-compete-verify) and [I](#i--finding-the-evidence-for-a-question-about-a-novel). Rebuilding the books requires the CPU environment. The export and verification steps can use the Python standard library and an installed Node executable. The last optional check requires Playwright for Python with a local Chrome installation.

```sh
python -m reports.books
python -S -m reports.books --check
python -S -m reports.lab
python -S -m reports.lab_check
python -m reports.browser_check
```

### K · Price continuum, whole-book timing and shared observations

The [price](PRICES.md) and [calibration](GUIDES.md) experiments require the complete editions, alignment, BM25 and dense signals, late-interaction vectors, earlier topic rankings and word-budget experiments from section I. These are CPU experiments, including one small C++17 extension compiled on demand. The guided evaluation uses the earlier whole-volume tables as comparisons.

```sh
python -m experiments.whole_fit fit val
python -m experiments.whole_language val
python -m experiments.guide_fit fit val
python -m experiments.guide_language val
for method in whole guide
do
  python -m "experiments.${method}_fit" test
  python -m "experiments.${method}_language" test
done
python -m experiments.price_access val test
python -m experiments.price_rounds_eval val test
python -m experiments.shelf_union val test
python -m experiments.book_controls val test
```

Each test call reads its own validation selection. The data used to compare against full observation are never made available to the policy as an uncharged feature. The [rounds](PRICE_ROUNDS.md) and [demand](SHELF.md) experiments replay previously calculated responses. Use the following commands for actual deferred observations, adaptation and history. The context study needs the shared fixed training set, model family and labels used earlier. On a constrained computer, run each series sequentially.

```sh
python -m experiments.acquire_fit fit val
python -m experiments.acquire_eval val
python -m experiments.acquire_fit test
python -m experiments.acquire_eval test
python -m experiments.history_fit fit
python -m experiments.history_eval val
python -m experiments.history_eval test
```

The service programs use the newer Transformers environment together with the CPU reader packages. Use a separate interpreter to avoid changing the Apple runtime. Set `HF_HUB_OFFLINE` only after fetching the pinned models. The deployed precision and the old float32 cache are distinct contracts. When loading the legacy ColBERT checkpoint, the initial BERT loader reports `linear.weight` as unexpected. The multi-vector wrapper loads it as a separate projection. An assertion verifies the exact saved 96 by 384 matrix before using it. The two programs consume question strings and original paragraphs on CPU, without using cached neural responses to answer requests. Labels and cached rankings are opened only for retrospective checks. The pilots served nine questions and a complete validation title respectively. A test call initializes its models once and works through the 20 test editions. The direct full cost and dynamic writer experiments have different batching contracts.

```sh
uv venv --python 3.13 tmp/guide-env
uv pip install --python tmp/guide-env/bin/python -r requirements-reference.txt -r requirements.txt
export SHELF="$PWD/tmp/guide-env/bin/python"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$SHELF" -m experiments.price_live pilot
"$SHELF" -m experiments.price_live test
python -m experiments.price_timing
"$SHELF" -m experiments.build_live pilot
"$SHELF" -m experiments.build_live test
```

Temporary serialization uses only the process's own newly created local data. No pickled service archive is supplied. Timings include opening the freshly written file in a warm file-system cache. This does not benchmark crash durability or cold storage.

### L · Buying reviews for related sources

The [source-count model](REREAD.md) needs the 400M scores, fitted local and unrestricted reviewers, topic models, shortlists and whole-volume evidence alignment from section I. The [staged benchmark](BOOK_SERVICE.md) uses the CPU environment from K followed by the primary Apple environment. The two processes communicate through local records with addresses and new descriptors. They open no saved 400M scores to answer questions. Use a single GPU service at a time.

```sh
for task in hop volume
do
  python -m experiments.reread_fit "$task"
  python -m experiments.reread_eval "$task" val
  python -m experiments.reread_eval "$task" test
  "$SHELF" -m experiments.reread_front "$task" pilot
  "$SHELF" -m experiments.reread_front "$task" test
  python -m experiments.reread_live "$task" smoke
  python -m experiments.reread_live "$task" pilot
  python -m experiments.reread_live "$task" test
done
```

The optional one-title rehearsal `python -m experiments.reread_eval hop pilot` checks the offline protocol on title 16. The smoke call serves one validation question per arm on CPU. The pilot and test use the GPU. Pilot data enter neither fitting nor policy selection. To recompute the staged costs and differences from the included tables alone, use `python -m experiments.reread_times hop test` and the corresponding `volume` command.

### M · Ordered evidence and simultaneous price guarantees

Use the novel features, topics and ordered source positions from I. The [path study](evidence/PATHS.md) does not use any of the 400M model scores. Complete the evaluation of the learned weights before starting the separate optimization timings. The CPU profile uses a single thread for the projection and native hull.

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -m experiments.path_design train val test
python -m experiments.path_fit trees
python -m experiments.path_fit direct path disorder pool --threads 1
python -m experiments.path_review val
python -m experiments.path_review test
python -m experiments.path_envelope val test
python -m experiments.path_timing test
python -m experiments.path_tail val test
python -m experiments.path_project val test
```

Keep the recorded validation choice before evaluating the held-out titles. The timing pass starts from predicted quantities. It excludes text ingestion, index building and the neural estimates.

### N · Reuse the search encoder for the answer

Use the fitted search ordering, ninth-layer hidden states, teacher span distributions, candidate outcomes, single and double action models and the timed hard-budget service from C and D. The [alignment and training plan](STITCH.md) uses four training groups. The [decision plan](STITCH-DECISIONS.md) fits on tune, selects policies on check and only then evaluates test and adversarial splits.

```sh
export VECLIB_MAXIMUM_THREADS=3 OMP_NUM_THREADS=3
python -m experiments.stitch_align
python -m experiments.stitch_train
python -m experiments.stitch_predictions tune check
python -m experiments.consult_fit
python -m experiments.consult_eval check
python -m experiments.stitch_predictions test adv
python -m experiments.consult_eval test adv
python -m experiments.consult_live --plan
python -m experiments.stitch_parity --device cpu --n 48
python -m experiments.stitch_parity --device gpu --n 48
python -m experiments.consult_live --profile
```

The final command runs all distinct methods on the same fresh requests. The plan includes the fastest eligible competitors from the earlier timed queue. Rerunning the planning command with different timing data may change these older comparison arms. The parity comparison re-encodes separate inputs and evaluates the paired short reader using both frameworks. Never substitute a simulated prediction table for the network in the timed trial. The local adapter and reader weights stay in `tmp/aperture/stitch`. Their training recipe and observed hashes are recorded separately.

### O · A complete reading session with changing preferences

Use the word estimates, directed cue masks, released summaries and reference masks in the Multi-LexSum experiments. The [continuous solver](evidence/REVEAL.md) does not need any downloaded model to run its unit tests. The account comparisons and the timings do need those earlier artifacts. Retain the development choices before running each test. The native modules include the earlier implementations. If editing C++ sources, delete the locally built `tmp/_reveal*.so` first so that includes are rebuilt too.

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_reveal*.py
python -m experiments.reveal_test select dev
python -m experiments.reveal_test test
python -m experiments.reveal_timing stress
python -m experiments.reveal_timing test
python -m experiments.reveal_bound_test stress
python -m experiments.reveal_bound_test book
python -m experiments.reveal_guard_test book
python -m experiments.reveal_guard_test stress
python -m experiments.reveal_grid_test tune
python -m experiments.reveal_grid_test test
```

The opposing stress input can allocate over 1 GB of transient storage during vector growth. Report active predecessor counts separately. The grid comparator recomputes from checkpoints on large products. The stability pass records its active saved polynomial records separately from the arrays returned for all words. The analytical and empirical resolution choices belong to different runs. Use only within-run paired ratios.

### P · Learn from one decoder position

Start after B and O, with the original released account checkpoints and the three aligned inventories of long texts. The extraction runs use the reference Transformers build. The fresh service additionally needs the ML and native dependencies in the primary environment. For these combined processes place the reference site directory first, scoped to the process. Use dedicated work directories for an independent replication. The recorded selectors and their hashes belong to the original experiment. Keep separate records for newly trained weights.

```sh
export VECLIB_MAXIMUM_THREADS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export REFSITE="$PWD/tmp/verify-env/lib/python3.13/site-packages"
for model in short tiny
do
  "$REF" -m experiments.first_pass "$model" train dev test
done
python -m experiments.first_targets
arms=(position lexical soft_graph encoder attention effect measured bart soft_bart pegasus both joined soft_pegasus soft_both soft_joined)
python -m experiments.first_learn "${arms[@]}"
python -m experiments.first_select grid position direct local graph lexical soft_graph encoder attention effect measured bart soft_bart pegasus both joined soft_pegasus soft_both soft_joined
python -m experiments.first_select choose
python -m experiments.first_select dev
python -m experiments.first_learn "${arms[@]}" --jobs test
python -m experiments.first_select test
python -m experiments.reveal_test test --model soft_joined
"$REF" -m experiments.first_cosine first_test
python -m experiments.first_route train
python -m experiments.first_route test
for model in short tiny
do
  PYTHONPATH="$REFSITE" python -m experiments.first_writer "$model" --smoke
  PYTHONPATH="$REFSITE" python -m experiments.first_writer "$model"
done
python -m experiments.first_bills
```

Use Bash or Zsh for the arrays in P and S. The first selection fixes model and display choices on development. The second fixes title purchase controls using training data. The live bill uses the two preregistered single-generator families. Inspect the saved token-ID and source-address parity separately from the comparison with the highest-scoring multi-encoder method. Test and development generation traces are not redistributed.

### Q · Shorter sources, simultaneous completion and balanced distributions

Start after the full novel comparisons in I, L and M with candidate addresses, the serialized scores and the out-of-fold training folds retained. Compute new source vectors once, separately from any response supervision. Repeat each selection from the validation pass before evaluating test. The additional numerical controls after the original solve are described in [the repair protocol](BALANCE-REPAIR.md).

```sh
export OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$REF" -m experiments.fragment_write
python -m experiments.fragment_design train val test
python -m experiments.fragment_fit train
python -m experiments.completion_fit
for part in val test
do
  for stage in fragment_fit fragment_eval completion_eval completion_words completion_clock balance_eval balance_clock
  do
    python -m "experiments.$stage" "$part"
  done
done
python -m experiments.balance_repair
python -m experiments.fragment_report
```

Keep the measured cost of the new bank separate when comparing a richer posterior to one using only the earlier whole-paragraph evidence. Exact completion under a cardinality cap and agreement with an additive selection under a word cap have different objectives.

### R · Purchasing reviews when the final answer has a word cap

Use the same novel inventory as Q. The sensor predicts a conditional distribution of an unobserved verdict. The fully informed teacher and every out-of-fold feature have to be available for this study. No held-out labels enter a visibility policy. The CPU timing of discrete values is a separate ablation.

```sh
python -m experiments.bid_fit
python -m experiments.bid_decisions
for part in val test
do
  python -m experiments.bid_eval "$part"
  python -m experiments.bid_hull "$part"
done
python -m experiments.conditional_fit
for part in val test
do
  python -m experiments.conditional_eval "$part"
  python -m experiments.conditional_report "$part"
done
for part in pilot stress test
do
  python -m experiments.tolerance_clock "$part"
done
python -m experiments.tolerance_ties
python -m experiments.words_parity
for part in pilot test
do
  PYTHONPATH="$REFSITE" VECLIB_MAXIMUM_THREADS=2 python -m experiments.words_front "$part"
  python -m experiments.words_live "$part"
  python -m experiments.words_times "$part"
done
```

The parity program is a development check with known replies. For live calls every purchased verdict comes from a new model evaluation. Run the services sequentially on one GPU. Budget the time for reading the entire collection and for clearing any unrelated accelerator workload first. The ten services all receive the same freshly constructed CPU front end. Compare different families on their own charged inputs.

### S · Three purposes for a scientific paper

Start after F, including all 26 earlier SciZoom inventories, all eight parquet shards, the earlier sentence models, reading features and BGE. Rebuilding the five evaluation groups reads the target columns to establish eligibility and then writes isolated target files. Do not copy references into source features. The two word-training subsets and the earlier selector groups are distinct from the 1,263 additional calibration articles. [The availability amendment](EDITS-AVAILABILITY.md) records the replacement of the empty ICML group.

```sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export REFSITE="$PWD/tmp/verify-env/lib/python3.13/site-packages"
panels=(ladder_iclr ladder_neurips ladder_extra ladder_icml ladder_emnlp)
arms=(soft hard shap near rich context attention effect rich_hard rich_shap rich_near pool flow scramble)
python -m experiments.ladder_data
python -m experiments.ladder_inputs fit
python -m experiments.ladder_credit train
python -m experiments.ladder_credit verify
PYTHONPATH="$REFSITE" python -m experiments.ladder_field fit
python -m experiments.ladder_learn "${arms[@]}"
python -m experiments.ladder_grid "${arms[@]}"
python -m experiments.ladder_select
python -m experiments.edit_data data
PYTHONPATH="$REFSITE" python -m experiments.article_encode --threads 2 ladder_edit1 ladder_edit2 ladder_edit3
python -m experiments.edit_data prepare
PYTHONPATH="$REFSITE" python -m experiments.edit_heads
python -m experiments.edit_data predict "${arms[@]}"
python -m experiments.edit_build dev
python -m experiments.edit_build fit
python -m experiments.edit_fit absolute relative center ranking difference change
python -m experiments.edit_scores dev
python -m experiments.edit_select
```

The original working directory includes article predictors under `output/ladder-writers`. The public source distribution records their checksums. If those local safe-tensor files are available, copy them to `tmp/ladder/` after building the inventories for exact replay. Otherwise retrain them in an independent copy with the commands above. Before any new test evaluation freeze the choices from the reproduction. The supplied checks on `EDIT_SELECTION.sha256`, `LADDER_SELECTION.sha256` and `LADDER_WEIGHTS.sha256` apply to the **original** choices. To repeat with new checkpoints keep the original tree untouched. In the independent copy preserve its new development settings and measurements using the specimen commands below, then check those manifests. Do not regenerate them from test performance. Benchmarking scripts store transient graphs, text, predictions and generated output only under `tmp/`.

```sh
mkdir -p output/ladder-writers
cp tmp/ladder/writer-*.safetensors output/ladder-writers/
shasum -a 256 output/ladder-writers/* > LADDER_WEIGHTS.sha256
shasum -a 256 output/ladder-words.json results/ladder_validation.csv > LADDER_SELECTION.sha256
shasum -a 256 output/edit-{selection,limits}.json results/{edit_validation,edit_limits_validation}.csv > EDIT_SELECTION.sha256
shasum -a 256 -c LADDER*.sha256 EDIT*.sha256
PYTHONPATH="$REFSITE" python -m experiments.article_encode --threads 2 "${panels[@]}"
python -m experiments.ladder_inputs audit
PYTHONPATH="$REFSITE" python -m experiments.ladder_field audit
python -m experiments.ladder_learn "${arms[@]}" --jobs audit
python -m experiments.edit_build audit
python -m experiments.edit_scores audit
python -m experiments.ladder_audit "${panels[@]}"
python -m experiments.ladder_report audit
PYTHONPATH="$REFSITE" python -m experiments.ladder_cosine "${panels[@]}"
python -m experiments.ladder_report cosine
python -m experiments.edit_cost
python -m experiments.ladder_clock
```

The source-only encoding and the candidate construction can overlap fitting in time. Keep reference scoring after the saved decisions. The optional generator uses H's isolated interpreter. Its input has no reference texts. To avoid a cached completion when changing prompts, start from a clean generation output path.

```sh
python -m experiments.ladder_generate
tmp/generation/bin/python -m experiments.generate ladder
python -m experiments.ladder_generator_report
```

### T · Which reviews are indispensable for a nested display?

Run R and the conditional teacher and channel fitting from the earlier work first. Keep the 400M model outputs as an offline meter behind the oracle. The verifier uses SciPy's MILP implementation as an independent control. First freeze the development selection, then run all three replay partitions. The pilot repeats the first development title.

```sh
for part in val test; do python -m experiments.admission_bank "$part"; done
python -m experiments.admission_select
shasum -a 256 -c ADMISSION*.sha256
for part in pilot val test; do python -m experiments.admission_eval "$part"; done
for part in val test; do python -m experiments.admission_report "$part"; done
```

### U · Train for the last arrival

Use the out-of-fold fragment panel from R, the compiled native implementation and the CPU training stack. The reference integration uses mpmath. The clock report also reads the preserved `results/race_precision_initial.csv` from the superseded code. Run the current numerical checks against the corrected implementation. A training group is an intact list only for the correction experiment. The reviewer has its own sample rule.

```sh
python -m experiments.race_clock shelf
python -m experiments.race_clock stress
python -m experiments.race_precision
python -m experiments.race_reference
python -m experiments.race_clock_report
for part in fit val; do python -m experiments.race_calibrate "$part"; done
for part in select val; do python -m experiments.race_select "$part"; done
python -m experiments.race_calibrate test
python -m experiments.race_select test
```

The following reader adaptation uses the same Transformers 5 environment as S. Set `REFSITE` as in S. The hash list `RACE_CHECKPOINT.sha256` records local trained weights under `tmp` and timing logs from this run. Exclude it from source-only checks. A newly trained run can have different bytes. The adaptation fits two independent models and freezes a merge on validation titles before evaluating just the selected members on test books.

```sh
export REFSITE="$PWD/tmp/verify-env/lib/python3.13/site-packages"
for task in survival direct; do
  PYTHONPATH="$REFSITE" OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 python -m experiments.race_train "$task"
done
PYTHONPATH="$REFSITE" python -m experiments.race_scores val
python -m experiments.race_merge fit
python -m experiments.race_merge select
python -c 'from experiments.race_merge import FAMILIES,PLAN;import json;a=json.loads(PLAN.read_bytes());print(*[a[f]["name"] for f in FAMILIES])' >tmp/race-names.txt
xargs env PYTHONPATH="$REFSITE" python -m experiments.race_scores test --models <tmp/race-names.txt
python -m experiments.race_merge test
for part in val test; do python -m experiments.race_result "$part"; done
```

### V · Pool paragraph space

Use all 512 names from the earlier predictions, including the combined reader from R and the new corrections from U. The first audit diagnoses the ranking, and the second changes the contract to a shared word count. In the stronger competitor audit omit `--reuse` to force rebuilding the static controls. Use the same frozen selections for every sensitivity.

```sh
python -m experiments.allot_sources
for part in fit val test; do python -m experiments.allot_fit "$part"; done
python -m experiments.allot_select
for part in pilot val test; do python -m experiments.allot_eval "$part"; done
for part in val test; do python -m experiments.allot_repair "$part"; done
for part in fit val select read-val test; do python -m experiments.allot_informed "$part"; done
for part in val test; do python -m experiments.allot_hull "$part"; done
```

### W · Predict position-sensitive overlap

Complete S first, including its whole-sentence features and reference-free word forecasts. The additional calibration articles in S provide training text. The 384 development papers are common across both studies. For data collection use the downloads from the earlier article studies or restore network access just for that step. Keep all earlier panel files available to the exclusion checks.

```sh
python -m experiments.alignment_data data
for part in pilot fit; do python -m experiments.alignment_inputs "$part"; done
for task in prepare pilot learn direct val; do python -m experiments.alignment_fit "$task"; done
for task in prepare train; do python -m experiments.alignment_states "$task"; done
for part in pilot val; do python -m experiments.alignment_graph "$part"; done
python -m experiments.alignment_select
PYTHONPATH="$REFSITE" python -m experiments.alignment_data encode
python -m experiments.alignment_data prepare
PYTHONPATH="$REFSITE" python -m experiments.alignment_data field
python -m experiments.alignment_data predict
for task in inputs fit graph; do python -m "experiments.alignment_$task" test; done
```

After W has produced the candidate graphs, the decision scripts use no reference labels. Both timing programs save a rule on validation. The scoring program and its integer oracle diagnostics open the held labels after the readers have been selected. The cosine comparison produces `ladder_cosine_align*.csv` using the frozen tokenizer and independent encoder.

```sh
for task in clock defer; do
  for phase in pilot val test; do python -m "experiments.alignment_$task" "$phase"; done
done
python -m experiments.alignment_audit pilot
python -m experiments.alignment_report pilot
python -m experiments.alignment_audit test
python -m experiments.alignment_report test
PYTHONPATH="$REFSITE" python -m experiments.alignment_report encode
python -m experiments.alignment_report cosine
```

### X · Pay for small reviews in one or two waves

Use the calibrated models and per-title scores from U, the earlier count head and the held-out front-end files from R. The allocation fit needs only the validation predictions and occurs after the reviewer selection. The opportunity-cost comparison in `hull` needs the fixed-width test results from U. The CPU parity check needs all seven validation checkpoints. For the last two stages use the MLX stack on the same Mac, with one active graphics job. Use the original model input pipeline for checks before timing the fresh service. The front-end time comes from the same stored request groups used by the earlier word-limited service. The fresh service opens both levels of reading contract in each call.

```sh
python -m experiments.race_purchase fit
for task in test hull; do python -m experiments.race_budget "$task"; done
python -m experiments.race_tokens
python -m experiments.race_live fixture
python -m experiments.race_device --device cpu --n 128 --all
python -m experiments.race_live smoke
python -m experiments.race_device --device gpu --n 128 --all
for part in pilot test; do
  python -m experiments.race_live "$part"
  python -m experiments.race_times "$part"
done
```

The fixture requires the survival model at epoch one, the cheap correction and the validation front end. Its partial inputs are for debugging only. The live grades and timing comparison are regenerated separately. The output role table can map two controls to one distinct implementation. The worker runs each unique method once per group. The reporter joins issued widths to paid calls, checks both budget totals and title splits, and refits empirical fixed mixtures after each of 10,000 paired whole-title draws. The right-hand mixing weight is the probability of choosing the second displayed method.

### Y · Restarting, appending and rolling back

The ordering programs use the Qwen tokenizer and the exact book address files produced by X. The early `prior` rehearsal needs only the earlier 512-address inputs. The answer test requires the original NovelHopQA parquet files solely for eligible references and grading. Use `GEN` for the isolated Python 3.11 executable with `requirements-generation.txt`. The source and test reference texts stay in `tmp`. Task `check1` uses the prior as a structural input in every arm, and cannot be passed to the generator for grading.

```sh
python -m experiments.turn_inputs draw
python -m experiments.turn_inputs check
"$GEN" -m experiments.turn_generate --audit check1
for part in smoke prior pilot test; do python -m experiments.turn_cache "$part"; done
for part in pilot test; do python -m experiments.turn_inputs "$part"; done
"$GEN" -m experiments.turn_generate --audit pilot1 test1 test2 test3
"$GEN" -m experiments.turn_generate pilot1 test1 test2 test3
python -m experiments.turn_score pilot1
python -m experiments.turn_score test1 test2 test3
```

Grading `test1` alone is sufficient for the primary test. Each wave is independently resumable. Changing any input changes the digest, which prevents offset-based reuse of outputs. The clock baseline includes the cold 256-word answer and the separately timed first answer in the progressive run, which is an identical single-view action. Only wave one pays for all four independent cold prompts and all four alternative source-order prompts.

### Z · Price a response, protect a group and decide again

These programs use the existing location head, answer spans, confidence logits, action-cost panels and width-specific replies for the four SQuAD partitions. The first command separates labels and counterfactual replies from all features available at decision time. Training fits small supervised response models in the ordinary environment. The aggregate fixed-mixture audit deliberately sees outcomes and optimizes a strong comparator. This is separate from the prospective policy. The numerical mesh is a diagnostic after selection, with one large in-memory grid for 1,448,090 offers.

```sh
python -m experiments.value_data tune check
python -m experiments.value_fit --smoke
python -m experiments.value_fit
python -m experiments.value_read select
python -m experiments.value_direct
python -m experiments.value_select
python -m experiments.value_data test adv
for phase in check test adv; do python -m experiments.value_eval score "$phase"; done
for phase in check test adv; do python -m experiments.value_eval audit "$phase"; done
python -m experiments.value_grid
python -m experiments.value_group
python -m experiments.value_protect check test adv
python -m experiments.return_fit
python -m experiments.return_choice
for phase in check test adv; do python -m experiments.return_eval "$phase"; done
for phase in check test adv; do python -m experiments.return_eval --audit "$phase"; done
python -m experiments.return_control check test adv
```

The `value_grid` script checks equality with the old fixed-point plans at 96 before measuring alternative precision. `return_control` holds the opener, price and final read rule fixed, then changes what the buyer knows about the first response. The recomputed fixed-menu hull has access to a population mix. The live buyer has separate constraints on groups of up to 128 requests in hash order. The last group of 74 counts in full.

### AA · Static tables, spectral controls and the value of membership checks

Use the whole-edition files, previous lexical and shared-term models, 512-position training traces and the trained 32M reader from U. The first command needs public network access, with exact inputs listed in [the static manifest](experiments/dictionary_files.json). The static MRL model is the earlier download. Only the independent pooling check needs the two additional packages in the isolated target. See [the fixed protocol](DICTIONARY-FIT.md), [review plan](DICTIONARY-OFFERS.md) and [boundary experiment](BOUNDARIES.md).

```sh
python -m experiments.dictionary_fetch
uv pip install --target tmp/dict-ref --no-deps model2vec==0.12.1 model2vec-rs==0.6.1
PYTHONPATH="$PWD/tmp/dict-ref" python -m experiments.dictionary_parity
python -m experiments.dictionary_data train val test
python -m experiments.dictionary_fit fit
python -m experiments.dictionary_fit val
python -m experiments.dictionary_choice
python -m experiments.dictionary_fit test
python -m experiments.dictionary_eval
python -m experiments.dictionary_fit folds --names rich
python -m experiments.dictionary_fit train --names rich
PYTHONPATH="$REFSITE" python -m experiments.dictionary_scores smoke val train
python -m experiments.edition_fit val
python -m experiments.edition_select
python -m experiments.edition_budget
python -m experiments.edition_fit train
python -m experiments.boundary_select
python -m experiments.edition_result smoke
python -m experiments.boundary_result smoke
PYTHONPATH="$REFSITE" python -m experiments.dictionary_scores test
python -m experiments.edition_result test
python -m experiments.edition_result hull
python -m experiments.boundary_result test
python -m experiments.boundary_result hull
```

The `rich` model is the frozen development choice. The `folds` command generates additional predictions for the training articles. It leaves the original full fit intact. Reviewer calibration on validation generates four held-out folds and one refit for new tests. The training calibration is an overfit sensitivity check. The original small reader may have seen its labels. Conditional laws use all-outcome numerical checks in [the tests](tests/test_offer_sets.py). To compare nonprefix selections at identical token budgets, include [the new planner tests](tests/test_boundary_buy.py).

### AB · Fresh CPU bills for static and contextual writers

The timed reader uses the reference network stack for all methods, retaining the numerical extensions and book inputs in the ordinary environment. No reference scores are permitted for a live decision. The separate maximum-score audit compares the emitted addresses and words with the locked earlier selections after serving the entire panel. In this deployment a group has at most 32 questions. It is not a replay of the original 16-request trial.

```sh
PYTHONPATH="$REFSITE" python -m experiments.edition_kernel
PYTHONPATH="$REFSITE" python -m experiments.edition_live plan
PYTHONPATH="$REFSITE" python -m experiments.edition_live smoke
for part in pilot test; do
  PYTHONPATH="$REFSITE" python -m experiments.edition_live "$part"
  PYTHONPATH="$REFSITE" python -m experiments.edition_times "$part"
done
```

The last-layer choice in `timed.json` is fixed on 384 validation pairs. Timer noise can change the choice when recreating the plan. To reproduce the exact existing choice on different hardware retain the saved kernel table with the plan. Timing includes calls to the 32M reader only on paid addresses. See [the service protocol](EDITION-SERVICE.md).

### AC · What can disappear *inside* the reader?

Use the verifier, paid replay tables, trained heads and original request order in §Z. The layer study also uses the original full-reader orders of §Z for the first 128-token allocator. Only the `check` selection set determines the new schedules. Use the normal Mac environment for these runs. The CPU diagnostics use PyTorch and the local fully converted weights. The outer packing module also imports MLX.

```sh
python -m pytest -q tests/test_paid_spans.py tests/test_focus_path.py tests/test_inside_head.py tests/test_edition_service.py
python -m experiments.paid_parity
for run in audit pilot check choose transfer adv; do
  python -m experiments.focus_check "$run"
done
python -m experiments.inside_data pilot tune check
python -m experiments.inside_fit pilot tune
python -m experiments.inside_score
python -m experiments.inside_paths pilot
python -m experiments.inside_paths check
```

The [unchanged-purchase check](results/paid_parity_check.csv) compares 21 budgeted policies. The first ten with `per_item=3072` have stored choices to compare address, width and cost for each request. The rest compare aggregate F1, source and cost. The [attention audit](results/focus_audit.csv) compares three things separately. They are the uncropped reference with the public model interface, selected hidden rows with the full block, and five points of a logit suppression flow with a fresh softmax. `focus_check check` reruns the frozen model on each development schedule and can take over an hour.

The `inside_data` cache requires about 3.6 GB for intermediate half-precision training and validation states, plus space for the predicted scores. `inside_paths check` resumes from `tmp/inside/check/paths`. Use an empty directory for independent replication or after changing weights. Training uses no validation states or labels. The uncut teacher is computed on identical questions and passages. A changed batch can still move a near tie. The predictions are for location selection on the training and selection panels only. During actual service the new head observes the real state on each call.

Continue with the cut and exit selection on the completed forecast tables.

```sh
python -m pytest -q tests/test_inside_route.py
python -m experiments.inside_schedule
```

### AD · A million observation times

Use the full editions from the novel study and pinned static tables in §AA. [Clock protocols](CLOCK.md) · [evaluation plan](CLOCK-TEST.md). The per-query generator and the grader are separate commands. Fix the numerical library thread count before Python starts. The 64-dimensional stress matrix is generated locally by a seeded random process. Do not mix it into results for real paragraphs.

```sh
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_spectral_path.py
python -m experiments.clock_data smoke library large
python -m experiments.clock_tune
python -m experiments.clock_compare smoke library large
python -m experiments.clock_edition pilot
python -m experiments.clock_edition stream static
python -m experiments.clock_evidence
python -m experiments.clock_euler
```

The timing choice uses the first direction of each matrix. Retain `output/clock.json` to reproduce the frozen method and batch settings on other devices. Rerunning the tuning command chooses them again. Full timing, the compressed direct comparison and both arc methods all include run extraction. Matrix preparation is a separate measurement, combined with query time in the `with_index` column. The larger two resolutions compare the two arc tests, retain a direct comparison on every coarser 4,097-point vertex, and check individual fine events with the direct method. The cell count is the size of the **implicit** grid. Do not equate it with allocated memory or the number of evaluations.

The `resume` subcommand of `clock_edition` uses completed files in `tmp/clock/stream`. Starting with `stream` recomputes them. Every request in the 20-stream edition is kept in the timing output. The primary evidence rows in `clock_relevance.csv` omit unaligned references and the previously excluded edition. The full-answer count for an oracle path and the count for the union of every visited address are different quantities. Euler uses eight choices per title or the entire title if shorter. Zero in its `steps` column is the exact spectral solution.

### AE · Paying to locate and verify quotations

Run after the saved readers, prefixes, calibration records, paid span trace and cropped hidden states in §§Z and AC are available. See [the first purchase](APERTURE-DEPTH.md), [the conditional continuation](SECOND-SCAN.md), [shortening the reader](SHORTCUTS.md) and [the service protocol](FOCUS-LIVE.md). Use one device process at a time for accelerator timing. The last two sweeps issue real queries.

```sh
python -m experiments.scan_fit
python -m experiments.scan_select
python -m experiments.scan_eval check test adv
python -m experiments.rescan_choice
python -m experiments.rescan_eval check test adv
python -m experiments.focus_live plan
python -m experiments.focus_device --device cpu
python -m experiments.focus_live smoke
python -m experiments.focus_times smoke
python -m experiments.focus_device --device gpu
for phase in pilot test
do
    python -m experiments.focus_live "$phase"
    python -m experiments.focus_times "$phase"
done
```

The offline purchase data use a different numerical reference from the device. Match the first block against the device controls. The `smoke` biller also replays previous service records to check the joins. The observed charge includes previously purchased scan locations exactly once. `rescan_*_diff` contains a no-update route with identical prices and observation counts on the initial scan. Comparing with the single-scan model changes the rule as well as access to the first prediction.

```sh
export OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
python -m experiments.shortcut_plan
for kind in plain boundary dynamics both
do
    python -m experiments.shortcut_train 6 "$kind" --epochs 4
done
python -m experiments.shortcut_choose transfer
for size in 8 4
do
    for kind in $(python -c 'from experiments.shortcut_choose import roles; print(" ".join(roles()))')
    do
        python -m experiments.shortcut_train "$size" "$kind" --epochs 4
    done
done
python -m experiments.shortcut_choose select
```

Use the [frozen initialization](output/shortcut-paths.json) to omit `shortcut_plan` when its inputs already exist. These experiments fit only the shared span verifier. Fresh student weights and continuous logits remain under `tmp/shortcut`. The historical summaries list the checksums of the fitted weights. An independent training run can differ at floating-point ties.

### AF · Opening only the books that can change the evidence

This study needs the original volumes, the BGE matrices from the whole-volume experiment and the static vocabulary assets from §AA. The candidate reader first builds indexes with no labels. The only supervised title classifications occur in training and validation. The 20 streams of final questions are mixed by a hash of the question before any routing decisions. See [options](LIBRARY.md), [choices](LIBRARY-CHOICE.md) and [timing](LIBRARY-SERVICE.md).

```sh
python -m experiments.library_route choose val
python -m experiments.library_fit train fit val
python -m experiments.library_scores val
python -m experiments.library_flat val
python -m experiments.library_choice
python -m experiments.library_eval val
python -m experiments.library_eval val --bounds
python -m experiments.library_fit test
python -m experiments.library_route test
python -m experiments.library_scores test --methods dense static terms
python -m experiments.library_flat test
python -m experiments.library_eval test
python -m experiments.library_eval test --bounds --wide
```

Use the same pinned CPU reference environment as the whole-book reader for generating fresh BGE request embeddings. The additional validation reader is already frozen before any test probes. The masked control uses the two strongest families only.

```sh
export PYTHONPATH="$PWD/tmp/verify-env/lib/python3.13/site-packages"
export OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 HF_HUB_DISABLE_PROGRESS_BARS=1
python -m experiments.library_scores test --masked --methods dense static
python -m experiments.library_flat test --masked
python -m experiments.library_eval test --masked
python -m experiments.library_eval test --masked --bounds --wide
for phase in smoke pilot test
do
    python -m experiments.library_live "$phase"
    python -m experiments.library_times "$phase"
done
```

The replay reads arrays of every local score. It can count logical purchases and check regret against a full enumeration, but cannot provide a full service time. The live reader uses the persisted source matrices, embeds each batch of fresh questions separately for every model, computes only requested local scores and serializes the original words. `library_live_test_parity.csv` compares with the independently produced exhaustive forecasts, if present. Rerun `library_times test` after completing both runs for that comparison. For setup accounting, `bge_write` comes from the original per-volume CPU encoding receipts. `indexed` counts representation bytes and common source words with the listed dictionary components. Shared weights, scratch arrays, mapping overhead, and extra copies for simultaneous benchmark controls are separate.

## AG · Direct library controls and conditional passages

[Unbounded and saturating scores](LIBRARY-DIRECT.md) use the inventories and live environment in AF. Run the models below with the same CPU settings as the live comparison. The scalar replay requires both the stored ordinary and name-masked forecasts.

```sh
python -m experiments.library_scalar choose
python -m experiments.library_scalar val
python -m experiments.library_scalar test
python -m experiments.library_scalar test --masked
for phase in smoke pilot test report
do
    python -m experiments.library_direct_live "$phase"
done
```

Restore the standard environment. For [conditional modeling](PIVOT.md) use the complete-book out-of-fold individual scores, BGE arrays, fragment caches, ordered path responses and the frozen count predictor. Books are identified here. Cost estimates start *after* obtaining those observations. Training only uses the 16 designated books. Keep the four classifiers and compare their hashes before producing any new test scores.

```sh
unset PYTHONPATH
python -m experiments.pivot_fit train pilot val
python -m experiments.pivot_choice
python -m experiments.pivot_fit test
python -m experiments.pivot_eval val test
```

The forecast stores all 512 ordered addresses and a 128 by 128 table of conditional logits per classifier in temporary storage. It needs approximately 710 MB for both splits. The phase `pivot_choice` only reads development titles. The two forecast and development jobs may run concurrently. `pivot_test.csv` and `pivot_test_diff.csv` include both question weights and equal title weights. The `supplied` rows condition on a known marked paragraph, averaging over available anchors within each question. They must be excluded from a deployable ranking.

## AH · First event and sparse conditional predictions

Use the main 512 ordered predictions of AG and all earlier assets of the whole-book fragment reader. [The model](ORIGIN.md) and [selection](ORIGIN-LAW.md) keep a specified active prefix. The all-rows check is a separate transfer experiment.

```sh
python -m experiments.origin_fit train pilot val
python -m experiments.origin_choice
python -m experiments.origin_fit test
python -m experiments.origin_eval val test
python -m pytest -q tests/test_origin_law.py tests/test_origin_box.py
python -m experiments.origin_tune parity tune
for part in smoke pilot test
do
    python -m experiments.origin_live "$part"
    python -m experiments.origin_times "$part"
done
```

The choice reads labels from the development books only. Generation of test forecasts without labels may overlap it. Report the full schedule from `output/origins/pricing.json`. The numerical runtime and C++ source features use the same local build as AG. Setup includes the common rank and supporting assets loaded from disk. The timer starts with these already available. It includes all subsequent predictions, uncertainty checks, charges and source-order extraction. No saved conditional score table enters that path. The earlier forecasts for the 16 and 32 positions are read outside the timer for independent verification. The 512-position law is evaluated from scratch in both sparse and full paths. Budget labels, digests and parity are retained in the output CSVs. Only temporary files contain the membership masks. The two large time claims to check are the paired comparisons of `sparse` against `triangle`, and `all_sparse` against `all_starts`. A separate direct competitor can still be preferable on cost or evidence recovery.

## AI. Reusing the question encoder

Complete the library and direct score runs first. These steps require both the ordinary and name-masked question files. The filters are learned from training vectors and selected by development error. The costly-call policy is chosen by splitting the eight development titles. The final calls do not use supplied book IDs.

```sh
python -m pytest -q tests/test_query_field.py tests/test_quick_book.py tests/test_call_query.py
python -m experiments.adapter_fit fit val
python -m experiments.adapter_fit test test_masked
for part in val test test_masked; do python -m experiments.adapter_score "$part"; done
python -m experiments.adapter_route fit
python -m experiments.adapter_route test
python -m experiments.adapter_route test_masked
(
    export PYTHONPATH="$PWD/tmp/verify-env/lib/python3.13/site-packages"
    export OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 HF_HUB_DISABLE_PROGRESS_BARS=1
    for part in smoke pilot test; do
        python -m experiments.adapter_live "$part"
        python -m experiments.adapter_times "$part"
    done
)
```

The later versions of Transformers and the model setup are the same as in the direct library run. Keep training and score replays in the main environment. The faster matrix product can resolve very close comparisons differently. Check `adapter_live_test_check.csv` for every change. The ratio tables use *base time divided by method time*. A gain in a representation metric does not guarantee a better rank or a cheaper call.

## AJ. Local term maps and finite-time checks

Use the original library passage banks and all score and live caches from AI. The writing stage only needs the documents. Training and validation are separate stages. The three stored stages per book are useful for evaluation. At deployment each variant buys only its own maps. The 128-row calculation is a diagnostic on a smaller incidence matrix.

```sh
python -m pytest -q tests/test_source_terms.py tests/test_term_curve.py
for part in train val test; do python -m experiments.lexicon_bank "$part"; done
python -m experiments.lexicon_fit train val test samples fit
python -m experiments.lexicon_scores val
python -m experiments.lexicon_scores test test_masked
python -m experiments.lexicon_field
(
    export PYTHONPATH="$PWD/tmp/verify-env/lib/python3.13/site-packages"
    export OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 HF_HUB_DISABLE_PROGRESS_BARS=1
    for part in smoke pilot test; do
        python -m experiments.lexicon_live "$part"
        python -m experiments.lexicon_times "$part"
    done
)
```

The live audits read numerical references only **after** serving the queries. The timings charge the document bank, solve, packing, local storage, filtering and startup separately. The selected map is pinned in `output/lexicon/policy.json`. Use the same BLAS library if reproducing its exact ordering. The original implementation checks all shared baselines against AI on the same host.

## AK. Local co-occurrences without sampling cuts

Keep the term and contextual score references from AI and AJ. The compiled positions and Shimmer expansion are measured separately. Only the positional methods need the former. The six input families include four without BGE and two with it. Train all six scoring variants on matched observations in each family.

```sh
python -m pytest -q tests/test_coincidence.py tests/test_coincident_reader.py
python -m experiments.coincidence_data train val test
python -m experiments.coincidence_fit samples fit
python -m experiments.coincidence_scores val
python -m experiments.coincidence_scores test test_masked
python -m experiments.coincidence_grid
(
    export PYTHONPATH="$PWD/tmp/verify-env/lib/python3.13/site-packages"
    export OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 HF_HUB_DISABLE_PROGRESS_BARS=1
    for part in smoke pilot test; do
        python -m experiments.coincidence_live "$part"
        python -m experiments.coincidence_times "$part"
    done
)
```

The native extension takes positions in the original word sequence, with gaps for excluded tokens. The test reference sums over every possible segment boundary and includes repeated words. The score replay uses unaltered dot products. The live comparison prices the original and accelerated arithmetic on uncached requests. `coincidence_grid.csv` varies the survival rate or numerical grid with the selected interval predictor held fixed.

## AL. Exact projected quartet scores

Use the conditional models prepared in AH. The diagnostic compares 0 through 32 rounds of edge matching to the original exact projection, for each set size and each of the two ways of combining sizes. In `pivot_dynamics.csv` sizes 0 and 1 designate the joint and fixed-count mixtures. The timers for a given group and size repeat on each reported iteration. Count them only once. The ranking timer uses the joint mixture.

```sh
python -m pytest -q tests/test_pivot_law.py tests/test_quartet.py
python -m experiments.pivot_dynamics
python -m experiments.quartet_bench val
python -m experiments.quartet_bench test
```

The schedule is chosen by timing in development. It can change under machine load. The quartet phase checks the selected sets at both depths against a complete dense accumulation. All of these methods start with the same predicted conditional arrays. The full forecast costs in `pivot_cost_test.csv` and the earlier book pipeline remain outside this timer. Use `quartet_test_ratio.csv` for measured pair, kernel and joint comparisons within each width.

## AM. Reopening a window after a short reader

Finish AE, including the selected weights, before this stage. For a CPU-only mathematical test run `tests/test_repair_cost.py`. The selection, reference comparison and live timers use the Apple environment and the same frozen inputs as the preceding reader studies. Do not run any other GPU benchmark at the same time.

```sh
python -m pytest -q tests/test_repair_cost.py
python -m experiments.shortcut_repair
python -m experiments.shortcut_device cpu
python -m experiments.shortcut_live plan smoke
python -m experiments.shortcut_device gpu
python -m experiments.shortcut_live pilot test
```

`shortcut_hindsight.csv` minimizes reruns matching the final address when the student must run first. `shortcut_pick.csv` selects deployable rules using the training-side check set. Each `shortcut_live_*_reruns.csv` adds actual second passes to the original window cap. The common event table also contains their times. Estimates of dense linear and attention work are normalized to the 384-wide teacher. Inspect the live comparison for the actual price of the different architectures.

## AN. English NanoBEIR transfer

Use the original BGE, dictionary models, source-book training files, positional fits and official Ettin reference environment from X, AA and AK. The transfer download verifies each file against the [pinned release](experiments/transfer_sources.json). No code from the downloaded repositories executes. Keep the two environments distinct.

```sh
python -m experiments.transfer_fetch
python -m pytest -q tests/test_nano_order.py
export OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
(
    export PYTHONPATH="$PWD/tmp/verify-env/lib/python3.13/site-packages"
    python -m experiments.nano_data
)
python -m experiments.nano_rank smoke
python -m experiments.nano_rank
python -m experiments.nano_report
(
    export PYTHONPATH="$PWD/tmp/verify-env/lib/python3.13/site-packages"
    python -m experiments.nano_review
)
python -m experiments.nano_report review
```

The final report includes all original rankers. The first run of `nano_report` can be omitted. For a true cold rerun use a fresh working cache, since per-task BGE encodings and full reviewer responses include times from their original run. Public BM25 rankings are available without construction costs and must be excluded from speed claims. `nano_cost.csv` sums per-task time components. A 32-pair reviewer uses its own independently run forward pass. Prefix quality at smaller depths reuses the scores without pretending those calls were timed. `mem` records principal numeric tables, excluding dictionaries, text, Python state, models and transient work. The word table in Bekko is shared. See [the directions](NANOBEIR-RULES.md) for all fusion choices.

## AO. Joint retrieval by local semantic clues

Use the earlier text, vector and expansion assets from AK and the Bekko files from AN. This section does not depend on any NanoBEIR score. `clue_data` saves new document and query projections separately. A temporary copy of a query projection used while training is never passed into a timed search.

```sh
python -m pytest -q tests/test_clue_reader.py
export OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
python -m experiments.clue_data train val test
python -m experiments.clue_fit samples fit
python -m experiments.clue_scores val test test_masked
python -m experiments.clue_grid
(
    export PYTHONPATH="$PWD/tmp/verify-env/lib/python3.13/site-packages"
    for part in smoke pilot test
    do
        python -m experiments.clue_live "$part"
        python -m experiments.clue_times "$part"
    done
)
```

The live arithmetic audit expects the earlier timed coincidence runs for exactly the same stages. The suffix `same` repeats the offline order of floating-point operations including the wide normalization of the whole-query local vector. The faster path computes such vectors from the width in use. The setup charge includes the measured loading of each local table and shared word table. The timing intervals use identical sampled request blocks. Compare full pipeline costs separately from the isolated step counts in `clue_grid.csv`.

## AP. Stable segment gaps and shared prefix limits

Use the stored samples from AO and the prefix forecasts from AC. The second sequence needs the validation purchases of AM. Run separately when measuring time.

```sh
python -m pytest -q tests/test_clue_stable.py tests/test_repair_curve.py
python -m experiments.clue_stable fit
python -m experiments.clue_stable stress
python -m experiments.clue_stable run
OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 python -m experiments.early_route
```

The stability replay rechecks training row identities, weights, feature alignment and all original exact top-32 lists. The stress table reports per-call medians on small inputs and single calls at the largest sizes. Compare each method with its own exact-survival reference using `changed` and `sets32`. The fields prefixed `old_` use the original model and its original arithmetic. The timing for positive evaluation is extra work beyond the original feature calculation. The shared prefix oracle orders options after seeing all answers. It cannot be used as a deployed stopping rule.

## AQ. Future discounted credit and certifiable peer batches

Use AN and its reference model environment. Reuse the same 32-entry proposals and both released rerankers. The 400M model uses the same tokenizer and 384-token limit. The fold cache includes all fixed decisions to evaluate proposals after they are frozen.

```sh
python -m pytest -q tests/test_discount_curve.py tests/test_review_discount*.py tests/test_peer_spend.py
(
    export PYTHONPATH="$PWD/tmp/verify-env/lib/python3.13/site-packages"
    export OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 HF_HUB_DISABLE_PROGRESS_BARS=1
    python -m experiments.nano_large
)
python -m experiments.nano_purchase static
python -m experiments.nano_invoice static
python -m experiments.peer_choose
python -m experiments.nano_purchase large
python -m experiments.nano_invoice large
```

The weighted marked-address approximation uses a ridge coefficient 8, 16 bins and pseudocounts equivalent to 16 pooled observations. `static` denotes the 32M reranker over static fusion. `large` denotes the independent 400M model over identical candidates. Scores from alternative future purchases are only for labels on the earlier tasks, measurements and the expressly marked hindsight oracle. A peer comparison paid in advance only requires the opening observations and subsequent certified calls. The development ledger evaluates stored marginal paths and the audit also runs both causal implementations. The output configuration `peer.json` is selected on the 13 smaller transfer tasks. Its local development score is not a new held-out result.

## AR. Duplicate questions in public forums

Use the verified model files from AN and the versions in [the source manifest](experiments/forum_sources.json). Keep the 36 raw community files local. References, scores and trained decisions remain separate until grading.

```sh
python -m experiments.forum_fetch
export OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
python -m experiments.forum_index static
python -m experiments.forum_index bge
(
    export PYTHONPATH="$PWD/tmp/verify-env/lib/python3.13/site-packages"
    export HF_HUB_DISABLE_PROGRESS_BARS=1
    python -m experiments.forum_review full title
)
```

The two review stages refer to which proposal set to use. Each separately reads the title and full post. Token counts are for the actual paired input and verified against independent calls. Delete only the relevant derived arrays in a scratch copy to repeat timings. Queries are never shuffled across communities.

Wait for the corresponding corpus arrays. The first test uses 12 communities with a transferred policy. The second uses separate selection within the three development communities and reports the nine held out. The final first-stage diagnostics include the separate BGE pass.

```sh
python -m pytest -q tests/test_discount_moves.py tests/test_forum_zoom.py tests/test_forum_invoice.py
python -m experiments.forum_first dev
python -m experiments.forum_bids full
python -m experiments.forum_bids title
for view in a full title
do
    python -m experiments.forum_eval "$view"
    python -m experiments.forum_invoice "$view"
done
python -m experiments.forum_first all
```

## AS. Let any post compete for the next inspection

Use AR with the full static proposals. Keep the 50-question grouping and the last shorter queue. The selected rule and the controls are in [the access configuration](output/forum/access/methods.json). The follow-ups after the initial title comparison are exploratory.

```sh
export OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
python -m pytest -q tests/test_review_gradient.py tests/test_access_rank.py
python -m experiments.access_select
python -m experiments.access_eval
python -m experiments.access_invoice
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m experiments.gradient_mesh pilot
python -m experiments.gradient_mesh test
```

## AT. Learn the numerical field and test exact alternatives

Keep the one-thread settings in AS. Both numerical fitting stages use the same trained observation law. The test label scripts use question priors only, without test judgments. Apply the saved predictors to the actual ranked candidates in the reporting scripts. Numerical-only probes of synthetic laws use the same exported parameters. The direct crossing algorithm uses a C++17 extension compiled on first use.

```sh
python -m pytest -q tests/test_brush.py tests/test_flip_price.py
python -m experiments.brush_labels fit
python -m experiments.brush_fit pilot
python -m experiments.brush_fit fit
python -m experiments.brush_labels test
python -m experiments.brush_report
python -m experiments.brush_pair pilot
python -m experiments.brush_pair fit
python -m experiments.brush_pair labels
python -m experiments.brush_matched_score
python -m experiments.flip_report pilot
python -m experiments.flip_report scale
python -m experiments.flip_report test
```

[Original objective](BRUSH.md) · [Parameter matching](BRUSH-MATCH.md) · [Integrated crossing counts](FLIPS.md). The last two tests began after inspecting the first. In the matched fit an integral-only validation checkpoint is selected for both arms. The original two derivative fits are also checked at their original joint criterion. The matched fitting script checks numerical consistency on the recorded software stack and will flag changed optimization trajectories on other stacks.

## AU. Actual forum reader service

Use AR through AT, the public Ettin model in the Mac environment and the same model conversion as the earlier device studies. Use a fresh scratch tree for timing. The test job records complete groups under `tmp/forum` and can resume those groups if interrupted. Previously completed groups are retained with their original clocks. Keep potential reference outputs separate from the reader and verify receipts after every group.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_forum_serve.py
python -m experiments.forum_tape pilot
python -m experiments.forum_tape test
python -m experiments.forum_counter fit
python -m experiments.forum_counter pilot
python -m experiments.forum_counter all
python -m experiments.forum_live cpu
python -m experiments.forum_times cpu
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
for phase in pilot test
do
    python -m experiments.forum_live "$phase"
    python -m experiments.forum_times "$phase"
done
```

The CPU and device preflights use partial queues. Treat their full-index preparation and search columns as bookkeeping checks only. The complete comparison includes all questions. The stage called `area` uses the original exact 16-node solver. The independent alternative in AT was developed after the service design was fixed.

## AV. Table lookup and adaptive numerical precision for a review queue

Complete AS and AT first. The approximation and the exact solvers receive the same priors, laws and offers. The time comparison charges sorting the whole batch and choosing the affordable items. It does not charge the first pass that generates the priors or the later teacher calls. The reference score cache is used to check outputs. Both timing and the selected parameters depend on the machine. Preserve the release copy of `output/brush/rank.json` for a replay of the exact selection.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_tier_field.py tests/test_purchase_cert.py \
    tests/test_rank_bracket.py tests/test_rank_receipt.py
python -m experiments.tier_cases compile
python -m experiments.tier_cases test
python -m experiments.tier_report pilot
python -m experiments.tier_report test
python -m experiments.rank_select
python -m experiments.rank_pay pilot
python -m experiments.rank_mesh pilot
python -m experiments.rank_pay test
python -m experiments.rank_mesh dev
python -m experiments.rank_mesh test
```

The two pilots use Android. The selection step compares 45 settings using three timings per community, sums by repeat and takes the median of those sums. For the nine evaluation communities use five timings of each alternative, randomized within each block. Sum the community medians, then resample whole communities jointly for ratios. The mesh command measures the independent interval for each level. It rescales weighted bins separately at each resolution and requests singleton cells at zero. The actual solver uses nested partitions, so small differences at the same nominal level are expected. Exact receipts, errors and changes in original candidate order have independent columns.


## AW. Seventeen statements, one reading pass

Use [ContractNLI](CLAUSES.md), the locally downloaded `tmp/bge` model from the book commands and the full torch environment. Preserve the archive without extraction. The external reader comparison uses a fixed repository revision, an explicit hash check and a weights-only loader. The public development score archive permits an independent check of both probabilities and labels. These neural downloads, intermediate scores and newly trained weights are outside the results package.

```sh
mkdir -p tmp/clauses/bert
curl -fLSs --retry 3 'https://stanfordnlp.github.io/contract-nli/resources/contract-nli.zip' -o tmp/clauses/source.zip
python -c 'from src.clause_data import validated; print(validated())'
base='https://huggingface.co/nikotang/span-nli-bert-base/resolve/3f85716375c4406bd3e98d095b2e806ec8951741'
for asset in config.json conf.yml added_tokens.json vocab.txt result.json pytorch_model.bin
do
    curl -fsSL --retry 3 "$base/$asset" -o "tmp/clauses/bert/$asset"
done
shasum -a 256 -c CLAUSES_NIKO.sha256
python -m pytest -q tests/test_clauses.py tests/test_clause_*.py tests/test_claim_*.py tests/test_obligation.py tests/test_show_evidence.py tests/test_coupled_views.py tests/test_anchor_views.py
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
python -m experiments.clause_public smoke
python -m experiments.clause_public dev
python -m experiments.clause_fit smoke
python -m experiments.clause_fit fit
python -m experiments.clause_inference dev
python -m experiments.clause_lex dev
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m experiments.clause_exit dev
for model in lexical external shared early rank reverse average mix_selected mix_half
do
    python -m experiments.clause_calibrate dev "$model"
    python -m experiments.clause_views dev "$model"
    python -m experiments.clause_joint dev "$model"
done
for model in lexical external shared
do
    python -m experiments.clause_anchor dev "$model"
done
python -m experiments.clause_mesh dev external
python -m experiments.clause_mesh dev shared
python -m experiments.clause_grade lock
python -m experiments.clause_grade dev
python -m experiments.clause_grade check
```

The fit runs ten epochs. The locked assessment uses the resulting weights, development choices and recorded hashes. For a fresh run, keep the resulting selection files and generated hashes together. Rerunning training while comparing to an unrelated earlier digest does not check the new run.

```sh
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
python -m experiments.clause_public test
python -m experiments.clause_inference test
python -m experiments.clause_lex test
python -m experiments.clause_exit test
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for model in shared early mix_selected mix_half rank reverse average lexical external
do
    python -m experiments.clause_calibrate test "$model"
    python -m experiments.clause_views test "$model"
    python -m experiments.clause_joint test "$model"
done
for model in shared lexical external
do
    python -m experiments.clause_anchor test "$model"
done
python -m experiments.clause_mesh test shared
python -m experiments.clause_grade test
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
python -m experiments.clause_service pilot
python -m experiments.clause_times pilot
python -m experiments.clause_service throughput
python -m experiments.clause_service test
python -m experiments.clause_times test
```

See [choice rules](CLAUSES-CHOICE.md), [depth](CLAUSES-DEPTH.md), [caps](COUPLED-VIEWS.md), [price schedules](ANCHORS-VIEWS.md), [numerical grid](CLAUSES-MESH.md) and [service](CLAUSES-SERVICE.md). The throughput comparison and the paired interleaved timing on selected documents answer different questions.

## AX. Pay for overlapping source language once

Use AW and the same archived folds. The following order keeps the shared reader's test grades separate from the development-only choice files. Only the public reader's development panel is used for debugging or improving the new joint search. The pilot uses the first three public development records.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_sheet*.py tests/test_nest*.py tests/test_claim_sheet.py tests/test_claim_mixture.py tests/test_claim_log.py tests/test_claim_integer.py
python -m experiments.sheet_menu pilot external
python -m experiments.sheet_report pilot external
for phase in dev test
do
    for model in external lexical shared
    do
        python -m experiments.sheet_menu "$phase" "$model"
        python -m experiments.sheet_report "$phase" "$model"
    done
    python -m experiments.sheet_report "$phase" compare
    python -m experiments.sheet_extremes "$phase"
    if [ "$phase" = dev ]
    then
        python -m experiments.nest_benchmark external
    fi
    for model in external lexical shared
    do
        python -m experiments.nest_solve "$phase" "$model"
        python -m experiments.nest_grade "$phase" "$model"
    done
done
```

The original experiment writes 99 choices per reader. The additional search uses the feasible broad-first and small-first solutions and globally valid independent bounds. Its table reports the additional optimization time and two versions of preceding costs as specified in [the frozen design](SHEET-NEST-CHOICE.md). `nest_probe_external` is a development study before adding the joint affine table.

## AY. A million positions without a neural download

Use the CPU environment with C++17 and a compiler supporting unsigned 128-bit integers. Run sequentially. The largest linear sweep uses more than one gigabyte of process memory on the recorded setup. These experiments never construct every subset or a square grid at that length.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m experiments.claim_scale
python -m experiments.anchor_scale all
python -m experiments.sheet_scale
python -m experiments.sheet_extremes stress
python -m experiments.sheet_integer
```

The first two measure options for a single chain. The last three use one or seventeen topics. `sheet_integer.csv` includes digests of the input arrays and the verified order. It also gives exact rational endpoints for the weight that suppresses the last nonempty proper view. The experiment checks the analytic prediction against numerically computed slopes without using those slopes to prove optimality.

## AZ. Selecting a second reader before looking at its answer

Follow [AW](#aw-seventeen-statements-one-reading-pass). Use its calibrated development and test arrays. The [plan](SECOND-OPINION.md) and [selection rule](SECOND-OPINION-FIT.md) separate the full-information bound from the estimated value of buying a real specialist. The numerical kernel and the small synthetic tests can run without a neural checkpoint.

```sh
python -m pytest -q tests/test_opinion*.py
python -m experiments.opinion_mesh law
python -m experiments.opinion_select
python -m experiments.opinion_grade dev
python -m experiments.opinion_mesh dev
python -m experiments.opinion_live pilot
# After completing the test reader runs in AW, leave the choices untouched.
python -m experiments.opinion_grade test
python -m experiments.opinion_mesh test
python -m experiments.opinion_live test
```

On development, `opinion_select.csv` uses out-of-fold estimates for the learned spending comparison. `opinion_scores_dev.csv` checks the serving code with the final model, which was fitted to all development gains. That second number for a trained controller is in-sample. The primary and the selected disagreement controller use no gain regression. The test service implements the actual selected direct controller, `class_change`. If refitting selects a different control, extend its live implementation before reporting a direct service comparison. The service runs the complete specialist branch once and shares that exact subtotal between the full and specialist-only timers. Its first and two partial branches execute afresh. Pilot timings use a single document and final calibrations for validation of code paths, not quality estimation.

The compact payment masks and window identities are saved in `tmp/clauses/opinion-paid-*.npz`. Their row-level decisions at 1/8 also appear in `results/opinion_pairs_*.csv`. Random and uniform controls are expectations of additive scores, so no macro F1 is attributed to their fractional inclusion probabilities. For individual risks inspect `opinion_diagnosis_*`. For group-level bootstrap intervals on paired differences use `opinion_diff_*`. The numerical mesh run computes complete second-reader laws for diagnosis after allocating the budget. The live service only calls paid windows on the two partial paths.

## BA. How much does a nonempty requirement set help?

Use the one-pass features and fits from [AW](#aw-seventeen-statements-one-reading-pass) and [AZ](#az-selecting-a-second-reader-before-looking-at-its-answer). The [idea](NONEMPTY.md) and [selection](NONEMPTY-FIT.md) were frozen separately. For a fresh run, train all four profiles and preserve their choices before running any test grade. The input labels `one`, `early`, `two` and `paid` refer to the normal orientation, the six-layer exit, both packing orientations and the additional specialist.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_nonempty.py
for key in one early two paid
do
    python -m experiments.nonempty_select "$key"
done
for key in one early two paid
do
    python -m experiments.nonempty_grade "$key"
done
```

The serialized fits live in `output/nonempty/`. The selector logs optimizer limits. Count a run reaching the limit even when the objective has almost converged. The test readout time excludes production of features by neural and lexical readers. [An extra diagnostic](CLARIFICATIONS.md) in the unmodified baseline was corrected. Use the current scripts and results. These steps alone require no public Laya scores.

## BB. Comparing packed evidence readers

Follow BA. The [comparison](CLEAN.md) checks an independent public implementation, reproduces its results, and measures three different precision averages. The free public score files are pinned in [the score manifest](experiments/clean_sources.json). All downloaded arrays stay under `tmp/clauses/laya`. For an existing cache omit `download`.

```sh
python -m pytest -q tests/test_clean*.py
python -m experiments.clean_fetch download
python -m experiments.clean_choose dev
python -m experiments.clean_grade first
python -m experiments.clean_grade external
```

The first command using public predictions checks coverage, valid identifiers and the overlap split. The test scripts use the full official split, the 109 dissimilar documents and the 14 similar ones. Read the parity, random and paired results alongside the averages. The public predictions are fixed. The threshold selection for new methods uses development predictions only.

### Time the actual readers

The [timing comparison](CLEAN-LIVE.md) needs the additional [network files](experiments/laya_sources.json) and public implementation. The release includes the model's configuration and base revision. It uses the foundation environment from `requirements-macos.txt`, with this small overlay for its pinned source. Keep the environment separate from the independent specialist in AW. These are online setup steps.

```sh
uv pip install --no-deps --target="$PWD/tmp/laya-env" \
    'laya==0.3.21' 'pysbd==0.3.4' 'peft==0.21.0' \
    'accelerate==1.15.0' 'psutil==7.2.2' \
    'laya-evidence @ https://github.com/subhamoy-basu/laya-evidence/archive/c03ccbd2b0537a11ead74e6746c1dc2578eec7cc.zip'
python -m experiments.laya_fetch download
```

Run the services without network access. The recorded machine used two CPU threads and had concurrent work. The group schedule randomizes reader order. The service comparison includes reading, planning, returning the original text and serialization. Setup and the uncharged stages are given in the protocol.

```sh
(
    export PYTHONPATH="$PWD/tmp/laya-env"
    export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
    export HF_HUB_CACHE="$PWD/tmp/clauses/laya-net/hub"
    export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=2
    python -m experiments.clean_live pilot
    python -m experiments.clean_live test
)
python -m experiments.clean_times
```

Use `test resume` only for an interrupted run with the same configuration. The costs and scores are reconstructed from every group's live outputs, including the final three documents. Inspect `clean_live_parity.csv` before transferring conclusions from the archived scores. Never multiply a published GPU throughput by a local CPU time to estimate speed.

## BC. Does the order of the statements affect the evidence?

After BB, keep the same powered-on engine configuration and use the fresh [permutation experiment](PERMUTATION.md). Run the following in the same environment as BB. The experiment is CPU-only. Every scheduled group has a verified partition of the input claims.

```sh
python -m pytest -q tests/test_pack_permutation.py
(
    export PYTHONPATH="$PWD/tmp/laya-env"
    export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
    export HF_HUB_CACHE="$PWD/tmp/clauses/laya-net/hub"
    export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=2
    python -m experiments.pack_permutation pilot
    python -m experiments.pack_permutation test
)
python -m experiments.permutation_grade
```

The upstream `nsweep_groups` routine uses the original document order to consume random permutations. Only after assigning those permutations do we serve four documents in each group in digest order. These data allow a same-device comparison with the original order at both widths and a matched-order comparison with each saved release. `permutation_changes.csv` checks actual replies using document boundaries. The `combined` diagnostic averages the two evidence probabilities, taking the sign from the higher score with the smaller sign ID winning an exact tie. Both runs count. This is a sensitivity test without a speed claim.

## BD. Estimating interval responses on additional scientific papers

The [scope](SUBVIEW.md), [training](SUBVIEW-FIT.md), [internal checks](SUBVIEW-CHECK.md) and [outcome](evidence/SUBVIEW.md) depend on the eight earlier SciZoom shards, earlier training, test and selection article registers, word and sentence predictions, and the protected edit graph. Complete the ladder, alignment, first and edit studies first. Confirm the previous article inventory before building the remainder. There should be 919 new items and 1,263 calibration papers. The remaining papers have the prefix `ladder_rest`. Use the reference version of Transformers for the two neural preprocessing stages and the ordinary pinned environment for the other stages.

The following commands are for an **independent replication in a scratch copy**. Some experiment-specific checksums include timers or a whole serialized model. Keep the distributed manifests and outputs intact elsewhere. Where rebuilding necessarily produces a new hash, write the replication's hashes in that copy, after training or selecting and before using the corresponding labels. A comparison of original output hashes should use the released files, before regeneration. Record differences in counts and choice independently. Do not repair a modeling difference by replacing a saved input silently.

```sh
export REFSITE="$PWD/tmp/verify-env/lib/python3.13/site-packages"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_subview*.py
python -m experiments.subview_data data
PYTHONPATH="$REFSITE" OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 python -m experiments.subview_data encode
python -m experiments.subview_data input
PYTHONPATH="$REFSITE" OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 python -m experiments.subview_data field
python -m experiments.subview_data predict
python -m experiments.subview_data graph
python -m experiments.subview_build
python -m experiments.subview_fit
python -m experiments.subview_read dev
python -m experiments.subview_policy dev
shasum -a 256 output/subview-*.npz output/subview-policy.json results/subview_selection.csv >SUBVIEW_FROZEN.sha256
for part in older remaining
do
    python -m experiments.subview_read "$part"
    python -m experiments.subview_policy "$part"
    shasum -a 256 "results/subview_decisions_$part.npz" >"SUBVIEW_$part.sha256"
done
for part in older remaining
do
    python -m experiments.subview_grade "$part"
    python -m experiments.subview_report "$part"
    PYTHONPATH="$REFSITE" OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 python -m experiments.subview_cosine "$part"
    PYTHONPATH="$REFSITE" python -m experiments.subview_report "$part" cosine
done
```

The corresponding predictions must be made before that part's outcome is used. It is also possible to train the following direct and subset controls before grading this section. The 1,044 previously tested articles and 176 additional older articles are the `older` group. The shared comparison includes both. Certain diagnostic checks use private arrays in `tmp/` created by the prediction commands. Running only a grading command against the distributed table is insufficient.

## BE. Reordering, protected views and separated quotations

Follow BD. [Contiguous expansion](evidence/ROUTE.md) fixes the earlier direct nested view. The extra fit predicts an interval without imposing the field consistency condition. The [whole-quotation follow-up](evidence/QUOTES.md) tests fixed-size boundaries, an exact finite order search, and two matched types of set supervision. Preserve the discovered order and the actual word costs. The geometry can change without altering a single final extract.

```sh
python -m pytest -q tests/test_route*.py tests/test_quotation*.py
python -m experiments.route_fit
shasum -a 256 output/route-direct-*.npz results/route_fit.csv >SUBVIEW_ROUTE_TRAINED.sha256
python -m experiments.route_controls
shasum -a 256 results/route_selection.csv output/route-controls.json >SUBVIEW_ROUTE_CHOICE.sha256
python -m experiments.quotation_build
python -m experiments.quotation_fit
shasum -a 256 output/sets-*.npz results/quotation_fit.csv >SUBVIEW_SETS_FROZEN.sha256

for part in older remaining
do
    python -m experiments.route_read "$part"
    shasum -a 256 "results/route_decisions_$part.npz" >"SUBVIEW_ROUTE_$part.sha256"
    python -m experiments.closure_read "$part"
    shasum -a 256 "results/closure_screens_$part.npz" >"SUBVIEW_CLOSURE_$part.sha256"
    python -m experiments.quotation_read "$part"
    shasum -a 256 "results/quotation_plans_$part.npz" >"SUBVIEW_QUOTES_$part.sha256"
    python -m experiments.sets_read "$part"
    shasum -a 256 "results/sets_plans_$part.npz" >"SUBVIEW_SETS_$part.sha256"
done
for part in older remaining
do
    python -m experiments.route_grade "$part"
    python -m experiments.route_report "$part"
    python -m experiments.closure_grade "$part"
    python -m experiments.closure_report "$part"
    python -m experiments.quotation_grade "$part"
    python -m experiments.quotation_report "$part"
    python -m experiments.sets_grade "$part"
    python -m experiments.sets_report "$part"
done
```

The paired differences in `route_diff_remaining.csv`, `quotation_diff_remaining.csv` and `sets_diff_remaining.csv` have distinct primary families. Filter by `primary=1`. The reference-assisted scores describe limits within their feasible set. They are never predictions.

## BF. Every width, sparse windows and the price of a jump

The [known-question index](evidence/WINDOWS.md) needs the public-domain demonstrations and the complete edition sources prepared in the book study. The [evidence screens](evidence/SCROLL.md) and [jump price study](evidence/GALLERY.md) additionally need the frozen inputs of M, including `explanations/signals-*.npz`, and the complete source score and evaluation files. The engineering checks include all 20 test labels. All masks and plans are created before that comparison uses source targets. The earlier alignment and search evaluations already used these books.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_window*.py tests/test_scroll.py tests/test_gallery*.py
for stage in scale books
do
    python -m experiments.window_lookup "$stage"
    python -m experiments.window_report lookup "$stage"
    python -m experiments.window_schedule "$stage"
    shasum -a 256 "results/window_schedules_$stage.npz" >"SUBVIEW_WINDOWS_$stage.sha256"
    python -m experiments.window_report progress "$stage"
done
python -m experiments.window_address
shasum -a 256 results/window_addresses.npz >SUBVIEW_WINDOWS_PLANS.sha256
python -m experiments.window_grade
python -m experiments.window_results
python -m experiments.gallery_time check
python -m experiments.gallery_time scale
python -m experiments.gallery_time books
python -m experiments.gallery_choices
shasum -a 256 results/gallery_choices.npz >GALLERY_SCREENS.sha256
python -m experiments.gallery_grade
python -m experiments.gallery_report
```

In `window_evidence.csv` and `gallery_evidence.csv` a limit of zero means the average over the four positive budgets. In `gallery_calls.csv` grid zero means checking each of the 512 candidate release prices. The separate million-position task checks all transitions algebraically and streams only the prescribed grid of full masks. The planning timers use already available integer source IDs or predicted priorities. The time to index a book and infer the priorities remains outside these numbers.

## BG. A second clue inside a shared theme

The [common-term study](MOTIFS.md) builds on the complete editions, out-of-fold `full` fragment scores on the 16 training titles, full-model scores on the other titles, and `pivot_val_books.csv` and `pivot_test_books.csv` for the earlier conditional comparison. The papers, contracts and question encodings of other panels play no role here. The selected reader received one request and a complete edition with 512 proposals. Rebuild in this order.

```sh
python -m pytest -q tests/test_motif*.py
python -m experiments.motif_data train val
python -m experiments.motif_fit train val
python -m experiments.motif_pilot
python -m experiments.motif_walk train val
python -m experiments.motif_rank train val
python -m experiments.motif_select
python -m experiments.motif_data test
python -m experiments.motif_fit test
python -m experiments.motif_walk test
python -m experiments.motif_rank test
for part in val test; do
    python -m experiments.motif_read "$part"
    shasum -a 256 "results/motif_decisions_$part.npz" >"MOTIFS_DECISIONS_$part.sha256"
    python -m experiments.motif_grade "$part"
done
python -m experiments.motif_time
```

The regular prediction path checks a twenty-step calculation against the chosen single transition. The timing check repeats both with the order randomized within question and verifies the retained scores. It does not time the prerequisite neural retrieval. The original 35 and 37 streams share an edition and are a single timing cluster. The primary evidence analysis uses 19 titles excluding the mismatched label. Digests for newly fitted model files may change because CatBoost stores training metadata. Check the numerical predictions and decisions, retaining the original manifests separately before replacing them in a reproduction folder.

## BH. What if a quotation benefits just one statement?

[Post-hoc separation](evidence/SOLE.md) uses the results from AX. Generate all six sets of saved development and test masks before grading new policies. The prior 109-document filter comes from BB. The first command works on the archived aggregate files alone. The following steps need the original inputs, calibration and source spans. The two policy readers use no labels. The grades use the release data and verify the earlier displays.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m experiments.sheet_transfer
python -m experiments.sole_read dev shared
python -m experiments.sole_grade dev shared
for model in shared external lexical
do
    python -m experiments.sole_read test "$model"
    python -m experiments.sole_grade test "$model"
done
python -m experiments.sole_check repair
python -m experiments.sole_check paired
python -m experiments.sole_check_grade
python -m pytest -q tests/test_sole*.py
```

The repair runs each previously unresolved document-method with a higher search limit. It resolves the initially failed plans separately from the fresh two-pass time comparison. The timings are stage totals on the same host as the other CPU runs, with concurrent model jobs. The solved views are compared before any scores are compared.

## BI. Exact prices in an independent field

This [precision study](evidence/DYADIC.md) reuses the generators from AY. It needs no learned weights or text. The loss of relative order at a floating price is evaluated separately from the agreement of the supported set sequence at every recorded cost. Both studies use generated inputs. The second uses a separately seeded stream for the random prices.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_dyadic*.py
python -m experiments.dyadic_run pilot
python -m experiments.dyadic_run test
python -m experiments.dyadic_price pilot
python -m experiments.dyadic_price test
```

The first pair reports counts at the union of all recorded word changes. The second pair stresses adjacent machine prices. Compilation, conversion, proof checks and vectorized query time are different columns. Read `peak_so_far` and `rss_peak` as cumulative process maxima, not the size of the saved index. The scripts intentionally use the exact binary fractions of the input floats.

## BJ. Conditional competition and reopening a discarded candidate

Obtain the SQuAD and adversarial archives, prior, reader, locator, the response plans through AE and the registered passage prices in Z. These stages use the full Apple environment. The comparison called `contest` implements [the first decision problem](CHAMPION.md), while `reopening` implements [the location task](REOPENING.md). The earlier AM run instead starts with a shorter neural network.

```sh
python -m pytest -q tests/test_contest.py tests/test_rank_{bracket,grid,motion,receipt}.py
python -m experiments.contest_fit
python -m experiments.contest_select smoke select
python -m experiments.contest_eval check test adv
python -m experiments.contest_live plan smoke
python -m experiments.contest_live pilot test
python -m experiments.reopening_fit
python -m experiments.reopening_select
python -m experiments.reopening_eval check test adv
python -m experiments.reopening_compare smoke check test adv
python -m experiments.reopening_grid check test adv
python -m experiments.reopening_live plan smoke
python -m experiments.reopening_live pilot test
```

The timing drivers execute long fresh sweeps and the reporting code. Give each exclusive use of the GPU. The pilot uses training-side questions. The 10,000 distinct questions in the live comparison use both new packing and new arithmetic. Costs and agreement on the full 10,570 examples in replay are different measurements.

## BK. Paying for the audit

Use the SQuAD and adversarial inputs through BJ and the earlier three [MRQA splits](experiments/mrqa.py) including [the locator transfer](experiments/challenge_transfer.py). Obtain the unmodified BGE, reader, prior and main locator. Six more development files are checked against the published digests. The two build commands use two CPU threads and cache all eight replies. They can take hours. The first gives a table named after DROP for four collections and the second a table named after TriviaQA-web for two. Use the same batch, libraries, tie rules, sample seeds and row order for comparisons with the saved tables.

```sh
python -m pytest -q tests/test_finite_audit.py tests/test_audit_*.py
python -m experiments.witness_fetch
python -m experiments.witness_data metadata
python -m experiments.witness_data prepare
python -m experiments.witness_build DROP DuoRC.ParaphraseRC RACE RelationExtraction
python -m experiments.witness_build TriviaQA-web SearchQA
python -m experiments.witness_report overlap
python -m experiments.witness_report check test adv
python -m experiments.witness_report DROP DuoRC.ParaphraseRC RACE RelationExtraction
python -m experiments.witness_report TriviaQA-web SearchQA
```

These commands retain the fitted survey predictor and locked choices. The report checks all `WITNESS*.sha256` files, including fitted bytes, times and selected tables. For a fresh fit run `python -m experiments.witness_fit train` and then `python -m experiments.witness_select select` in a second copy, after preparing the earlier inputs. Compare numerical predictions and the selected names separately. Retraining writes new timing metadata and can make checkpoints byte-different. A new locked run requires its own digests of the new fit and choices. Keep the originals in the release intact. The survey is distinct from `witness_eval`, a much earlier experiment on protecting words in extracts.

## BL. Learning the value of continuing

Use BK's input arrays, predictors and saved draws. The three held-out development folds use the matching leave-one-source-out predictor. Keep the frozen models for this replay.

```sh
python -m pytest -q tests/test_stop_curve.py tests/test_stop_path.py
python -m experiments.continue_check
python -m experiments.continue_grid
python -m experiments.continue_report check test adv
python -m experiments.continue_report DROP DuoRC.ParaphraseRC RACE RelationExtraction
python -m experiments.continue_report TriviaQA-web SearchQA
```

For retraining use a separate copy. Move existing `results/continuation_{neural,forest}_*.csv` logs aside in that copy because the fit refuses to append to previous timing records. Run these four commands before the checks.

```sh
python -m experiments.continue_fit neural
python -m experiments.continue_fit forest
python -m experiments.continue_select fit
python -m experiments.continue_select select
```

The simulated comparisons hold survey membership fixed across policies. Each task's `continuation_paired` limits are quantiles over those assignments. The analytic expectations in `continuation_scores` integrate over all of them. Neither is a measurement of fresh neural service time.

## BM. One audit for all reading depths

The rank enumeration and the incremental purchase tests are CPU-only and require no downloaded data. The empirical comparison reuses BK's immutable replies, development-selected ranker and question order. It reads no new model outputs until a callback supplies them to the live policy.

```sh
python -m pytest -q tests/test_slider_band.py tests/test_slider_service.py
python -m experiments.slider check
python -m experiments.slider test
```

In `slider_curve_test.csv` each row applies from `start` through `end` inclusively. Weight a row by `end - start + 1` to recover the averages over caps in `slider_cost_test.csv`. The `previous` row is an extra 1% comparator with a different audit size. `slider_service_test.csv` contains a single seeded path through every distinct setting, a return sweep, then a complete census. `new` counts actual callback purchases. `used` counts the entire displayed prefix, including previously acquired items. The controller time omits neural inference.

## BN. Short-first verification

Use the paired width replies, raw sources, retrieval and locator artifacts through BJ, plus the original SQuAD training file. The replay uses the ordinary Python environment. For a live run use the Apple environment and give the device a single job at a time. The three extra panels are held out of the controller fitting and selection. The public reader may have seen the source data in training.

```sh
python -m pytest -q tests/test_recovery.py tests/test_recovery_times.py
python -m experiments.recovery_panels
python -m experiments.recovery_fit train
python -m experiments.recovery_prices smoke
python -m experiments.recovery_prices screen
python -m experiments.recovery_prices report
python -m experiments.recovery_select
python -m experiments.recovery_eval check test adv
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
python -m experiments.recovery_live plan smoke
for part in pilot test part1 part2 part3
do
  python -m experiments.recovery_live "$part"
  python -m experiments.recovery_times "$part"
done
python -m experiments.recovery_times combined
```

The replay saves one unsigned-byte tuple per question and distinct policy. The four entries are the selected rank (zero based), output width code, first width code and the eight second-wave purchases in big-endian bit order. `recovery_access_*.csv` reports independent access tests on key configurations. The timed service records exact character locations and per-block charges. `combined` pools only the three additional panels. Any result on the original test remains an exploratory comparison. Rebuild the earlier rank archives to run the check against the older order.

## BO. Buy just the specialist windows that matter

Use the first-stage and specialist files from AW through BB including the official segmentation, dev folds and public predictions. The [marker experiment](MARKERS.md) prices positive span decisions under a fixed inventory of 17 statements. The support sets of adjacent specialist windows determine whether an observation is available. The [grade](experiments/marker_grade.py) uses the intersection of eligible markers and protected test documents, retaining the original four-document purchase groups for resampling.

```sh
python -m pytest -q tests/test_marker_buy.py tests/test_marker_plan.py tests/test_marker_service.py
python -m experiments.marker_inputs dev test
python -m experiments.marker_fit
python -m experiments.marker_select
python -m experiments.marker_replay
python -m experiments.marker_grade
(
    export PYTHONPATH="$PWD/tmp/laya-env"
    export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
    export HF_HUB_CACHE="$PWD/tmp/clauses/laya-net/hub"
    export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=2
    python -m experiments.marker_live pilot
    python -m experiments.marker_times pilot
    python -m experiments.marker_live test
)
python -m experiments.marker_times
```

An initial training attempt exceeded the iteration limit before any selection. The final implementation changes coordinates by the initial penalized Hessian and allows more iterations at a tighter tolerance on the same objective. The original implementation is [archived](history/marker_channel.py.txt). Review the optimization logs in `marker_fit.csv` and root bounds in `marker_certificate_test.csv`. The latter certify the model's approximate ratio calculation. They leave the probabilities and the held-out evidence scores to be tested separately. The [clock](MARKERS-LIVE.md) buys the selected windows anew.

## BP. Let the second observation have its own width

Reuse all four [recovery archives](RECOVERY.md) from BN and their fitted opening models. The 3,072 training and 3,072 screening questions remain separate. The screen creates more than fifty thousand rows. The [choice file](output/radius.json) must precede grading.

```sh
python -m pytest -q tests/test_radius.py
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
python -m experiments.radius_fit train
python -m experiments.radius_prices smoke
python -m experiments.radius_prices screen
python -m experiments.radius_select
python -m experiments.radius_eval check test adv
```

The [replay](experiments/radius_eval.py) saves each distinct policy once. Each row of `radius_choices_*.npz` stores rank, returned width, opening width, initial-answer flag, then eight subsequent width codes in retrieval order, all unsigned bytes. Code zero for a subsequent candidate means no purchase. At the opening it denotes the cheap locator. Hard and late strata use reference labels only during grading. See [measurements](evidence/RADIUS.md).

## BQ. Keep those purchases and change the final ranking

Use BP first. [The fit](RIVALS-FIT.md) uses CatBoost and a separate native C++ integration sweep. The first run of the sweep builds a small extension in the temporary directory using pybind11. The reference score arrays stay outside the decision function.

```sh
python -m pytest -q tests/test_rivals.py
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
python -m experiments.rivals_fit direct law
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m experiments.rivals_eval check
python -m experiments.rivals_eval test adv
```

The development pass locks [the rules](output/rivals.json) before either evaluation. In `rivals_indices_*.npz`, column names are in `methods`. Index 0 selects the first observation. Other indices select the corresponding paid follow-up in retrieval order starting at 1. The [report](evidence/RIVALS.md) distinguishes contrasts fixed before evaluation from all the diagnostics. In each contrast table `low2` and `high2` are the wider two-sided 97.5% bounds. Only the two designated agreement contrasts on ordinary questions use that adjustment as a family.

## BR. Value of a specialist response for the current word limit

Use BO's nested forecasts, frozen signal model and official specialist probabilities. The development selector chooses the mixture and the log display. The order stage prices and commits 53 window lists before grading. No public specialist or human answers are required to compute the window list at evaluation time.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_hinge.py tests/test_hinge_plan.py
python -m experiments.hinge_select
python -m experiments.hinge_order
python -m experiments.hinge_grade
```

The [results](evidence/HINGE.md) compare independent display choice, nested choice and the availability of one or more signals in the same statement. The two signal calculation uses the best individual gains among markers released by the main buyer. Replay checks use the frozen window and marker masks from `hinge_orders.npz`. The single-signal mask deliberately uses fewer than the number of observable replies.

## BS. Share a reading budget within one document

Keep BR and the earlier BO public-service receipts for the numerical comparisons. Compiling the native price calculator requires a C++17 compiler and pybind11. The tests compare the reduced problem with the unpruned integer optimization and with enumeration.

```sh
python -m pytest -q tests/test_elastic.py
python -m experiments.elastic_select
python -m experiments.elastic_grade
(
    export PYTHONPATH="$PWD/tmp/laya-env"
    export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
    export HF_HUB_CACHE="$PWD/tmp/clauses/laya-net/hub"
    export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=2
    python -m experiments.elastic_live pilot
    python -m experiments.elastic_live test
)
python -m experiments.elastic_times pilot
python -m experiments.elastic_times test
```

The [adaptive display](evidence/ELASTIC.md) charges every quotation in every answer. A ceiling computed from the key is outside the planner. Compare [what was fixed](ELASTIC-FIT.md), [the calibration](results/elastic_choice.csv), [the focused comparisons](results/elastic_effects.csv) and [the measured service design](ELASTIC-LIVE.md). For an interrupted fresh run, appending `resume` to the live test checks the group order and reuses only completed group files. Disclose a restart because common setup may need remeasurement. The last step compares ordered public sweeps with their previous ordered traces from CLEAN and separately with the released score arrays. The import and setup times are disjoint from request timing.


## BT. Keep an initial quotation when individual word limits change

Use the outputs of BS, including the development choice of the reader. These commands do not depend on fresh execution of the timed model.

```sh
python -m pytest -q tests/test_retain.py
python -m experiments.retain_select
python -m experiments.retain_grade
```

The [protected display study](evidence/RETAIN.md) checks the source counts against the main elastic rows before writing the new comparisons. The [chosen rule](output/retain.json) cannot be silently replaced by the selection command. First-hit probabilities refer to whole source units in this inventory.

## BU. Two transfers of the fixed display policy

Use the full torch and transformers environment, the base BGE and MS MARCO downloads, and the same C++ build tools as BS. The [study](evidence/TRANSFER-ZOOM.md) uses three public data archives. The fetch checks their SHA-256 digests and never executes any code in them. A repackaged archive may require separate verification of its members. The [prediction inputs](TRANSFER-ZOOM-FIT.md) include external saved CUAD candidates, so the entire RoBERTa checkpoint is unnecessary. The CUAD grade is a replay.

```sh
python -m experiments.checklist_fetch
python -m experiments.fetch bge msmarco
python -m pytest -q tests/test_checklists.py
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
python -m experiments.checklist_encode train val test --threads 2
python -m experiments.checklist_fit
(
    export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
    python -m experiments.checklist_run multirc val
    python -m experiments.checklist_run cuad test
    python -m experiments.checklist_run multirc test
)
```

The classifier loaders use the newly trained models in `tmp/checklists`. Each prediction file has flattened probabilities ordered by document, then source position, then question. These private caches and their raw inputs are outside the results package. Compare [the source and planner hashes](TRANSFER-ZOOM.sha256), [calibration](TRANSFER-ZOOM-CALIBRATION.sha256) and [outcomes](TRANSFER-ZOOM-RESULTS.sha256). The first run let scoring begin after training features were ready while the remaining encodings finished independently. The timers include concurrent work. The names of the two width schedules match the primary dataset for those limits. Count only the primary contrasts marked in each effects table across the two studies.


## BV. Model interactions without changing individual inclusion probabilities

Complete BU on MultiRC, including validation and the test replay. These commands do not call the sentence encoders again. The new first-stage estimates for the training documents are cross-fitted by source fingerprint.

```sh
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_partners.py
python -m experiments.partner_crossfit
python -m experiments.partner_fit
python -m experiments.partner_select
python -m experiments.partner_grade
```

The [six comparisons](evidence/PARTNERS.md) use the settings in `output/partners.json` and their own document resamples. The original held-out source grades and word totals are rechecked before comparing new outputs. The [repair](PARTNERS-REPAIR.md) corrected a resampling type error. The four substantive outputs from the first attempt remained byte-identical. Check them with `shasum -a 256 -c PARTNERS-FIRST.sha256`. The [clock](results/partners_clock.csv) gives an analytic equivalence for explicit Euler integration and is distinct from running an iterative model at every grid point.

## BW. Serve the frozen survey rules on the device

Use the service setup and MLX reader from the earlier timed SQuAD studies, with fitted models from the witness and continuation runs. The [live survey](evidence/SURVEY.md) benchmarks an entire queue. A pilot of 256 training questions checks the service first. The protected arms charge every sampled question and every padded call.

```sh
python -m experiments.survey_live smoke
python -m experiments.survey_live pilot
python -m experiments.survey_times pilot
python -m experiments.survey_live test
python -m experiments.survey_times test
```

The replay masks in `results/survey_live_test.npz` identify purchases and displayed addresses. The accompanying timing, setup and paired tables contain totals, differences, fingerprints and numerical checks. The fixed-shape comparison to an exhaustive pass is part of `survey_live`. The flexible-shape arm is an engineering control. The clock, model initialization and generated compressed containers are machine dependent. A disagreement count larger than the requested limit is possible under the stated sampling design and must remain visible.

## BX. Recover every supporting sentence across two editions

Use the CPU dependencies and a C++17 compiler. The [first plan](TWOWIKI.md), [paired editions](TWOWIKI-VERSIONS.md), [training decisions](TWOWIKI-CONTROL.md) and [operating points](TWOWIKI-FIT.md) are separate records. The archives and generated models live in `tmp/twowiki`. Use the authors' Dropbox URLs with the SHA-256 checks in the loaders. Keep both versions separate. If running from saved tables alone, `two_stats` only needs each cases CSV and metrics NPZ file, and `two_rate` additionally uses the live timing tables.

```sh
mkdir -p tmp/twowiki results output
export TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=4 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4
python -m pytest -q tests/test_two*.py
python -m experiments.two_titles gather fit
python -m experiments.two_probe titles
python -m experiments.two_sentences gather fit
python -m experiments.two_probe all
python -m experiments.two_versions
python -m experiments.two_sentences dec gather fit
python -m experiments.two_words apr dec
python -m experiments.two_refine apr dec
python -m experiments.two_edges gather fit
python -m experiments.two_grid lines apr
for v in apr dec
do
    python -m experiments.two_grid titles "$v"
    python -m experiments.two_grid lines "$v" probe 0.75 2
done
python -m experiments.two_linear apr dec
python -m experiments.two_combine apr dec
python -m experiments.two_worth apr dec
for v in apr dec
do
    python -m experiments.two_short probe "$v"
    python -m experiments.two_bids probe "$v" quick
done
python -m experiments.two_verify apr dec
for v in apr dec
do
    python -m experiments.two_bids control "$v" quick
    python -m experiments.two_grid titles "$v" control
    python -m experiments.two_short control "$v"
done
python -m experiments.two_select
```

The last command fixes `output/twowiki.json`. The four training partitions are assigned by question digest. The public development cases enter only in the following phase. The article, sentence and conditional classifiers are trained locally. No specialized neural hardware is needed. Development input sorts candidates by text digests. The downstream transport diagnostic is the only one here allowed to use the other edition to map actual positions. The Beam comparison reads a pinned public **prediction** file, without executing code from the external repository.

```sh
python -m experiments.two_eval smoke
python -m experiments.two_live pilot
python -m experiments.two_eval apr dec
python -m experiments.two_stats apr dec
python -m experiments.two_live apr dec
python -m experiments.two_beam
python -m experiments.two_cross
python -m experiments.two_coordinates
python -m experiments.two_rate
python -m experiments.two_check apr dec
```

Use a fresh `tmp/twowiki/billing` directory to time a new run. The service deliberately resumes saved, validated blocks. `two_check` independently reloads each configuration and recomputes the 10,000 answer digests for every arm in its assigned order. The per-request quoted source keys and private text files are omitted from the release. All grades, times, signatures, [work tables](results/twowiki_apr_work.csv), [paired effects](results/twowiki_apr_effects.csv) and [address checks](results/twowiki_coordinates_check.csv) are available without those raw files. The [reader](evidence/TWOWIKI.md) and [position experiment](evidence/COORDINATES.md) answer different questions.

## BY. A single article field for 34 properties

First reproduce BX, including its article, link and sentence learners, and the `msmarco` weights from the initial panel. This section uses the same two releases and question partitions. Use the [writing plan](PREDICATES.md), [training settings](FLOWS-FIT.md), [view contract](FLOWS-CONTROL.md) and [operating plan](FLOWS-SERVE.md). A fresh run needs substantial time and additional disk under `tmp/twowiki/facts`. Keep the outputs separated by release. Only an explicit training phase may consult training labels for learning. The fit, stacking, probe, control and public development parts have different roles.

```sh
mkdir -p tmp/twowiki/facts
python -m experiments.fact_data fit stack probe control
python -m experiments.fact_tokens fit stack probe control
python -m experiments.fact_forms probe stack
python -m experiments.fact_invariants dec_train apr_train dec_dev apr_dev
python -m experiments.fact_history
python -m experiments.fact_aliases
python -m experiments.fact_edges fit
python -m experiments.fact_roster dec_probe apr_probe dec_stack apr_stack dec_control apr_control dec_dev apr_dev
python -m experiments.fact_encode prepare dec_probe apr_probe dec_stack apr_stack dec_control apr_control dec_dev apr_dev
python -m experiments.fact_fit span 6 3 3 1856 512
python -m experiments.fact_fit line 6 3 3 1856 512
for mode in flow local
do
    python -m experiments.flow_fit "$mode" 64 4 4 2 1856
    python -m experiments.flow_fit "$mode" 128 6 4 2 1856
done
```

The article reader and teacher use the frozen input table from the same pretrained encoder. The training scripts store other weights for each epoch. The first pairs use four layers and the second six. The fitted teacher uses the first six layers of the pretrained transformer. Token coordinates at input and the original source together determine the returned phrase. The writer emits every role during inference. The replay file retains the fields needed by the competing downstream readers on the corresponding partition. It does not represent their full serving cost.

```sh
python -m experiments.fact_stack gather dec apr
python -m experiments.fact_stack static dec apr
for writer in flow64-4 local64-4 flow128-4 local128-4 span-3 line-3
do
    python -m experiments.fact_encode "$writer" dec_stack apr_stack dec_probe apr_probe dec_control apr_control dec_dev apr_dev
    python -m experiments.fact_stack "prepare_$writer" dec apr
    python -m experiments.fact_stack "$writer" dec apr
    python -m experiments.fact_try "$writer" dec_probe apr_probe
done
for writer in flow64-3 local64-3 flow128-3 local128-3
do
    python -m experiments.fact_encode "$writer" dec_probe apr_probe dec_control apr_control dec_dev apr_dev
    python -m experiments.fact_try "$writer" dec_probe apr_probe
done
for writer in span-1 span-2 flow64-1
do
    python -m experiments.fact_encode "$writer" dec_probe apr_probe
    python -m experiments.fact_try "$writer" dec_probe apr_probe
done
for writer in flow64-4 local64-4 flow128-4 local128-4
do
    python -m experiments.fact_downstream dec_probe "$writer" static "$writer"
    python -m experiments.fact_downstream apr_probe "$writer" static "$writer"
done
python -m experiments.fact_subject dec_probe apr_probe
python -m experiments.fact_more prepare dec_stack apr_stack dec_probe apr_probe dec_control apr_control dec_dev apr_dev
for writer in flow64-4 local64-4
do
    python -m experiments.fact_more "$writer" dec_stack apr_stack dec_probe apr_probe dec_control apr_control dec_dev apr_dev
    python -m experiments.fact_lists fit "$writer" apr dec
    python -m experiments.fact_lists probe "$writer" apr dec
done
python -m experiments.fact_targets fit dec apr
python -m experiments.fact_gate dec apr
```

The first three lines for each final writer can run separately as soon as its checkpoint is available. The [multiple-object](PREDICATES-SETS.md) and [upgrade](FLOWS-READ.md) tests depend on different teachers. They may share raw predictions. Since the December and April public questions were exposed during BX, follow-ups are exploratory even with new settings frozen on training partitions. Keep predictions and readout separate. Wait for each writer and grid to finish before invoking its reporter.

```sh
python -m experiments.fact_curve grid apr_control dec_control apr_dev dec_dev
for job in small joint
do
    python -m experiments.fact_suite "$job" apr_control dec_control
done
for job in direct sets localsets integral third final combine discount
do
    python -m experiments.fact_suite "$job" apr_control dec_control apr_dev dec_dev
done
for split in apr_control dec_control
do
    python -m experiments.fact_report "$split" small direct joint curve_flow64_4 sets localsets integral third final combine discount
done
python -m experiments.fact_stats early apr_control dec_control
python -m experiments.fact_stats adaptive apr_control dec_control
```

Use only the control reports for any selection allowed by [the plan](FLOWS-CONTROL.md). Official verification is separate. Download the [pinned evaluator](https://raw.githubusercontent.com/Alab-NII/2wikimultihop/209e761834d1ce055856fc11072c0a5aab47601d/2wikimultihop_evaluate_v1.1.py), review it, and normalize any final blank lines. The verification wrapper checks the resulting SHA-256 before calling the external scorer. The official files are unmodified. Only for a training diagnostic, if two inconsistent or repeated identifier records disagree in their alignment with the relationship list, omit the auxiliary identifier information on that question from the grading copy. All training and control questions remain. There were 32 in training and zero in development in each release. The evidence strings, questions and locations are unchanged.

```sh
mkdir -p tmp/twowiki/judge
uv pip install --target tmp/twowiki/judge ujson==5.11.0
curl -fsSL 'https://raw.githubusercontent.com/Alab-NII/2wikimultihop/209e761834d1ce055856fc11072c0a5aab47601d/2wikimultihop_evaluate_v1.1.py' -o tmp/twowiki/judge/evaluate.py
python - <<'PY'
from pathlib import Path
from experiments.fact_judge import verify
p = Path("tmp/twowiki/judge/evaluate.py")
p.write_bytes(p.read_bytes().rstrip() + b"\n")
verify()
PY
for v in apr dec
do
    python -m experiments.fact_judge "$v"_probe flow64_1_sample peak reference
    python -m experiments.fact_judge "$v"_control sets first single sets sets_independent sets_expand
done
```

[Apply the locked choices](PREDICATES-FIT.md) to both development releases. Use the independent prior replay when checking the short text route. The service calls need the prebuilt native kernels. The full timing pass has 10,000 questions per group and two passes. Run timing jobs alone.

```sh
for v in apr dec
do
    panel="${v}_dev"
    python -m experiments.fact_report "$panel" sets localsets direct integral third curve_flow64_4 discount final combine
    python -m experiments.fact_judge "$panel" sets first single sets sets_independent sets_expand
    python -m experiments.fact_judge "$panel" localsets sets
    python -m experiments.fact_judge "$panel" discount none joint_5 all
    python -m experiments.fact_judge "$panel" direct average shortcut_alias
    python -m experiments.fact_judge "$panel" integral fast fast_prior
    python -m experiments.fact_judge "$panel" final flow64-4 flow64-4_prior flow128-4 span-3 span-3_prior
    python -m experiments.fact_judge "$panel" combine flow64-4_independent flow64-4_expand flow64-4_anchor span-3_independent
done
python -m experiments.fact_stats complete apr_dev dec_dev
python -m experiments.fact_reference peak apr_control apr_dev
python -m experiments.fact_reference size apr_control apr_dev
for split in control dev
do
    for job in peak many size switch
    do
        python -m experiments.fact_clock apr "$split" "$job"
    done
    python -m experiments.fact_times apr_"$split" peak many size switch
done
```

## BZ. Keep answered locations after the writer is gone

[What survives and what fails](evidence/ARCHIVE.md) · [First protocol](FLOWS-ARCHIVE.md) · [Follow-up design](FLOWS-REUSE.md). The first two commands only need the release files and Python. Building the fictional book requires the trained flow and its supporting tables from BY. Building the large article files also requires the releases from BX. Raw text archives of benchmark articles remain local.

```sh
python3 -S -m src.fact_card output/credits.vfi 'Arrow Lake' director --view source
python3 -S -m src.fact_compact output/credits.vfi titles
python -m experiments.fact_card build
python -m experiments.fact_book apr_control apr_dev
python -m experiments.fact_side apr_control apr_dev
```

The digest in the article file keys the title and all unmodified sentences. The compiler tests every property against the in-memory address table, then probes random articles and roles. The second experiment reuses this verified material to compare separate side files. All serving examples here are proposals from a fixed writer. The optional tiny wording recognizer is designed only for the included fictional examples. Neither component establishes whether a claim is true.

## CA. Which questions have no answer in this sentence?

[Contracts and reference source](ABSENCE.md) · [Global normalization](ABSENCE-FIELD.md) · [Adaptive decision](ABSENCE-PRICE.md) · [Batch cap](ABSENCE-CAP.md) · [Service timing](ABSENCE-SERVE.md). Use the main full environment with PyTorch and Transformers 4.57.3. The four pretrained files are also used in the original retrieval comparison. The transfer control needs the 64-channel flow trained at BY. The overlap audit reads its training source rows. The open test does not condition on this model or these source labels. All ten training folds start from the same pretrained public weights and are fitted independently.

```sh
mkdir -p tmp/absence/grade_env
curl -fLsS https://nlp.cs.washington.edu/zeroshot/relation_splits.tar.bz2 -o tmp/absence/relation_splits.tar.bz2
curl -fLsS https://nlp.cs.washington.edu/zeroshot/evaluate.py -o tmp/absence/evaluate.py
uv pip install --target tmp/absence/grade_env docopt==0.6.2
python -m experiments.fetch bge reader roberta msmarco
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m experiments.absence_data open closed
python -m experiments.absence_tokens closed closed
python -m experiments.absence_tokens joint {0..9}
python -m experiments.absence_tokens base {0..9}
python -m experiments.absence_identity audit
python -m experiments.absence_overlap upper
python -m experiments.absence_basis encode
python -m experiments.absence_fit
python -m experiments.absence_basis {0..9}
python -m experiments.absence_depth {0..9}
python -m experiments.absence_offer frozen {0..9}
python -m experiments.absence_offer basis {0..9}
python -m experiments.absence_offer depth {0..9}
python -m experiments.absence_offer closed
python -m experiments.absence_roberta {0..9} closed
python -m experiments.absence_identity caps
```

Run these commands in Bash or Zsh for numeric brace expansion. The scripts verify both downloads before use. The authors' script is imported from the verified local path. Each training folder provides its own predictions. The separate `basis encode` operation calculates a frozen embedding of each template. It uses no question labels. The service test pays to compute templates on demand. The small preliminary run of `absence_offer closed flow_many` can be omitted because the complete closed run supersedes it.

```sh
for i in {0..9}; do
    python -m experiments.absence_grade choose "$i"
    python -m experiments.absence_gate fit "$i"
    python -m experiments.absence_gate replay "$i"
    python -m experiments.absence_cap "$i"
done
python -m experiments.absence_grade choose closed
python -m experiments.absence_service open pilot
python -m experiments.absence_times open pilot
python -m experiments.absence_service closed pilot
python -m experiments.absence_times closed pilot
python -m experiments.absence_books pilot
```

The choice step looks only at development rows. The distributional gate uses the [empty-bin fix](ABSENCE-GATE-FIX.md). The pilot uses 256 training check requests for integrity. Its numbers are **not** estimates of out-of-sample quality. In the pilot only, the RoBERTa comparator has no stored check predictions. A value of −1 in its comparison columns means unavailable. The open test uses separate test predictions for every original model.

After all fold-specific decisions and schedules have been written, grade the official rows. The comparison downloads a specific public notebook as data and extracts the displayed scores. It checks the Git blob ID and executes none of its cells. Use `python -m experiments.absence_compare` without `fetch` on subsequent runs with the same file.

```sh
python -m experiments.absence_grade grade {0..9}
python -m experiments.absence_grade combine
PYTHONPATH="$PWD/tmp/absence/grade_env" python -m experiments.absence_judge {0..9}
python -m experiments.absence_stats open
python -m experiments.absence_budget
python -m experiments.absence_cap_stats
python -m experiments.absence_grade grade closed
PYTHONPATH="$PWD/tmp/absence/grade_env" python -m experiments.absence_judge closed
python -m experiments.absence_stats closed
python -m experiments.absence_overlap grade
python -m experiments.absence_compare fetch
```

The [reader comparison](evidence/ABSENCE.md) and [budgets](evidence/EXITS.md) use the full test folds and the thresholds from [the saved choices](ABSENCE-CHOICES.sha256). The [result hashes](ABSENCE-RESULTS.sha256) include the pilot rows. Fresh runs include hardware-dependent measurements. Use the original files for hash verification and a separate output directory or checkout for reruns.

Reserve the processor for the actual [open and recurring-property workloads](ABSENCE-SERVE.md). Save the predictions of both passes. The book check uses the separate recurring-property reader.

```sh
for job in open closed
do
    python -m experiments.absence_service "$job" test
    python -m experiments.absence_times "$job" test
done
python -m experiments.absence_books test
```

## CB. Short answers with real or replacement passages

The [six generation waves](evidence/TURN.md) use the same local four-bit model and generation interpreter as the first `turn_generate` commands above. Keep that environment separate from the main interpreter that grades the saved responses. Run the existing `turn_score` commands and prepare the saved passage releases first. Earning a nonzero agreement score requires answering. The sentence similarity and inference models compare answer to reference after the response is final.

```sh
python -m experiments.fetch sentencecheck
python -m experiments.nli_setup fetch
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
python -m experiments.turn_meaning pilot
python -m experiments.turn_meaning test
python -m experiments.turn_vote
python -m experiments.brief_data
"$GEN" -m experiments.brief_generate audit
python -m experiments.brief_report check
for phase in bookpilot book4 book5 book6; do
    "$GEN" -m experiments.brief_generate "$phase"
    python -m experiments.brief_grade "$phase"
    python -m experiments.brief_report "$phase"
done
```

The final wave also reports the pooled results for draws four through six. The work files include local model setup and grading costs. These do not enter the request price. The generation worker checks every prompt length and reused prefix. Only inputs in the replacement and marked-source arms use annotations to construct their respective controls. The prompt, raw responses and underlying books are kept in the scratch area. Numeric tables and digests can be inspected without downloading the model.

## CC. Pay for a single answer before seeing it

This [follow-up](FINISH-ISSUE.md) uses the **exact addresses** from the full book service and all sources from CB, the measured fragment front end, earlier generated-answer panels, the local reviewed-reader models, the [GPU service](RACE-SERVICE.md), and the [pinned LEAN files](experiments/finish_lean.json). The reference check imports a reviewed scorer only after validating its exact upstream hashes. It is an optional equivalence test. The actual filter is our independent implementation. Run from a fresh study checkout. Earlier timing tables are overwritten by the corresponding reruns.

```sh
export REFSITE="$PWD/tmp/verify-env/lib/python3.13/site-packages"
export GEN="$PWD/tmp/generation/bin/python"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
python -m experiments.finish_read fit
PYTHONPATH="$REFSITE" python -m experiments.finish_read val test diagnostic
python -m experiments.finish_roster
python -m experiments.finish_fetch
python -m experiments.finish_parity
python -m experiments.finish_lean_run pilot
python -m experiments.finish_lean_run test
python -m experiments.finish_fit
python -m experiments.finish_select smoke
python -m experiments.finish_select val
python -m experiments.finish_live smoke
python -m experiments.finish_live gpu
for stage in val pilot test; do
    python -m experiments.finish_certify "$stage"
    python -m experiments.finish_proof "$stage"
done
python -m src.finish_proof tmp/finish/finish-val-proofs.jsonl.zst
python -m src.finish_proof tmp/finish/finish-pilot-proofs.jsonl.zst
python -m src.finish_proof output/finish-test-proofs.jsonl.zst
for stage in pilot test; do
    python -m experiments.finish_issue "$stage"
    "$GEN" -m experiments.finish_generate audit "$stage" all
done
python -m experiments.finish_displays pilot
python -m experiments.finish_score practice
python -m experiments.finish_report practice
"$GEN" -m experiments.finish_generate run pilot all
python -m experiments.finish_score pilot all
python -m experiments.finish_report pilot all
"$GEN" -m experiments.finish_generate run test base
python -m experiments.finish_displays test
python -m experiments.finish_score test base
python -m experiments.finish_report test base
"$GEN" -m experiments.finish_generate run test extra
python -m experiments.finish_score test all
python -m experiments.finish_report test all
```

The generation program accepts a list of group numbers after `base` or `extra`, each in 1 through 16. Group selection is only a way to interrupt and resume expensive computation. The first call of each process reloads and warms the model. The checked files preserve calls, ordering, response lengths and times separately. Repeating the same invocation verifies completed prompts against the manifest and resumes from the first unfinished question. Never use a stale response under a changed prompt. If the reader or a tokenizer changes, rerun in a separate clean tree. The [cost ledger](FINISH-RATES.md) describes the accounting. The *practice* commands inject a local dummy response only on the eight development questions and write no answer results.

The last standalone `src.finish_proof` command is also useful **without any private data, pretrained models or GPU**. With the numerical test proof supplied, it checks every advertised optimum or remaining uncertainty using integer arithmetic. The independent enumeration and tie tests are part of `python -m pytest -q tests/test_finish*.py`. The [exact-arithmetic argument](THEORY.md#343-a-proof-about-finite-coefficients) explains the scope.

## CD. Correct the total of an AI-generated field

Use the saved priors, frozen model files, `tmp/brush` reference arrays, community input records and response cache of the [earlier neural experiment](BRUSH.md). The three new numerical families are generated locally. The pilot takes only Android rows. Its data are excluded from the final tables. An independent crossing calculation checks every reference integral in the timing run.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_conserve*.py
for stage in data eval path time; do
    python -m "experiments.conserve_$stage" pilot
done
python -m experiments.conserve_data generate
python -m experiments.conserve_eval test
python -m experiments.conserve_path test
python -m experiments.conserve_time test
```

The [results](evidence/CONSERVE.md) separate the full corpus, three synthetic sources and a more expensive 384-equation continuous audit. The 13-probe evaluation uses held-back points. The timings begin after reading the prior matrices. The checks include both additional displays from a saved polynomial and full re-creation from the prior. Machine-load changes can affect subsequent timings.

## CE. Reduce the cost of the exact field and verify every payment

CD prerequisites apply. The integer checker additionally needs a C++17 compiler with an unsigned 128-bit integer type, such as Clang or GCC on this architecture. The ARM 64-bit implementation uses the NEON kernel when supported and otherwise uses portable double loops. The [standalone integer proof](evidence/HARMONIC.md#4-an-independent-proof-of-the-actual-choices) needs only its saved numerical file, the local code, NumPy, pybind11 and the compiler. To reproduce the performance and proof experiment from all inputs use the following order.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_harmonic*.py
python -m experiments.harmonic_select
python -m experiments.harmonic_eval pilot
python -m experiments.harmonic_time pilot
python -m experiments.harmonic_eval test
python -m experiments.harmonic_time test
python -m experiments.harmonic_proof pilot
python -m experiments.harmonic_proof test
python -m src.harmonic_integer output/harmonic-numbers.npz
```

Omit the selection command if reproducing the deployed choice on a different device. The [selection](output/brush/harmonic.json) was by timing and agreement on the three development forums. A new run can choose different settings. The 13 probes have direct reference labels on the nine target forums. The pilot obtains them by recalculating the first 64 Android cases. Test costs distinguish prices, complete receipt decisions and readings of saved polynomial curves. The proof generator confirms that the saved solution agrees with the actual requests and counts before writing the numerical file. A fresh clock must include the integer audit if using it as part of service.

## CF. Run the interactive field without the training environment

Open [Vectorai Field](output/Vectorai-Field.html) locally. This is a standalone calculator for the actual neural approximation and the exact reference model, including adjustments to a post's relative weight. It contains five anonymous input vectors and the 6,992 fitted parameters. No corpus, login or internet connection is used. It neither reruns a language model nor infers the true relevance of any post.

To rebuild, use NumPy and the saved CD/CE files. To verify, additionally use the native build dependencies, SciPy and Node. To exercise the page itself, install Playwright in the interpreter used for the last command and use an installed Chrome. The study used the parent project's interpreter for that step.

```sh
python -m reports.field
python -m reports.field_check
python -m reports.field_browser --no-shots
```

The [independent comparison](output/field_checks.json) covers five cases at five different odds, two groups of 16 synthetic cases and two unit vectors. Each of the two JavaScript implementations returned 66,788 checked values, including eleven observations, integrals, midpoint and left rules through 4,096 steps. The largest absolute deviation was below 1.4 × 10⁻¹⁵ against an independent count-tree solver, and 3.2 × 10⁻⁸ against the original neural evaluation. The [browser checks](output/field_browser.json) exercise all five examples, both calculation methods, 65,536 intervals, pointer and slider inputs, and seven widths in two color schemes. They run with the network disabled. The two-page [research checkpoint](output/pdf/Vectorai-Checkpoint.pdf) is generated separately with `python -m reports.snapshot` using ReportLab and Matplotlib.

## CG. Can an oracle halve the time by switching among the measured services?

Run the BN traffic study including the three additional panels and their grade checks. No new reader call is needed. The optimizer uses SciPy only to propose the active basis. The verification command on the last line works by itself on the [published grouped numbers](output/reader-frontier.json.gz) without any installed package or source text.

```sh
python -m pytest -q tests/test_menu_bound.py
python -m experiments.menu_experiment quick
python -m experiments.menu_experiment all
python3 -S -m src.menu_bound output/reader-frontier.json.gz
```

The quick version uses only the first timed workload and saves no result. See the [limits and sensitivity calculation](evidence/FRONTIER.md). The cost scaling grid is in basis points of the recorded reader interval. Rows in `menu_need.csv` with 10,001 or −1 denote that no infeasible or feasible point was found inside the 0 to 10,000 grid, respectively. All reported bounds apply to those particular measured batch times. The widths, answers and group composition are fixed.

## CH. Can a cheaper writer preserve the citations?

Use the fitted book readers, timed contextual controls, saved candidate lists and static word models from the race and coincidence experiments. On the machine used for these tests, run the GPU steps consecutively. See [the static plan](SWIFT.md) and [its results](evidence/SWIFT.md), then [the contextual plan](CONTEXT-DEVICE.md) and [the new comparisons](evidence/CONTEXT.md).

```sh
python -m experiments.swift_score smoke val
python -m experiments.swift_fit select
python -m experiments.swift_score test
python -m experiments.swift_eval test
for task in smoke pilot test; do
    python -m experiments.swift_live "$task"
done
python -m experiments.swift_ceiling test
python -m experiments.context_device cpu
python -m experiments.context_device gpu
for task in smoke pilot test; do
    python -m experiments.context_live "$task"
done
python -m pytest -q tests/test_address_changes.py
python -m experiments.drift_cpu
python -m experiments.drift_compare smoke
python -m experiments.drift_compare gpu
```

Run the [source substitutions](CONTEXT-DRIFT.md) only after preparing the reference outputs. They work in the original book coordinates and reuse archived computations. Smoke mode tests wiring, sharing the same precision in two branches. The final GPU command runs both precisions on the specified five books. It repeats actual neural purchases on the core methods only. The recorded clock belongs to the separate service experiment.

## CI. Price the replies to each request separately

Start with the exact request arrays produced by [the 33-reader experiment](RECOVERY-LIVE.md). Each row in the audit contains three initial ranks, two group indicators and a numerical outcome table. Actual question strings, quotations, source offsets and title names are unnecessary for the arithmetic check.

```sh
python -m pytest -q tests/test_invoice.py
python -m experiments.invoice_run smoke
python -m experiments.invoice_run all
python3 -S -m src.invoice output/individual-readers.json.gz
```

The last step works with no installed packages. To check the records against the underlying texts, run the earlier grading stage as well. See [the restrictions on mixing prices](INVOICE.md) and [the scope of the result](evidence/INVOICE.md).

## CJ. Measure how an extra read can displace an answer

Use the paired [recovery inputs](RECOVERY.md), actual partial and full quotations, and the earlier fitted opener. Keep model selection on the training-side `check` panel. The [four-node calculation](evidence/DISPLACEMENT.md) builds labels from intervention results. Every later purchase can see only the earlier purchase and the initial cheap observations.

```sh
python -m pytest -q tests/test_displacement.py tests/test_displacement_bids.py
python -m experiments.displacement_fit train
for step in pilot screen final
do
    python -m experiments.displacement_screen "$step"
done
python -m experiments.displacement_eval check
python -m experiments.displacement_eval test adv
```

## CK. Ask whether to revisit a previously proposed quote

The [recall experiment](evidence/RECALL.md) starts from the saved training and test proposals of CA. It does not fine-tune another reader. Fit and replay each of the ten folds in isolation. The released grade script includes the [unsigned-index correction](RECALL-INDEX.md).

```sh
python -m pytest -q tests/test_recall.py
python -m experiments.recall_offer run {0..9}
python -m experiments.recall_grade
```

## CL. Change the question or its context

Use BY's completed April writers, editions, clean predictions, judge folder and isolated `ujson` install. Obtain the [authors' companion evaluator](https://github.com/Alab-NII/multi-hop-analysis/blob/5831c482efc72e6c543946a2ff8956eddc3a29ed/official_evaluation.py). Check its pinned digest before use. The [release reader](src/alter.py) fetches a complete adversarial archive and range requests for the 20 relevant compressed members of the much larger context archive. It checks sizes, directory identity, member names and CRCs. Keep the aggregate input manifest for the separate [stress-test evaluation](ALTER-SCORE.md). The article collection is large. `all` may take tens of minutes.

```sh
curl -fsSL 'https://raw.githubusercontent.com/Alab-NII/multi-hop-analysis/5831c482efc72e6c543946a2ff8956eddc3a29ed/official_evaluation.py' -o tmp/twowiki/judge/official_evaluation.py
python -m pytest -q tests/test_alter.py
python -m experiments.alter_data fetch
python -m experiments.alter_run all
python -m experiments.alter_grade all
python -m experiments.alter_stats
```

## CM. Execute a new request on the same book of evidence

CL must have produced the two sets of paired answers. Reproduce the [provisional grammar](history/follow_query.py.txt) in a separate Python process before using the [corrected one](FOLLOW-GRAMMAR.md). These steps preserve two distinct historical prediction checks. The diagnostic command prints abbreviated question patterns from a deterministic tenth only. It never fits a model. [The next reader](INTENT-READ.md) is already implemented, so the diagnostic command may be omitted. Never pass the former answer as an input to a fresh read.

```sh
python -m pytest -q tests/test_follow.py tests/test_intent.py tests/test_intent_grade.py
python -m experiments.follow_initial check
python -m experiments.follow_initial
python -m experiments.follow_run flow local
python -m experiments.follow_grade
python -m experiments.intent_probe
python -m experiments.intent_run flow local
python -m experiments.intent_grade
```

## CN. Charge both visits

Run [the two-turn implementation](SECOND.md) on an otherwise idle machine. Its pilot uses only the diagnostic partition. No new text question in the final 10,000 is a case- or whitespace-normalized repeat of any original question. Preserve all earlier article indexes allowed by the contract. The speed pass does not consult the answers or the benchmark article order. Grade only after both passes.

```sh
python -m pytest -q tests/test_second.py
for split in pilot test
do
    python -m experiments.second_clock "$split"
    python -m experiments.second_times "$split"
done
```

The timing tables are named `second_test_clock.csv`, `second_test_blocks.csv` and `second_test_effects.csv`. The historical table named `second_test.csv` belongs to an earlier single-question experiment.

## CO. Locate earlier quotations in new article versions

Use the paired articles and current and original replies from CL. This diagnostic needs the previous source records. Keep it separate from a fresh read of the edited articles. Recreate the [new citation table](evidence/ALTER.md) without changing the original release or the official scores.

```sh
python -m pytest -q tests/test_redline.py
python -m experiments.redline_audit all
```

## CP. Teach a six-layer answer model

Use the ten open-relation panels of CA and their separate fitted twelve-layer teachers. The [six-layer protocol](HALF.md) defines four identical initial networks. The teacher only runs on the fitting rows during transfer. Teaching logits and all models stay in the local cache. We used one thread per training job, processing the three sequences of folds 0,3,6,9 and 1,4,7 and 2,5,8 in separate processes. The following sequential version has the same inputs and seeds. Use the separate `docopt` environment of CA. Measure the live runs away from other heavy jobs.

```sh
python -m pytest -q tests/test_half*.py
for fold in {0..9}
do
    python -m experiments.half_fit 1 all "$fold"
    python -m experiments.half_grade choose "$fold"
done
PYTHONPATH="$PWD/tmp/absence/grade_env" python -m experiments.half_grade grade
python -m experiments.half_effects
for part in pilot test
do
    python -m experiments.half_clock "$part"
    python -m experiments.half_times "$part"
done
```

## CQ. Mix genuine changes of intent with rewordings

[ECHO](ECHO.md) aligns the altered questions from CL with a second independent source of wording. Retain the original April IDs for linking **during preparation only**. Use the existing BGE-small files. Fetch the [Quora question-pair model](https://huggingface.co/cross-encoder/quora-distilroberta-base/tree/f62e7a4b20b97195c2868e53ec59126df5eac743) and [query variations](https://huggingface.co/datasets/YunahJang/query-robustness/tree/48bbc43c76a4581ab2f62331e455a1f37d9e1482) directly. Do not distribute raw inputs, paid histories, model checkpoints or personal identifiers in the reports.

```sh
mkdir -p tmp/alter/quora
curl -fsSL "https://huggingface.co/datasets/YunahJang/query-robustness/resolve/48bbc43c76a4581ab2f62331e455a1f37d9e1482/2wikimultihopqa/test.jsonl" -o tmp/alter/jang.jsonl
quora=tmp/alter/quora;mkdir -p "$quora"
for file in config.json tokenizer.json tokenizer_config.json special_tokens_map.json vocab.json merges.txt model.safetensors; do
curl -fsSL --retry 3 "https://huggingface.co/cross-encoder/quora-distilroberta-base/resolve/f62e7a4b20b97195c2868e53ec59126df5eac743/$file" -o "$quora/$file"
done
echo "73fd14ad7d08f3ef30eb25841c8f4ba89e91230f48159279233b37015ccb33fb  $quora/model.safetensors" | shasum -a 256 -c -
python -m pytest -q tests/test_echo*.py
python -m experiments.echo_run scores flow local
python -m experiments.echo_grade
```


## CR. Find the beginning of a new edition

Run BY and CL first. The [opening-sentence model](LEAD-FIT.md) uses only existing writer-fit articles for its training and synthetic development comparisons. [Policy and tests](LEAD.md) keep every new view connected to the literal input. The public grade uses the unchanged evaluator acquired in CL. Produce the clean responses before any other grade. Output archives in `tmp/alter` contain text and stay local.

```sh
python -m pytest -q tests/test_lead.py
python -m experiments.lead_fit
python -m experiments.lead_run all
python -m experiments.lead_grade all
python -m experiments.lead_grade combine
```

## CS. Compile every price of an extra quotation

Use the [previously fitted readers](ABSENCE.md) and token records from CA. This requires neither retraining nor the new models of CP. Preserve the separation between reader scores, choice of price on each fold's development split, and final evaluation with the authors' verification script. [Protocol](RATES.md) · [Elimination proof](THEORY.md#379-one-field-for-every-quotation-price) · [Time comparison](RATES-CLOCK.md)

```sh
python -m pytest -q tests/test_rates*.py
python -m experiments.rates_input 1 closed {0..9}
python -m experiments.rates_grade choose
PYTHONPATH="$PWD/tmp/absence/grade_env" python -m experiments.rates_grade test
python -m experiments.rates_grade effects
for stage in pilot test
do
    python -m experiments.rates_clock "$stage"
    python -m experiments.rates_times "$stage"
    python -m experiments.rates_scale "$stage"
done
```

The native clock returns ordered endpoint indices for every price. The large synthetic study calls fresh Python processes and requires space for both the answer and its construction. Use the single-process numerical tests on a low-memory host. Keep time trials separate from model fitting. The small exact reference in `src/rates.py` also runs without an extension.

## CT. Vary the number of questions about one source

The [reuse test](DENSITY.md) starts with the fixed property workload in CA. The original weights, thresholds, input order and response structure are unchanged. Further unique questions have no new reference labels. Require equality of every response digest before comparing times.

```sh
python -m pytest -q tests/test_density.py
for stage in pilot test
do
    python -m experiments.density_clock "$stage"
    python -m experiments.density_report "$stage"
done
```

## CU. Run the fixed writer on new text without a server

The [interactive reader](evidence/QUOTATIONS.md) can be rebuilt directly from its embedded projected weights, without training or access to the private cache. The Python exporter uses the trained weights from CA for a clean build. Node runs the independent JavaScript check. Chrome and the separate Playwright environment are required only for the last command.

```sh
python -S -m reports.quotation --rebuild
# Or export the weights again from the frozen fits
python -m reports.quotation --export
python -S -m reports.quotation
python -m reports.quotation_check
python -S -m reports.quotation --check
../.venv/bin/python -m reports.quotation_browser --no-shots
```

## CV. Infer and review every property of an entity

Read [EDGES](EDGES.md), [its model plan](EDGES-PLAN.md), [the sentence transfer](EDGES-SENTENCE.md) and [the results](evidence/EDGES.md). The downloader retrieves labeled articles, a PyTorch checkpoint, tokenizer files and the public grader from their pinned revisions. It checks every hash. The sentence comparison uses both fitted fixed-property set readers and their original decisions in CA. The published evaluator is executed only in the final check. The original measurements used the published leading-space convention on development. The optional prefix probe explains the choice.

```sh
python -m experiments.edge_fetch
python -m experiments.edge_fetch --check
python -m pytest -q tests/test_edge*.py
python -m experiments.edge_probe 36 all.star none.star all.space rest.star first.star
python -m experiments.edge_probe 500 all.star
python -m experiments.edge_fit
python -m experiments.edge_sentence write dev
python -m experiments.edge_sentence score dev
# Seal the new local fits before touching the test scores.
# Keep historical manifests safe by running these in a fresh copy.
shasum -a 256 results/edge_{original,expanded}_{features.csv,training.csv,plan.json,dev.csv,dev.npz} tmp/atlas-doc/{model_*.cbm,prior_*.npz} > EDGES-READY.sha256
shasum -a 256 results/edge_sentence_{dev.csv,dev_inputs.csv,prices.json} tmp/atlas-doc/sentence_dev.npz > EDGES-FIXED.sha256
python -m experiments.edge_write
python -m experiments.edge_sentence write test
python -m experiments.edge_sentence score test
python -m experiments.edge_grade
python -m experiments.edge_official
```

The calibrated models include metadata that can vary across runs. Re-sealing a new fit is different from verifying the recorded files. The [first verification script](history/edge_official.py.txt) incorrectly read the frequent-group positions for long-tail precision and recall. Only the two positions changed. The [corrected check](experiments/edge_official.py) uses the upstream script as distributed.

## CW. Identify missing answers in a list

Use the original inputs and decisions in CA and CS. [The choice of quotation set](PLURAL.md) sees the sentence, question and already generated endpoint scores. Fit only on the reserved training requests within the same split. The existing public evaluator environment is used at grading time.

```sh
python -m pytest -q tests/test_plural*.py
python -m experiments.plural_input
python -m experiments.plural_fit {0..9}
PYTHONPATH="$PWD/tmp/absence/grade_env" python -m experiments.plural_grade grade
python -m experiments.plural_grade effects
```

## CX. Remove access to one sentence

Start with the exact pins and article scores from CV. The [intervention](OCCLUSION.md) keeps the absolute position of every retained word fixed. Fit only on development. The [plan](OCCLUSION-PLAN.md) was fixed after examining part of the development panel. The six-article smoke run checks the equivalent full-length mask. Part files have their own digests. The `resume` argument reuses valid previously prepared chunks, so start with an empty scratch directory if any model code changed.

```sh
python -m pytest -q tests/test_occlusion*.py
python -m experiments.occlusion_write pilot
python -m experiments.occlusion_field pilot
python -m experiments.occlusion_panel pilot
python -m experiments.occlusion_sparse pilot
python -m experiments.occlusion_write dev resume
python -m experiments.occlusion_field dev
python -m experiments.occlusion_fit
# In a separate fresh reproduction, commit to the new fitted files before any test interventions.
shasum -a 256 tmp/atlas-doc/delete-*.cbm results/occlusion_models.json results/occlusion_dev_{direct.csv,estimates.csv,fit.csv,scores.npz} > OCCLUSION-READY.sha256
python -m experiments.occlusion_grade dev
python -m experiments.occlusion_live pilot
python -m experiments.occlusion_field test
python -m experiments.occlusion_write test resume
python -m experiments.occlusion_grade test
shasum -a 256 results/occlusion_test_{direct.csv,estimates.csv,scores.npz,calibration.csv,limits.csv,eligible.csv,human.csv,effects.csv,paired.npz,choices.npz} > OCCLUSION-TEST-RESULTS.sha256
python -m experiments.occlusion_live test
```

The dense references include all unexpected appearances. The live sparse classifier estimates only proposals selected on the **original** scores. Its post-run checker compares final integer claim identifiers on all responses with the independently stored dense intervention results. Output table time columns for jobs running together are descriptive. A quiet live run includes all five alternatives from new input, then separately verifies the results.

## CY. Train on answer lists

[The question](ENUMERATION.md) and [the training specification](ENUMERATION-FIT.md) use the supplied-document setting of MultiSpanQA. Use the uncased MiniLM files from the original reader installation. The public data release is CC BY-SA 4.0. The optional SpanQualifier checkpoint and its base tokenizer add about 2.3 GB of downloads. The following commands fetch data and validate file hashes. None executes the external inference code.

```sh
python -m experiments.enumeration_fetch --reader
python -m experiments.enumeration_fetch --reader --check
python -m pytest -q tests/test_enumeration_model.py
for arm in ends bio chain
do
  python -m experiments.enumeration_fit "$arm" 40
  python -m experiments.enumeration_fit "$arm"
done
```

The 40-example run discards its weights. A complete run records four immutable snapshots for each reader, their predictions on the reserved **training** subset and the optimizer state for resumption. Use a new directory when comparing initializations. The fixture and every fitting pass use the original release order before the documented permutations.

## CZ. Compare the released span model and the compact computation

Read [the two model configurations](DIAGONAL.md), [the parity and timing plan](DIAGONAL-TEST.md) and [the derivation](THEORY.md#396-which-span-scores-can-survive-a-learned-field). Complete the download in CY. Inspect the pinned source file `tmp/enumerate/spanqualifier/inference_spanqualifier_hf.py` before executing model code. The comparison uses those definitions with the local configuration. The release's example program is never run. Use the main environment with Transformers, SentencePiece, PyTorch, safetensors and a compiler. Keep one CPU thread across the numerical libraries. The CPU dense reference can use several GB for a single long input.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
python -m experiments.enumeration_reference convert measure
python -m pytest -q tests/test_diagonal*.py
python -m experiments.diagonal_bound
python -m experiments.diagonal_pilot pilot
python -m experiments.diagonal_modes pilot
python -m experiments.diagonal_validate pilot
python -m experiments.diagonal_times pilot
```

The conversion checks every tensor with the restricted loader before writing the inference file. Its serialized hash is pinned by `experiments/diagonal_reader.py`. Verify any change of the file against the original tensors before considering a different serialization in a new environment. The original file also contains the optimizer, which plays no role in the reader.

On a quiet machine run the larger training comparison before validation. Its 12 lengths are selected from the fitting set. Keep the candidate table and its derived selection together. The clock driver starts a fresh process for each schedule. The parity comparison can resume from complete 16-input blocks of numeric replies in `tmp/enumerate/validation/`. The engine code and frozen choices are bound to each block. Reserve a new directory after changing the implementation.

```sh
python -m experiments.diagonal_pilot profile
python -m experiments.diagonal_modes profile
python -m experiments.diagonal_times valid
python -m experiments.diagonal_validate valid
```

For the optional summary-only replay of those timing logs, use `python -m experiments.diagonal_times valid summarize`. The final validation file contains source coordinates without labels. Use it in DA with the same input order.

## DA. Compute the probability of a distinct answer

The [selection plan](ENUMERATION-PRICE.md) specifies all choices before evaluating any of the three training runs on the reserve. The [first-hit recurrence](THEORY.md#401-counting-a-matching-interval-only-on-its-first-appearance) computes the probability a normalized name occurs at least once. These tests also compare release prices and the best legal path with enumeration on tiny examples. Verify and inspect the pinned official scorer `tmp/enumerate/eval_script.py` before the comparison. The pilot uses only the training reserve with deliberately perturbed answers.

```sh
python -m experiments.enumeration_inputs
python -m pytest -q tests/test_membership.py tests/test_enumeration*.py
python -m experiments.enumeration_grade pilot
for arm in ends bio chain
do
  for epoch in 1 2 3 4
  do
    python -m experiments.enumeration_select "$arm" "$epoch"
  done
done
python -m experiments.enumeration_select final
```

The twelve grids require the snapshots and reserve predictions from CY. Evaluation of a grid can begin once the corresponding training epoch has finished its atomic prediction write. Use `results/enumeration_settings.json` to identify the frozen choices and every file digest. Do not select new settings after the next step. The final grade uses the full validation inputs from both releases, their separate question identifiers and the public-model outputs from CZ. Labels are accessed in the final grade. Validation inputs for prediction are read with labels suppressed.

```sh
for arm in ends bio chain replies
do
  python -m experiments.enumeration_replies "$arm"
done
python -m experiments.enumeration_grade grade
```

The first three passes compute neural states for the selected epochs. The fourth maps them to source positions for every comparison, verifies every returned span and stores the addresses. The grader independently computes all six official aggregate measures, checks against the published evaluator on each release, and resamples exact source groups. The oracle count, binary answerability and number of expansion steps used for that diagnostic are computed only after the actual replies have been recorded.

## DB. Write a new book without trained weights

Use the CPU installation from the start of this guide. The source path uses no learned weights and the four public books are already included. See [the user guide](CATALOG.md) for the formats. From the repository's `zoom` directory run

```sh
mkdir -p tmp results
python -m pytest -q tests/test_source_book.py tests/test_portable*.py
python -m experiments.portable public
python -m src.atlas write tmp/alice-source.vza --alice --writer source --promise
python -m src.catalog write tmp/alice-source.vza tmp/alice-source.vxl --format offline
python3 -S -m src.catalog search tmp/alice-source.vza tmp/alice-source.vxl "wine tea" --words 1 21 39 119
python3 -S -m src.atlas open tmp/alice-source.vza --book-words 256 --chapter 7 --words 64 --protect 64
```

The larger comparison in [the evidence note](evidence/PORTABLE.md) additionally needs the BookSum inputs and trained alternatives from A. With those available run `python -m experiments.portable test`. It prints only counts, volume codes and summary measures. Read [the correction](PORTABLE-VIEWS.md) before interpreting the containment checks. For an isolated comparison of the diffusion with the same downstream reader, use the `source` and `initial` rows.

## DC. Fit and read a field of attention responses

This follow-up uses the [two previous books](../bookfield/REPRODUCE.md), their questions and two independent calibration texts. The original arrays of token projections are local. In a separate checkout with both studies installed, use the bookfield virtual environment to install the verified encoder and run `python -m src.encoder` **from bookfield**. Its checked-in exact offsets, fitted 512-entry dictionaries and calibration times supply the earlier reference. A full rebuild of those old results is optional. Leave the two environments distinct.

Start from `zoom` with the CPU environment active. In this experiment we use one numerical thread throughout, including the independent teacher. Allow several gigabytes of memory in addition to the data. A fresh run needs an empty `tmp/tangent` or a work directory containing exactly the state produced by your run. The pilot on two heads is retained in the larger fit. The training scripts write only under `zoom`. A separate second argument to the two input scripts below can specify the path of the bookfield interpreter when it is outside `../bookfield/.venv/bin/python`.

```sh
mkdir -p tmp results
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
python -m pytest -q tests/test_tangent*.py
python -m experiments.tangent_inputs
shasum -a256 -c TANGENTS-CODE.sha256
python -m experiments.tangent_fit pilot
python -m experiments.tangent_fit all
python -m experiments.tangent_pins pilot
python -m experiments.tangent_pins all
```

Read the [fitting rules](TANGENTS-FIT.md), [extra controls](TANGENTS-PINS.md) and [time and resolution protocol](TANGENTS-READ.md). Each new fitted archive contains one book, head and capacity. The supplemental controls use a different file for each book and head. Keep the two separate. The checksum files serve two purposes. They bind the reader choices before grading and document this study's observations. A fresh run in **your own research copy** must preserve its own bindings for new results, especially the clocks. Do not mix the original model and timing hashes with regenerated observations. Compare the new checksum inventory to the original before interpreting a changed score. For example, immediately after fitting in that copy, using Bash or Zsh, record the new identifiers.

```sh
shasum -a256 tmp/tangent/{alice,oz}-??-{128,512}.{npz,json} tmp/tangent/{alice,oz}-probes.npz results/tangent_{heads,rows,winners,timing}.csv > TANGENTS-READY.sha256
shasum -a256 tmp/tangent/pins/{alice,oz}-??.{npz,json} results/tangent_pins{,_precision,_candidates}.csv > TANGENTS-PINS-READY.sha256
python -m experiments.tangent_grade questions
python -m experiments.tangent_grade novel
python -m experiments.tangent_grid
python -m experiments.tangent_clock pilot
python -m experiments.tangent_clock test
```

The question grader saves a numeric panel with each question intact. The novel grader streams the whole virtual operation, caches pooled outputs per head locally and rechecks their input bindings. It needs no reference labels until measuring addresses. The integral experiment checks only the chosen 128-entry field on both books. Time the final clock on a quiet machine. The pilot is a functional check on 256 positions. Its construction and setup costs cannot be interpreted as a full service. The full clock requires 10,000 distinct supplied projection rows per book. It does not generate language.

## DD. Repeat the attention comparison on complete editions

Follow the earlier NovelHopQA and whole-edition setup, including `python -m experiments.hop_data fetch build` and `python -m experiments.volume_data fetch build`. Read [the roster and endpoints](RAYS.md) and [the matched work and storage rules](RAYS-FIT.md). Keep the same installations, calibration projections, numerical thread count and original study as in DC. The new projections use the same frozen MiniLM. They never write to its study. The input driver checks the four shortest word counts against the 20-book inventory.

```sh
python -m pytest -q tests/test_rays*.py
python -m experiments.rays_inputs
shasum -a256 results/rays_{inputs,encoding}.csv > RAYS-INPUTS.sha256
python -m experiments.rays_fit pilot
python -m experiments.rays_fit all
shasum -a256 tmp/rays/fit-??-??.{npz,json} results/rays_{heads,grid,winners,timing}.csv > RAYS-READY.sha256
python -m experiments.rays_grade
```

Again, write the new manifests only in a separate reproduction copy. Run both fitting commands against the same preparation. Each finished head is reused if its digest and study identifiers match. The grade requires all 48 finished head files. It evaluates seven strengths using a shared base exponential, checks the power calculation against independent direct evaluation and resamples questions within each title. The original source documents, per-token queries, numerical reference outputs and intermediate reader dictionaries remain local. The aggregate table for origin prediction reports positions in the roster order 24, 27, 32, 41.

## DE. Use the same keys to read a source address

Read [the address comparison](BEARINGS.md) and complete DC and DD. For the existing neural and hybrid controls you also need the whole-volume `scores-*.npz` and `pred-local-*.npz` files from the earlier `experiments.volume_features` run. Use the same four test books as in DD. Their question projections, source K and V blocks, hidden-state means and offsets are checked again against the earlier run before using new channels. The two programs that load the earlier encoder are standalone scripts and take the absolute root of `bookfield` as the first argument. The remaining programs run in the current `zoom` environment.

```sh
python -m pytest -q tests/test_bearings*.py
../bookfield/.venv/bin/python -B experiments/bearings_encode.py "$PWD/../bookfield" "$PWD/tmp/bearings" alice oz
python -m experiments.bearings_lists dev
python -m experiments.bearings_select
shasum -a256 results/bearings_{sources_dev,work_dev,dev,pick}.csv > BEARINGS-PICK.sha256
../bookfield/.venv/bin/python -B experiments/bearings_encode.py "$PWD/../bookfield" "$PWD/tmp/bearings" 24 27 32 41
python -m experiments.bearings_lists test
shasum -a256 results/bearings_{work,sources}_test.csv tmp/bearings/{alice,oz,24,27,32,41}-orders.npz > BEARINGS-RANKS.sha256
shasum -a256 -c BEARINGS-RANKS.sha256
python -m experiments.bearings_grade
```

Keep the per-question orders local. The aggregate inventory separates native, centered, tied and control passes. Each timing for a geometry includes computing many strengths, readouts, weightings and rankings. The existing controls reuse saved scores. Their row is an integrity and bookkeeping operation, unsuitable as a timing comparison. The value given by a one-hot address can be computed without creating that matrix. [The derivation](THEORY.md#411-a-gradient-for-an-exact-source-address) explains when an equal passage prior changes the question.

## DF. Rebuild the research report

The [decision review](output/pdf/Vectorai-Review.pdf) uses the recorded tables in both this directory and the adjacent `bookfield` study. To rebuild it from `zoom` and check the bookmarks, links, fonts and text run

```sh
python -m reports.review
python -c 'from reports.pdf_check import check, HOME; check(HOME/"Vectorai-Review.pdf")'
```

The [decision brief and research supplement](output/pdf/Vectorai-Research.pdf) and [short summary](output/pdf/Vectorai-Checkpoint.pdf) are already built. The first 21 pages of the full report give the decisions and worked examples. Page 22 links to the studies and the topic and page indexes. Each subsequent experiment page lists the supporting files. For the report build use the CPU installation and the plotting and PDF requirements listed in `requirements-macos.txt`. The source figures use the included numerical records, including the trained field and its harmonic inputs. No new training or generation is required.

```sh
python -m reports.snapshot
python -m reports.brief
python -m reports.pdf_check
mkdir -p tmp/pdfs
pdftoppm -r 95 -png output/pdf/Vectorai-Research.pdf tmp/pdfs/research
pdftoppm -r 95 -png output/pdf/Vectorai-Checkpoint.pdf tmp/pdfs/checkpoint
```

The geometry checks stop publication on overflow, overlapping text, unavailable glyphs or missing destinations. The independent check inspects the actual PDF links, page sizes, text, bookmarks and embedded fonts. It checks the form of external targets. It does not retrieve the external articles. Poppler is only needed for rendering.

## DG. Compile a passage function within 399,360 bytes

[Question](COMPASS.md) · [Frozen choices](COMPASS-FIT.md) · [Construction](THEORY.md#413-a-correction-that-can-be-read-once-per-question)

Finish the preparations in DC to DE first. This comparison uses exactly the V rows of the earlier studies, including the two other books for the shared dictionary and independent probe lists. With the CPU environment active and a single numerical thread, in a fresh reproduction checkout run

```sh
python -m pytest -q tests/test_compass*.py
shasum -a256 -c COMPASS-CODE.sha256 COMPASS-GRADE.sha256
python -m experiments.compass_fit shared
python -m experiments.compass_fit dev
shasum -a256 results/compass_{sources,global,book_dev,menu_dev,choices_dev}.csv tmp/compass/shared.npz tmp/compass/{alice,oz}-fit.json tmp/compass/{alice,oz}-*.vzc > COMPASS-PILOT.sha256
python -m experiments.compass_fit test
shasum -a256 results/compass_{book_test,menu_test,choices_test}.csv tmp/compass/{24,27,32,41}-fit.json tmp/compass/{24,27,32,41}-*.vzc > COMPASS-READY.sha256
shasum -a256 -c COMPASS-PILOT.sha256 COMPASS-READY.sha256 BEARINGS-RANKS.sha256
python -m experiments.compass_grade
```

The writer reads projection rows, codes and paragraph ranges. It uses no test answer or query to select a record. Each `.vzc` in the private working directory is one independently priced alternative. It may contain a volume's normalized token IDs. Do not redistribute that directory with the aggregate results. The shared table `shared.npz` is an extra 24.62 MB on this run. The grade requires the same choices, reads the serialized packets and checks their document frequencies against those derived directly from the source. It computes the original float64 scores independently and records every top-set change from DE's float32 calculation. Query inputs are already projected. The component clocks for all the competing packet types are diagnostic. Do not use them for a claim about a complete service.

## DH. Give the encoder every word in the vocabulary

[Carrier construction](CARRIERS.md) · [Frozen choices](CARRIERS-FIT.md) · [Mathematics](THEORY.md#417-what-is-lost-by-replacing-words-with-their-typical-responses)

Finish DC to DG first. Keep both environments available and use a single numerical thread. The special projection program uses the same interpreter as the original book study. The other steps use the CPU environment of this study. Start a new reproduction in an empty carrier directory. As in earlier sections, checksums containing timing records or local working files refer to that particular run. Regenerate those in the reproduction checkout.

```sh
python -m pytest -q tests/test_carriers*.py
shasum -a256 -c CARRIERS-CODE.sha256 CARRIERS-WRITER.sha256 CARRIERS-GRADE.sha256
python -m experiments.carriers_coverage
../bookfield/.venv/bin/python -B experiments/carriers_encode.py "$PWD/../bookfield" "$PWD/tmp/carriers" "$PWD/results"
shasum -a256 results/carriers_encoding.csv tmp/carriers/{isolated,carried}.npy > CARRIERS-ENCODE.sha256
python -m experiments.carriers_fit dev
shasum -a256 results/carriers_{tables,dev,dev_time,pick}.csv tmp/carriers/*.npz > CARRIERS-DEV.sha256
python -m experiments.carriers_fit test
shasum -a256 results/carriers_{ready,write}.csv tmp/carriers/*.vzc > CARRIERS-READY.sha256
shasum -a256 -c CARRIERS-ENCODE.sha256 CARRIERS-DEV.sha256 CARRIERS-READY.sha256 COMPASS-READY.sha256
python -m experiments.carriers_grade
```

The tables need estimates from *Wild* and *Glass*. Every new carrier supplies the response at a chosen position among ordinary active slots, including for special-token codes. Compare the selected policy names on the two short books. Check for 508 distinct candidates per book, 22 named views if the chosen method has a probe list, and one deployment for each distinct winner in each of the four longer books. Reading the same packet twice does not count as an independent experiment. The grader checks all repeated scores against DG, with separate rows for four-source questions. Keep the packets and embeddings local. The aggregate outcomes contain no book text.

## DI. Select precision at the width a long book can afford

[Plan](WIDTHS.md) · [Derivation](THEORY.md#420-a-residual-regression-at-the-retained-width)

Use the single-thread CPU setup and complete DH first. The four long titles determine four tables of feasible widths from source metadata. The development queries come only from the two earlier short books. Set the working directory to this study. Recreate in a fresh checkout as before.

```sh
python -m pytest -q tests/test_widths*.py
shasum -a256 -c WIDTHS.sha256 WIDTHS-WRITE.sha256 WIDTHS-GRADE.sha256
python -m experiments.widths_fit dev
shasum -a256 results/widths_{geometry,dev,dev_time,pick}.csv > WIDTHS-DEV.sha256
python -m experiments.widths_fit test
shasum -a256 results/widths_{ready,write}.csv tmp/widths/*.vzc > WIDTHS-READY.sha256
shasum -a256 -c WIDTHS-DEV.sha256 WIDTHS-READY.sha256
python -m experiments.widths_grade
```

The writer evaluates all reported settings at each distinct matching width. It shares computations if a pair of shapes use identical parameters. Check that the ordinary 16-bit packets reproduce DH byte for byte before comparing the new rules. The reader repeats the full contextual calculation and the earlier deployed scores and checks them against the saved panel. Use the same IDF and questions throughout. Working packets and all source streams remain private. All eight uncertainty comparisons use the same paired draws within title.


## DJ. Test the compact reader on all sixteen larger books

[Plan](SHELVES.md) · [Width rule](WIDTHS.md)

Use the single-thread CPU setup and complete DI first, including the original bookfield environment, the complete public novel inputs, and the direct and trained retrieval controls. Work in a fresh study tree. The first interpreter is the original bookfield environment. The main one is the zoom environment. Use the same input editions and all WordPiece windows. Run from this study.

```sh
python -m pytest -q tests/test_shelves*.py
shasum -a256 -c SHELVES.sha256 SHELVES-{ENCODE,PLAN,FIT,READ,RUN,GRADE}.sha256
../bookfield/.venv/bin/python -B experiments/shelves_encode.py "$PWD/../bookfield" "$PWD/tmp/shelves" "$PWD/results" catalogue
../bookfield/.venv/bin/python -B experiments/shelves_encode.py "$PWD/../bookfield" "$PWD/tmp/shelves" "$PWD/results" pilot
shasum -a256 results/shelves_{codes,pilot}.csv > SHELVES-CODES.sha256
python -m experiments.shelves_plan
shasum -a256 results/shelves_{geometry,dev,dev_time,pick}.csv > SHELVES-PICK.sha256
python -m experiments.shelves_run
python -m experiments.shelves_run --verify-only
shasum -a256 results/shelves_{source,records,write,times,checks,ranks}.csv > SHELVES-READY.sha256
shasum -a256 -c SHELVES-{CODES,PICK,READY}.sha256
python -m experiments.shelves_grade
python -m experiments.shelves_sensitivity
```

The second command is a post-hoc check. Compare the 16 label groups with 15 independent works, then drop the disputed edition and restrict to questions with complete addresses. Keep the primary results and the sensitivity checks separate.

The pilot replays a complete book and all its questions before using the larger titles. In the first run the stages for book 25 ran separately, then the driver verified them again and processed the other fifteen. The driver leaves a preexisting source projection alone. By default it releases a projection it created after verifying every record and ranking for that book. Use `--keep-projections` on a new run to retain the extra 4.4 GB of original V arrays. Access no answer labels until all 16 lists and the readiness manifest are complete. In the intervals a question draw preserves title sizes. A title draw gives each title the same weight. Treat a packet byte as a storage unit, a decoded array as a separate working cost and the question encoder and original text as separate requirements.

## DK. Verify the live search against every full score

[Initial calculation](WATER.md) · [Live contract](WATER-LIVE.md) · [Numerical proof](THEORY.md#423-a-bound-for-the-actual-finite-search)

Use the same interpreter and CPU settings. Complete DI for the first two runs and DJ through the sealed rankings for the last. A C++17 compiler and pybind11 are required. Leave the compiler in ordinary binary64 mode. The extension build disables floating contraction.

```sh
python -m pytest -q tests/test_water.py tests/test_water_live.py
shasum -a256 -c WATER.sha256 WATER-{CODE,LIVE,LIVE-CODE}.sha256
python -m experiments.water
shasum -a256 results/water_{visits,scores,choice,times}.csv > WATER-RESULTS.sha256
python -m experiments.water_live pilot
shasum -a256 results/water_pilot_{visits,audit,storage}.csv > WATER-PILOT.sha256
shasum -a256 -c SHELVES-READY.sha256 WATER-PILOT.sha256
python -m experiments.water_live long
```

The diagnostic tries 18 settings each for contextual and table queries. The native audit uses the chosen normalization, with zero, one and four revealed types. The threshold is discovered during the search. Recheck every upper bound and both the addresses and scores of the direct native answers. Compare against the earlier reader too. On the four pilot titles, recompute its unmodified scores. On the larger titles, check the frozen top eight. The value −1 for the large-book score difference means no comparison of the **original** real-valued scores was made. Every score of the new finite reader is still evaluated. Do not report the duration of a combined verification run as search latency.


## DL. Compare exact readers from the search kernel and from fresh question strings

[Variants](STREAM.md) · [Raw service contract](STREAM-CLOCK.md) · [Pilot results](evidence/WATER.md)

Finish DK, including the on-disk records for all twenty volumes, before running the live comparison. Use the single-thread CPU settings in this study and the frozen model and tokenizer in `../bookfield/tmp/minilm`. Keep the environment offline. Use the Mac requirements matching the original projection models.

```sh
python -m pytest -q tests/test_stream*.py tests/test_water*.py
shasum -a256 -c STREAM.sha256 STREAM-{CODE,CLOCK,IMPLEMENTATION}.sha256
python -m experiments.stream
shasum -a256 results/stream_{pilot,times,pick}.csv > STREAM-PILOT.sha256
python -m experiments.stream_clock pilot
python -m experiments.stream_report pilot
python -m experiments.stream_clock long
shasum -a256 results/stream_long_{hardware.csv,index.csv,live.csv,responses.npz} > STREAM-HELD.sha256
shasum -a256 -c STREAM-HELD.sha256
python -m experiments.stream_report long
shasum -a256 results/stream_long_{totals,pairs,quality}.csv > STREAM-RESULTS.sha256
python -m experiments.stream_sensitivity
shasum -a256 experiments/stream_sensitivity.py results/stream_long_sensitivity.csv > STREAM-WORKS.sha256
```

The first program chooses the fastest full and adaptive variants on the four familiar titles. Check the names before making comparisons. The live program requires the original frozen pair. For replay on a computer that selects a different pair, keep the original `stream_pick.csv` and save the local selection separately. The six-question pilot is a software check. Its reporter evaluates the earlier batched reader to compare order but times none of that work. The second pass reverses both the question order and the order of methods for every question. Keep the machine free of long training jobs for the final measurement. Each individual fresh query includes the question encoder or the table as specified, the new type lookup and the native search. The trained control in the quality table uses the earlier saved ranks. It has no time in this comparison.


## DM. Fit compact approximations to the pretrained passage scores

[Geometry](VERTICES.md) · [Frozen choices and evaluation](VERTICES-MENU.md) · [Writer](experiments/vertices_write.py) · [Fresh read](experiments/vertices_read.py)

Complete the volume study with all 44 editions, its earlier score files, lengths and split assignments. The release in `tmp/colbert` must match `sources.json` exactly. The question and passage matrices, packets, ranks and checks in `tmp/vertices` stay local. Allocate at least 3 GB beyond the model, the 2.16 GB of temporary binary16 vectors and the packet variants. Use a fresh copy. Time columns and order near numerical ties can change. Keep the published manifests separately and bind the local inputs at the same steps before proceeding. The examples below use zsh or bash and work from the study directory.

```sh
export REFSITE="$PWD/tmp/verify-env/lib/python3.13/site-packages"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_vertex*.py
shasum -a256 -c VERTICES{,-CODE,-CODES,-SUPPORT,-ATLAS,-CENTROIDS,-PACKAGE,-PROGRAM,-GRADE}.sha256
awk '{print $2}' VERTICES-MENU.sha256 > tmp/vertices-menu-inputs.txt
for split in train val test; do
    role=$(printf '%s' "$split" | tr '[:lower:]' '[:upper:]')
    PYTHONPATH="$REFSITE" python -m experiments.vertices_codes "$split"
    PYTHONPATH="$REFSITE" python -m experiments.vertices_encode "$split" docs
    shasum -a256 "results/vertices_${split}_codes.csv" > "VERTICES-${role}_CODES.sha256"
    shasum -a256 "results/vertices_${split}_docs.csv" > "VERTICES-${role}_DOCS.sha256"
done
PYTHONPATH="$REFSITE" python -m experiments.vertices_encode train ask
shasum -a256 results/vertices_train_ask.csv > VERTICES-TRAIN_ASK.sha256
python -m experiments.vertices_atlas
python -m experiments.vertices_centroids
shasum -a256 results/vertices_atlas{,_sources}.csv > VERTICES-ATLAS-FIT.sha256
shasum -a256 results/vertices_centroids.csv > VERTICES-CENTROIDS-FIT.sha256
xargs shasum -a256 < tmp/vertices-menu-inputs.txt > VERTICES-MENU.sha256
shasum -a256 -c VERTICES-MENU.sha256
python -m experiments.vertices_write val
python -m experiments.vertices_write val --verify-only
shasum -a256 results/vertices_val_{records,costs,seals}.csv > VERTICES-VAL-READY.sha256
PYTHONPATH="$REFSITE" python -m experiments.vertices_encode val ask
shasum -a256 results/vertices_val_ask.csv > VERTICES-VAL_ASK.sha256
python -m experiments.vertices_read val
shasum -a256 VERTICES-MENU.sha256 VERTICES-VAL-READY.sha256 results/vertices_val_{ask,checks,ranks,scores}.csv results/vertices_choices.csv > VERTICES-CHOICES.sha256
shasum -a256 -c VERTICES-CHOICES.sha256
python -m experiments.vertices_write test
python -m experiments.vertices_write test --verify-only
shasum -a256 results/vertices_test_{records,costs,seals}.csv > VERTICES-TEST-READY.sha256
PYTHONPATH="$REFSITE" python -m experiments.vertices_encode test ask
shasum -a256 results/vertices_test_ask.csv > VERTICES-TEST_ASK.sha256
python -m experiments.vertices_read test
shasum -a256 VERTICES-CHOICES.sha256 VERTICES-TEST-READY.sha256 results/vertices_test_{ask,checks,ranks,scores}.csv > VERTICES-TEST-READ.sha256
shasum -a256 -c VERTICES-TEST-READ.sha256
python -m experiments.vertices_grade
```

The document-only steps can proceed independently. The calibration directions used to construct each record always come from training. Precompute **all** records in a split before giving that split's questions to the new model. The first read writes addresses, score discrepancies and rank metrics without consulting the task labels. Grading needs the original benchmark evidence and includes both editions of the duplicated story in a single group. Count the shared dictionary once for a collection and each complete record once. Do not mix the cost of generating all alternatives with the write time for a deployed record.

## DN. Calibrate simultaneous recovery of three passage lists

[Stopping rule and targets](LAST.md) · [Reader](experiments/last_read.py) · [Grouped tests](experiments/last_grade.py)

Use the fixed three-byte word record, the twelve-byte record and the original full scores in DM. The validation run needs only the choices, validation records and validation questions. The test read requires the fully verified DM ranking manifest. Publish the choice of calibration levels before the test read.

```sh
python -m pytest -q tests/test_last*.py
shasum -a256 -c LAST{,-PROGRAM,-GRADE}.sha256
python -m experiments.last_read val
shasum -a256 results/last_prices.csv > LAST-PRICES.sha256
shasum -a256 -c LAST-PRICES.sha256 VERTICES-TEST-READ.sha256
python -m experiments.last_read test
shasum -a256 results/last_ranks.csv > LAST-READ.sha256
shasum -a256 -c LAST-READ.sha256
python -m experiments.last_grade
```

The experiment has access to every fine score to identify the last winner and check the decisions of a simulated reader. Only the prefixes paid for by a policy supply its stopping statistic. The quantities of work are address counts and position counts. A timer on this program would charge the computation of unopened scores and bookkeeping for several alternative rules.

## DO. Time uncached calls from questions to returned text

[Live construction](LAST-LIVE.md) · [Service contract](LAST-CLOCK.md) · [Caller](experiments/last_clock.py) · [Independent replay](experiments/last_verify.py)

Use the released word and context records, the original question encoder and the two earlier stages DM and DN. Retain the single-thread environment variables and `REFSITE` from DM. Use a quiet computer for the final timings. The development block test chooses a numerical layout before timing full requests. A different choice needs its own study and must not silently change the teacher used for the next comparisons. Measure inference at the same model revision as the earlier question bank.

```sh
python -m pytest -q tests/test_last*.py
shasum -a256 -c LAST{,-KERNEL,-LIVE,-CLOCK,-CALLS,-TRIAL,-VERIFY,-PRICES}.sha256 TWINS-BANK.sha256
python -m experiments.last_kernel
shasum -a256 results/last_{kernel,pick}.csv > LAST-PICK.sha256
PYTHONPATH="$REFSITE" python -m experiments.last_clock val
shasum -a256 results/last_val_{setup,calls,hardware}.csv > LAST-PRACTICE.sha256
PYTHONPATH="$REFSITE" python -m experiments.last_verify val
shasum -a256 results/last_val_{verification,service}.csv > LAST-CHECK.sha256
PYTHONPATH="$REFSITE" python -m experiments.last_clock test
shasum -a256 results/last_test_{setup,calls,hardware}.csv > LAST-HELD.sha256
PYTHONPATH="$REFSITE" python -m experiments.last_verify test
shasum -a256 results/last_test_{verification,service,costs,volumes,intervals}.csv > LAST-SERVICE.sha256
```

Every full read independently obtains its input from a raw string. The verification step gets the stored addresses and recomputes the scores for **all** paragraphs. That computation and the statistical analysis are outside the timed interval.

## DP. Replace the encoders one at a time and together

[Training material](TWINS.md) · [Comparison](TWINS-FIT.md) · [Small models](src/twins_model.py) · [Independent inference](src/twins_read.py)

Start from DM and the SQuAD 1.1 training file in `tmp/train.json`. Use the same environment variables. Reserve an additional gigabyte for the bank and local trials. The initial comparison checks that prompt construction and masking reproduce the full model. The six separate fits reject a destination that already contains weights. Each role can run independently. Keep the weights and all raw inputs private. The question and document files are role-specific, and the same lexical tables serve all six fits.

```sh
python -m pytest -q tests/test_twins*.py
shasum -a256 -c TWINS{,-BANK,-MEANS,-FIT,-PROGRAM,-EXAM}.sha256
PYTHONPATH="$REFSITE" python -m experiments.twins_bank --pilot
shasum -a256 results/twins_pilot.csv > TWINS-PILOT.sha256
PYTHONPATH="$REFSITE" python -m experiments.twins_bank
shasum -a256 results/twins_bank.csv > TWINS-TEACHER.sha256
python -m experiments.twins_means
shasum -a256 results/twins_tables.csv > TWINS-TABLES.sha256
python -m experiments.twins_fit query
shasum -a256 results/twins_query_{vector,values,faces}_{fit,epochs}.csv > TWINS-QUERY.sha256
python -m experiments.twins_fit document
shasum -a256 results/twins_document_{vector,values,faces}_{fit,epochs}.csv > TWINS-DOCUMENT.sha256
python -m experiments.twins_read val
shasum -a256 results/twins_val_{checks,ranks,scores}.csv > TWINS-VAL.sha256
python -m experiments.twins_read test
shasum -a256 results/twins_test_{checks,ranks,scores}.csv > TWINS-TEST.sha256
python -m experiments.twins_grade
shasum -a256 results/twins_{quality,editions,pairs,changes}.csv > TWINS-RESULTS.sha256
```

On a new training run preserve hashes of the regenerated targets, even if a small floating-point difference is the only change. The training figures, whole-book score times and document encoding times are different measurements. This experiment uses integer WordPiece sequences for the student writer. An independent serving measurement must include the construction of those sequences from the actual strings.

## DQ. Calibrate partial readings against the next winning passage

[Separation argument](NEIGHBORS.md) · [Menu](NEIGHBORS-MENU.md) · [Trace](native/neighbor.cpp) · [Matched comparisons](src/neighbor_grade.py)

Use DM, DN and the kernel selection of DO. The authority is a complete finite lookup with eight signs per table, recomputed for each question. The offline trace may see every value. It is not a timing implementation. Prices fit on development requests and the cost comparison of those prices must finish before the final test.

```sh
python -m pytest -q tests/test_neighbor*.py
shasum -a256 -c NEIGHBORS{,-MENU,-READ,-GRADE}.sha256
python -m experiments.neighbor_read prices
shasum -a256 results/neighbor_{prices,prices_records}.csv > NEIGHBORS-PRICES.sha256
python -m experiments.neighbor_read val
shasum -a256 results/neighbor_{costs,choices,val_records}.csv > NEIGHBORS-CHOICES.sha256
python -m experiments.neighbor_read test
shasum -a256 results/neighbor_test_records.csv > NEIGHBORS-TEST.sha256
python -m experiments.neighbor_grade
shasum -a256 results/neighbor_{outcomes,frontier,paired}.csv > NEIGHBORS-RESULTS.sha256
```

Only the last command accesses the answer labels. The trace compares the lower-bound calculation at full resolution bit by bit with the authoritative full reading for each passage in the original shortlist. The reference itself includes every paragraph, even those unavailable to the partial reader. Keep the temporary rankings, incidence widths and all per-question costs in `tmp/neighbors`.

## DR. Check live openings of individual corrections

[Policy and memory](evidence/NEIGHBORS.md) · [Service contract](NEIGHBORS-LIVE.md) · [Online code](native/neighbor_live.cpp)

Use DQ's completed traces for offline verification. The live path receives the repaired code of each word in storage. It never receives the trace, lookup results for individual words, winners or annotations. This test uses the same encoder environment and single-thread flags as DM. Separate the last two test steps from background CPU work.

```sh
python -m pytest -q tests/test_neighbor*.py
shasum -a256 -c NEIGHBORS{,-MENU,-READ,-GRADE,-LIVE,-PILOT,-CLOCK}.sha256
python -m experiments.neighbor_pilot val
shasum -a256 results/neighbor_{val_checked,pilot,pick}.csv > NEIGHBORS-PICK.sha256
python -m experiments.neighbor_pilot test
shasum -a256 results/neighbor_test_checked.csv > NEIGHBORS-CHECK.sha256
PYTHONPATH="$REFSITE" python -m experiments.neighbor_clock val
shasum -a256 results/neighbor_val_{calls,hardware}.csv > NEIGHBORS-PRACTICE.sha256
PYTHONPATH="$REFSITE" python -m experiments.neighbor_verify val
shasum -a256 results/neighbor_val_verification.csv > NEIGHBORS-VERIFIED.sha256
PYTHONPATH="$REFSITE" python -m experiments.neighbor_clock test
shasum -a256 results/neighbor_test_{calls,hardware}.csv > NEIGHBORS-TIMED.sha256
PYTHONPATH="$REFSITE" python -m experiments.neighbor_verify test
shasum -a256 results/neighbor_{test_verification,service,intervals}.csv > NEIGHBORS-SERVICE.sha256
```

The first pair of checks uses the original numerical questions to compare each partial order, bill and returned value at all three sizes. The service calls at eight start from a raw string. The recheck uses the actual query directions obtained in those calls, so small changes caused by singleton encoding appear separately from errors in the new reader.

## DS. Separate packing losses from stopping losses

[Hypothesis](GAUGE.md) · [Implementation check](GAUGE-CHECK.md) · [Exact two-passage example](THEORY.md#437-an-exact-matching-word-can-lose-with-no-clipping)

Use DM, the two sets of earlier source vectors and the original question vectors. The published binary in this test requires Apple ARM and CPython 3.12. We used 3.12.9. The environment is separate from the interpreter that grades the saved addresses. The wheel is distributed by the [Col-Bandit authors](https://pypi.org/project/colbandit/0.1.0/). The installer checks the downloaded wheel hash, then the numerical program checks the installed interface and library hashes.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
uv venv --python 3.12.9 tmp/band-env
PY=tmp/band-env/bin/python
uv pip install --python "$PY" --only-binary=:all: \
  'https://files.pythonhosted.org/packages/10/d5/1078ed9e5843c8288bea3c0bbdbdd0550ec446844bd1c790cd116e5d7ac0/colbandit-0.1.0-cp312-cp312-macosx_14_0_arm64.whl#sha256=65585c46122a8a0b0b6f9edd050d049fc6101fe7d94e704cab0133c820af3ba8' \
  numpy==2.5.5 orjson==3.13.0 scipy==1.18.1 pybind11==3.1.0 pytest==9.2.0
"$PY" -m pytest -q tests/test_gauge*.py
shasum -a256 -c GAUGE{,-CHECK,-READ,-GRADE}.sha256
"$PY" -m experiments.gauge_example
shasum -a256 tests/test_gauge_example.py experiments/gauge_example.py results/gauge_example.csv >GAUGE-EXAMPLE.sha256
"$PY" -m experiments.gauge_read val
shasum -a256 results/gauge_val_{geometry,charges,work,numerical,ranks,hardware}.csv >GAUGE-VAL.sha256
"$PY" -m experiments.gauge_read test
shasum -a256 results/gauge_test_{geometry,charges,work,numerical,ranks,hardware}.csv >GAUGE-TEST.sha256
python -m experiments.gauge_grade val
shasum -a256 results/gauge_val_{outcomes,paired}.csv >GAUGE-VAL-SCORES.sha256
python -m experiments.gauge_grade test
shasum -a256 results/gauge_test_{outcomes,paired}.csv >GAUGE-TEST-SCORES.sha256
```

An interrupted capture reuses a complete edition only if all pinned sources, versions and inputs match. Keep the aggregate CSV files and their manifests. Per-question ranks, witnesses and downloads stay outside the release. On other hardware the algebra is unchanged. The numbers specific to the packing kernel require a new protocol and measurement.

## DT. Repeat the numerical comparison on arguments

[Protocol](ARGUMENT.md) · [SHA and Git object identifiers](experiments/argument_sources.json) · [Excluding self-matches](src/argument_grade.py)

Use DS's pinned environment and the same reference interpreter as DM for encoding only. The installer uses public [ColBERTv2 weights](https://huggingface.co/lightonai/colbertv2.0/tree/0b9b1e380096a3b72b6b4877f68d59effb62e0f2), [BEIR ArguAna](https://huggingface.co/datasets/BeIR/arguana/tree/9bcf8fc0320c4e3860e25b8b85fa205fcdd7078f) and the [judgments](https://huggingface.co/datasets/BeIR/arguana-qrels/tree/ae5468c6f1c198109a8af5f0d4dc58bd18b6fea7). See the releases for attribution and use conditions. Only the aggregate comparisons are included here. Allow about 1.3 GB of new local files plus additional free scratch space, and several GB of temporary working memory for the index.

```sh
PY=tmp/band-env/bin/python
python -m experiments.argument_fetch
python -m pytest -q tests/test_wordpiece.py tests/test_argument*.py
"$PY" -m pytest -q tests/test_argument_score.py
shasum -a256 -c ARGUMENT{,-ENCODER,-READ,-GRADE}.sha256
PYTHONPATH="$REFSITE" python -m experiments.argument_encode --pilot
shasum -a256 results/argument_inputs.csv >ARGUMENT-INPUTS.sha256
PYTHONPATH="$REFSITE" python -m experiments.argument_encode
shasum -a256 results/argument_encoding.csv >ARGUMENT-ENCODED.sha256
"$PY" -m experiments.argument_read
shasum -a256 results/argument_{hardware,geometry,charges,work}.csv >ARGUMENT-ORDERS.sha256
python -m experiments.argument_grade
shasum -a256 results/argument_{outcomes,pairs}.csv >ARGUMENT-RESULTS.sha256
```

The new encode step starts with a fresh destination below `tmp/argument`. An interrupted read can be resumed with unchanged inputs. Every 64 requests it saves a numerical trace privately. The dataset checks use source identifiers and duplicate bodies to define exclusions and grouped uncertainty before scoring. The last program alone combines those judgments with the captured addresses.

## DU. Distinguish missing sources from repeated matches

Use the main Python 3.13 environment and the same book inputs, independent question and document encodings, student checkpoints, static word models and source maps as CH, DP and the [book vector study](VERTICES-MENU.md). Work in a separate reproduction tree. The following commands regenerate measurement and output manifests in that tree. For a test with the supplied numerical fits skip the fit and preserve `ROLES-TREES.sha256` with its original files. The [data credits](ROLES-SOURCES.md) describe independent inputs.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
python -m pytest -q tests/test_role*.py tests/test_wordpiece.py
shasum -a256 -c ROLES{,-FIT,-FEATURES,-LEARN,-PRIOR-CODE,-SCORE,-MENU,-DECODER,-DISPLAY,-GRADE}.sha256
python -m experiments.role_samples
shasum -a256 results/role_train{,_features}.csv >ROLES-SAMPLES.sha256
python -m experiments.role_prior
shasum -a256 results/role_prior.csv >ROLES-PRIOR.sha256
python -m experiments.role_fit
shasum -a256 results/role_fit.csv output/roles/*.cbm >ROLES-TREES.sha256
python -m experiments.role_score val
shasum -a256 results/role_val_{records,features}.csv >ROLES-VAL.sha256
python -m experiments.role_select
shasum -a256 results/role_{loss,laws,prices,choices}.csv >ROLES-CHOICES.sha256
python -m experiments.role_score test
shasum -a256 results/role_test_{records,features}.csv >ROLES-TEST.sha256
python -m experiments.role_orders
shasum -a256 results/role_orders.csv >ROLES-ORDERS.sha256
python -m experiments.role_eval
shasum -a256 results/role_test_{loss,math,outcomes,works,paired,anchors,upper,possible}.csv >ROLES-RESULTS.sha256
```

The 26 final order files in `tmp/roles` are local numerical readings. Each contains one list of purchases for the independent single view, another for the four nested views and one for the two fixed ranks. Check their hashes before joining with the location map. The last program also reads the earlier [live SWIFT results](results/swift_live_test_books.csv). Keep the original file and verified manifest when comparing to that original run. The [explanation](evidence/ROLES.md) covers the different eligibility rules for prediction and delivery.

## DV. Decide whether to transmit the new information

Complete DU first. The live numerical acquisition uses the [same adapted pair scorer](RACE-REVIEW.md) from the race experiment. The [source inventory](INFLUENCE-SOURCES.md) and [input checks](experiments/influence_read.py) fix its exact identity. GPU and CPU versions can give different scores, especially at near ties. To train a fresh adapter independently, record its new hash in a separate tree and report the changed input. The supplied final numerical score correctors are independent of the private question-level arrays. The four development folds must be regenerated to repeat the parameter selection.

```sh
python -m pytest -q tests/test_influence*.py
shasum -a256 -c INFLUENCE{,-READ,-FIT,-FEATURES,-LEARN,-SELECTION,-FINAL,-GRADE}.sha256
python -m experiments.influence_read smoke
python -m experiments.influence_read val
shasum -a256 results/influence_val_read.csv >INFLUENCE-VAL.sha256
python -m experiments.influence_read test
shasum -a256 results/influence_test_read.csv >INFLUENCE-TEST.sha256
python -m experiments.influence_panel
shasum -a256 results/influence_val_features.csv >INFLUENCE-SAMPLES.sha256
python -m experiments.influence_fit
shasum -a256 results/influence_{models,reference}.csv output/influence/*.{cbm,npz} >INFLUENCE-MODELS.sha256
python -m experiments.influence_select
shasum -a256 results/influence_{menu,selected}.csv >INFLUENCE-CHOICES.sha256
python -m experiments.influence_test
shasum -a256 results/influence_decisions.csv >INFLUENCE-ORDERS.sha256
python -m experiments.influence_eval
shasum -a256 results/influence_test_{outcomes,work,forecasts,paired,changes}.csv >INFLUENCE-RESULTS.sha256
```

The acquisition code uses no evidence outcomes. A prefix is copied into separate storage before it reaches any update rule. On every book the full 512-dimensional solve is checked against the narrow solve for one request at each price. The independent single-view grade, nested grade, paired contrasts and feasible successes are computed only after sealing every new decision file. The grading program independently reproduces the first-stage control.

## DW. Separate influence on the reading order from the 512 paid observations

Complete DU and DV, keeping the first 96 observations and their exact address permutations. Read [the acquisition plan](SCATTER.md) and [the operating points](SCATTER-FIT.md). Each new observation uses the same on-device model as DV. Expect **1,124,032** distinct new pair evaluations, plus smoke and audit samples. Verify the forecasts and test decisions in this order.

```sh
python -m pytest -q tests/test_scatter*.py
shasum -a256 -c SCATTER{,-READ,-FIT,-LEARN,-POLICY,-SELECT,-FINAL,-GRADE}.sha256
python -m experiments.scatter_read smoke
python -m experiments.scatter_read val
shasum -a256 results/scatter_val_read.csv >SCATTER-VAL.sha256
python -m experiments.scatter_read test
shasum -a256 results/scatter_test_read.csv >SCATTER-TEST.sha256
python -m experiments.scatter_fit
shasum -a256 results/scatter_models.csv output/scatter/*.{npz,cbm} >SCATTER-MODELS.sha256
python -m experiments.scatter_select
shasum -a256 results/scatter_{grid,interpret,prices,selected}.csv >SCATTER-CHOICES.sha256
python -m experiments.scatter_test
shasum -a256 results/scatter_{decisions,audit,precision,calibration}.csv >SCATTER-ORDERS.sha256
python -m experiments.scatter_grade
shasum -a256 results/scatter_test_{bills,forecasts,outcomes,work,envelope,paired,changes}.csv >SCATTER-RESULTS.sha256
```

The comparison uses paid masks for each group of at most 32 consecutive requests. The second round of the numerical audit conditions on the shared initial event and the actual purchases of the first round. The reference comparator sees the entire list only at its full operating point. The result files contain aggregates. The per-candidate response tables remain local. See the [outcomes and operating limits](evidence/SCATTER.md).

## DX. Ask whether previous questions help find the next subject

Start with the model environment and the complete local training, development and test arrays from DU and DV. Keep the 44 book files, 16 sample tables used to train the first-stage model, all eight development correction panels and the sealed local decisions for 20 final editions. The common sample has a [documented qualification](SUBJECTS-SAMPLE.md). The forecast for each question may use its own features and the in-memory state before that question. A history always starts empty on the next book.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_subjects*.py
shasum -a256 -c SUBJECTS{,-PRIOR,-FIT,-SAMPLE,-LEARN,-HISTORY,-OBSERVE,-SELECTION,-FINAL,-GRADE,-ORACLE,-BOUND}.sha256
python -m experiments.subjects_prior
shasum -a256 results/subjects_{prior,inputs}.csv >SUBJECTS-INPUTS.sha256
python -m experiments.subjects_fit
shasum -a256 results/subjects_{training,models}.csv output/subjects/*.cbm >SUBJECTS-MODELS.sha256
python -m experiments.subjects_read val
shasum -a256 results/subjects_val_read.csv >SUBJECTS-VAL.sha256
python -m experiments.subjects_read test
shasum -a256 results/subjects_test_read.csv >SUBJECTS-TEST.sha256
python -m experiments.subjects_select
shasum -a256 results/subjects_{val_filter,menu,selected}.csv >SUBJECTS-CHOICES.sha256
python -m experiments.subjects_test
shasum -a256 results/subjects_{decisions,test_filter}.csv >SUBJECTS-ORDERS.sha256
python -m experiments.subjects_grade
shasum -a256 results/subjects_test_{outcomes,work,changes,paired,terms}.csv >SUBJECTS-RESULTS.sha256
python -m experiments.subjects_oracle
shasum -a256 results/subjects_oracle.csv >SUBJECTS-LIMIT.sha256
```

The last command involving Python is an answer-key diagnostic. Its comparisons intentionally see information no production reader can obtain. In its bound rows the word and item values use −1 for quantities not measured. See [the oracle definition](SUBJECTS-ORACLE.md) and [the resulting limits](evidence/SUBJECTS.md). Numerical histories, dictionary entries and individual rankings stay in local scratch space. The three released trees accept only derived numerical features.

## DY. Integrate every price on the same field

[Problem](STRIPS.md) · [Frozen cases](STRIPS-CLOCK.md) · [Outcomes](evidence/STRIPS.md)

Complete DW for the 20 actual requests. The synthetic and rational tests need no book text. Use one numerical thread throughout. The large random case runs again in an isolated child process for each method. Its peak RSS includes the interpreter. One pass above 8,192 is a scale probe. The warm-up sizes and construction of fixed nodes are outside the timed interval.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
shasum -a256 -c STRIPS{,-CLOCK,-EXACT,-NATIVE,-MEASURE}.sha256
python -m pytest -q tests/test_strips*.py
python -m experiments.strips_clock pilot
python -m experiments.strips_clock test
shasum -a256 results/strips_{scale,memory,books,boundary,resolution,hardware}.csv >STRIPS-RESULTS.sha256
```

## DZ. Control the sum of absolute errors

[Question](SHORE.md) · [Schedule](SHORE-PLAN.md) · [Results](evidence/SHORE.md)

Use the main interpreter with mpmath 1.3.0. The scalar program evaluates a closed-form derivative. The independent Gaussian check polishes roots at 75 decimal places and uses an analytic bound on omitted terms. The published estimate column implements the bound on the same polynomial. The optional upper sizes in that table do not allocate arrays proportional to the nominal number of candidates. For the full vector program complete DW as in DY.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
shasum -a256 -c SHORE-PLAN.sha256 SHORE-CODE.sha256
python -m pytest -q tests/test_shore.py
python -m experiments.shore_scalar pilot
python -m experiments.shore_vectors pilot
python -m experiments.shore_scalar test
shasum -a256 results/shore_{grid,scalar}.csv >SHORE-ANALYTIC.sha256
python -m experiments.shore_vectors test
shasum -a256 results/shore_{vectors,books}.csv >SHORE-RESULTS.sha256
```

## EA. Test the one-price quotation rule

[Plan](LATCH.md) · [Earlier reader](evidence/RATES.md)

Use the main interpreter and existing numerical inputs from the independent quotations comparison. Only the integer decision is timed. The controls receive the same finite entries and charge. Set one numerical thread throughout.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
shasum -a256 -c RATES*.sha256 LATCH.sha256
python -m pytest -q tests/test_latch.py tests/test_rates*.py
python -m experiments.latch_clock pilot
python -m experiments.latch_clock test
shasum -a256 results/latch_{pilot,test}_{blocks,totals,results}.csv >LATCH-RESULTS.sha256
```

## EB. Vary how many question directions a passage sees

[Field](FANS.md) · [Frozen designs](FANS-MENU.md)

Complete DS and keep both the packed and exact candidate data. The optional Apple ARM CPython 3.12.9 implementation includes the published [maxsim-cpu 0.1.0](https://pypi.org/project/maxsim-cpu/0.1.0/) and ColBandit binaries. The payloads are identified by their hashes. The standard interpreter grades the comparison. The first clock also checks the behavior of padding on deliberately negative scores.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export RAYON_NUM_THREADS=1
PY=tmp/band-env/bin/python
uv pip install --no-deps --python tmp/band-env/bin/python 'https://files.pythonhosted.org/packages/05/6e/0bcbb7f3e8ef348a94105c9405004d5e8a28fc5d63542ce2096c9c7b2dbd/maxsim_cpu-0.1.0-cp312-cp312-macosx_11_0_arm64.whl#sha256=8f6860e0f814aa207db202076909409ad2eb73a8de9bf2032ae3335466d2a478'
shasum -a256 -c FANS-PLAN.sha256 FANS.sha256 FANS-GRADE.sha256
"$PY" -m pytest -q tests/test_fans*.py
"$PY" -m experiments.fans_train val
shasum -a256 results/fans_val_{training,menu}.csv >FANS-MENU.sha256
"$PY" -m experiments.fans_clock val
shasum -a256 results/fans_val_{hardware,padding,cost,prepare,records,totals,choices}.csv >FANS-CHOICES.sha256
"$PY" -m experiments.fans_clock test
shasum -a256 results/fans_test_{hardware,padding,cost,prepare,records,totals}.csv >FANS-REPLIES.sha256
"$PY" -m experiments.fans_path test
python -m experiments.fans_grade test
shasum -a256 results/fans_test_{outcomes,audit,effects,bounds,curve}.csv >FANS-RESULTS.sha256
```

## EC. Measure the accuracy of four gradient observations

[Placement and accuracy](PROBES.md) · [Results](evidence/PROBES.md)

The design calculation is independent of every language model. It enumerates distinct sites and checks exact integer ranks and error inequalities. Each representative of an orbit under permutations of the coordinates is weighted by its orbit size. The separate Python code uses rational arithmetic. A C++17 compiler supporting signed 128-bit integers is needed for the exhaustive grid calculation.

```sh
shasum -a256 -c CUBE-PROTOCOL.sha256 PROBES-CODE.sha256
python -m pytest -q tests/test_probes.py
python -m experiments.probes_designs
shasum -a256 results/probes_{grid,corners,inverse,designs}.csv >PROBES-EXACT.sha256
```

## ED. Observe every subset of four marked paragraphs

[Question](CUBE.md) · [Learning and acquisition](CUBE-READ.md)

Use the whole-book evidence and alignment files, the four NovelHopQA Parquet inputs and the same Qwen3 4B model, template and Apple Silicon interpreter as in the earlier answer experiments. The isolated Python 3.11 executable below has the packages in `requirements-generation.txt`. The remaining steps use the main environment. The audit reads the exact chat template separately. It checks every input token before generation. The run command is resumable after a complete question. Never pool partial responses from different prompt digests. The inputs intentionally use the marked paragraph locations. No free-address retrieval is being evaluated.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
GEN=tmp/generation/bin/python
shasum -a256 -c CUBE-MATH.sha256 CUBE-PROTOCOL.sha256 CUBE-CODE.sha256
python -m pytest -q tests/test_cube*.py tests/test_finish_contract.py
for phase in pilot test
do
  python -m experiments.cube_inputs "$phase"
  "$GEN" -m experiments.cube_generate audit "$phase"
done
shasum -a256 results/cube_{pilot,test}_{panel,inputs}.csv >CUBE-INPUTS.sha256
for phase in pilot test
do
  "$GEN" -m experiments.cube_generate run "$phase"
  python -m experiments.cube_grade "$phase"
done
```

The input, answer and reference strings stay in local work files. The released screen receipts use mask bits in increasing paragraph order. The witness files contain the rational score at each mask from zero through fifteen and the exact coefficients, paths and cuts. A changed neural response can change the rational witnesses. Recompute the witnesses on that same table before comparing procedures.

## EE. Replace both book and question encoders on live requests

[Question](RAPID.md) · [Frozen choices](RAPID-FIT.md)

Prepare the small paired models and their WordPiece conventions in DP, the original question encoder and the two earlier sets of addresses in the comparisons above, including the live direct service. The reference package path is the site-packages directory of the pinned transformer environment described earlier. Run timing calls in the reference environment and grade in the main environment. Only clocks for the final test are intended as performance measurements. Training and validation may run with other processes active. Run the initial fitting in an empty `output/rapid` directory.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
REFSITE="$PWD/tmp/verify-env/lib/python3.13/site-packages"
shasum -a256 -c RAPID-{PLAN,FIT,READ,GRADE,BILL}.sha256
python -m pytest -q tests/test_rapid*.py
python -m experiments.rapid_training pilot
python -m experiments.rapid_training train
shasum -a256 results/rapid_samples.csv >RAPID-SAMPLES.sha256
python -m experiments.rapid_fit
shasum -a256 results/rapid_fits.csv output/rapid/*.cbm >RAPID-TREES.sha256
PYTHONPATH="$REFSITE" python -m experiments.rapid_clock pilot
PYTHONPATH="$REFSITE" python -m experiments.rapid_clock val
shasum -a256 results/rapid_{pilot,val}_{calls,hardware,costs}.csv >RAPID-VALID.sha256
python -m experiments.rapid_grade val
shasum -a256 results/rapid_{val_quality,choices}.csv >RAPID-CHOICE.sha256
PYTHONPATH="$REFSITE" python -m experiments.rapid_clock test
shasum -a256 results/rapid_test_{calls,hardware,costs}.csv >RAPID-TEST.sha256
python -m experiments.rapid_grade test
python -m experiments.rapid_cost
shasum -a256 results/rapid_test_{quality,parity,changes,paired,mixtures,inventory,volume}.csv >RAPID-RESULTS.sha256
```

The model files and paired question clocks are distinct from the numerical summaries. Check the integrity of the earlier unmodified arrays before reuse. Rebuilding the student book starts with text, checks agreement with the archived integer IDs outside the timed interval, then discards those archived IDs. In the actual service the original encoder and document arrays are available only to the reference arms.

## EF. Choose which word matches could change both views

[Inspection law](RIVER.md) · [Frozen choices](RIVER-MENU.md)

Use EE and the archived development scores from the earlier role experiment. The live test constructs its cheap tables from scratch. It also recomputes deep comparisons on the actual purchased positions. Static models, contextual references and the development choice in EE share the timing schedule. The candidate lists used for training or development must never replace a newly requested test list. The pilot measures compiled models and the separate implementations of the input features on six questions. A shape error on the first rehearsal called the single-question verifier with a batch. We corrected that call and repeated the whole pilot before test timing.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
REFSITE="$PWD/tmp/verify-env/lib/python3.13/site-packages"
shasum -a256 -c RIVER-{PLAN,MATH,SERVICE,GRADE}.sha256
python -m pytest -q tests/test_river*.py
python -m experiments.river_val
shasum -a256 results/river_{sigma,val_law,val_options,decisions}.csv >RIVER-CHOICES.sha256
PYTHONPATH="$REFSITE" python -m experiments.river_clock pilot
shasum -a256 results/river_pilot_{parity,hardware,costs,calls}.csv >RIVER-PILOT.sha256
PYTHONPATH="$REFSITE" python -m experiments.river_clock test
shasum -a256 results/river_test_{hardware,costs,calls}.csv >RIVER-TEST.sha256
python -m experiments.river_grade
python -m experiments.river_cost
shasum -a256 results/river_test_{parity,law,quality,switches,paired,mixtures,inventory,volume}.csv >RIVER-RESULTS.sha256
```

## EG. Learn a gradient and decide which screens to pay for

[Training design](CUBE-READ.md) · [Decision rules](CUBE-COST.md) · [Probe designs](PROBES.md)

This follows the construction and sixteen independent calls in ED. It has three routes. Fitting the predictors requires the original work text and the local generated replies. Reconstructing the exact field and repeating the entire probe-precision study uses only the released numerical responses, the public input ledger and the source. The decision analysis also needs the released out-of-fold forecasts, the cheap fixed choices and the first-purchase record. No new model execution is necessary for either replay.

For a fresh experiment run the following in a separate checkout with the same input data. The example uses Bash for brace expansion. It computes a **new** ledger for each run. To analyze the published decisions, keep the existing seals and skip the commands which create them and fit the reader. The commands to replay are `python -m experiments.cube_compare test` and `python -m experiments.probes_read test`. The latter enumerates the sixteen responses at multiple levels of component precision. The bound and exact allocation checks fail if purchases or reconstructions disagree. Replays that measure solver times naturally change those time columns.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
shasum -a256 -c CUBE-{MATH,PROTOCOL,CODE,INPUTS,COST,LEARN,COMPARE}.sha256 PROBES-{CODE,READ}.sha256
python -m pytest -q tests/test_{cube*,probes*}.py
for phase in pilot test
do
  tag=$(echo "$phase" | tr '[:lower:]' '[:upper:]')
  shasum -a256 results/cube_"$phase"_{responses,questions,witnesses,orders,changes,levels,omissions,precision}.csv >"CUBE-$tag-REPLIES.sha256"
  python -m experiments.cube_read "$phase"
  shasum -a256 results/cube_"$phase"_{models,overhead,forecast,follow,fixed}.csv >"CUBE-$tag-LEARNED.sha256"
  python -m experiments.cube_compare "$phase"
  shasum -a256 results/cube_"$phase"_{errors,bound,allocations,minimum,paid,plans,mixtures,effects}.csv >"CUBE-$tag-RESULTS.sha256"
  python -m experiments.probes_read "$phase"
  shasum -a256 results/probes_"$phase"_{requests,summary,intervals}.csv >"PROBES-$tag-RESULTS.sha256"
done
```

The two pilot questions belong to one work. Each trains on the other only to check the code. Their apparent accuracy and intervals are irrelevant. In the test panel one full work is held out each time. The primary masks are the numerical solution from the learned gradient, obtained without the actual empty score. For the probe precision diagnostic the exact anchor and actual gradients are available. The precision result cannot be interpreted as the cost of predicting the gradient.

## EH. Certify the decision from the received bit prefixes

[Prediction precision](CUBE-PRECISION.md) · [Measured predictions and fixed masks](CUBE-COST.md)

Proceed after EG. This replay treats the binary64 component forecasts as exact inputs. The separate integer decision is the one to certify. The calculation reads no extra work text, model, tokenizer or generated strings. At a failed step the record identifies the alternative and bit widths. The corresponding endpoint realization can be regenerated by the verifier using the transmitted prefixes and the signs of the coefficient differences.

```sh
shasum -a256 -c CUBE-PRECISION-{PLAN,CODE}.sha256
python -m pytest -q tests/test_cube_precision.py
for phase in pilot test
do
  tag=$(echo "$phase" | tr '[:lower:]' '[:upper:]')
  python -m experiments.cube_precision "$phase"
  shasum -a256 results/cube_"$phase"_{rounds,transmitted,transfer}.csv >"CUBE-PRECISION-$tag.sha256"
done
```

## EI. Retrieve with local scores and whole-book moments

[Design](SPECTRUM.md) · [Calibration](SPECTRUM-AUDIT.md) · [Cost and comparison plan](SPECTRUM-COST.md) · [Development results](evidence/SPECTRUM-PILOT.md)

Use the CPU environment and the same NovelHopQA edition sources, Shimmer and SSE tables, previously fitted combined pair and direct trees, and verified source identity tables as in the RIVER experiment. Tests of the formulas and acquisition rules need no book downloads. The full archival comparison uses the RIVER service records from that run. Recreate those first when starting without local records. As for earlier runs, keep published seals intact in the reference checkout. In a separate reproduction checkout update the **run-specific** seals after regenerating the corresponding inputs. CatBoost serializations carry metadata, so a new fit can give the same predictions under different file hashes. The local sample and model hashes are in the result tables. Matching hashes are required for later stages of a single run.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
shasum -c SPECTRUM-{PLAN,MODELS,CALIBRATION,SERVICE,GRADE}.sha256
python -m pytest -q tests/test_spectrum*.py
python -m experiments.spectrum_fit examples
shasum -a256 results/spectrum_examples.csv >SPECTRUM-SAMPLES.sha256
python -m experiments.spectrum_fit fit
shasum -a256 results/spectrum_fits.csv >SPECTRUM-FITS.sha256
python -m experiments.spectrum_panel val
shasum -a256 results/spectrum_{val_files,val_checks,val_ranking,thresholds}.csv >SPECTRUM-THRESHOLDS.sha256
python -m experiments.spectrum_clock pilot
shasum -a256 results/spectrum_pilot_{creation,hardware,calls,audit}.csv >SPECTRUM-PILOT.sha256
python -m experiments.spectrum_grade pilot
shasum -a256 results/spectrum_pilot_{parity,quality}.csv >SPECTRUM-PILOT-CHECK.sha256
```

Run competitive timings on an otherwise idle machine. Avoid changing the fitted models or the calibration choices. The first call below uses the questions and the prepared books without the support labels. Only the second call opens the full observation transcripts for independent checking. There are 36 methods and two timing passes.

```sh
python -m experiments.spectrum_clock test
shasum -a256 results/spectrum_test_{creation,hardware,calls,audit}.csv >SPECTRUM-SERVICE-RESULTS.sha256
python -m experiments.spectrum_panel test
shasum -a256 results/spectrum_test_{files,checks,ranking}.csv >SPECTRUM-REPLAY.sha256
python -m experiments.spectrum_cost
shasum -a256 results/spectrum_test_{parity,quality,paired,mixtures,limits,repeats,inventory,volume}.csv >SPECTRUM-RESULTS.sha256
```

## EJ. Read after three hypothetical judgments

[Question](ROOTED.md) · [Fitting](ROOTED-FIT.md) · [Bounds and costs](ROOTED-COST.md) · [Interpretation](evidence/ROOTED.md)

Use the same CPU environment, edition sources, earlier ROLES observations and four out-of-fold SUBJECTS predictions. Keep the 16 training, eight development and twenty test editions in their assigned groups. The fitting-only audit reads the local NovelHopQA parquet downloads. Running the numerical tests does not require the books. Follow the run-specific seal procedure in EI. The CatBoost binaries in `output/rooted` and all per-request decisions in `tmp/rooted` stay local. The aggregate inventory records their checksums. A new fit writes fresh metadata.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
shasum -c ROOTED-{PLAN,TRAIN,READER,SELECT,POLICY,GRADE}.sha256
python -m pytest -q tests/test_rooted*.py
python -m experiments.rooted_train examples
shasum -a256 results/rooted_{before,terms,examples}.csv >ROOTED-EXAMPLES.sha256
python -m experiments.rooted_train fit
shasum -a256 results/rooted_fits.csv >ROOTED-FITS.sha256
python -m experiments.rooted_read val
shasum -a256 results/rooted_val_read.csv >ROOTED-VAL.sha256
python -m experiments.rooted_select
shasum -a256 results/rooted_{val_likelihood,selected}.csv >ROOTED-SELECTION.sha256
for phase in val test
do
  tag=$(echo "$phase" | tr '[:lower:]' '[:upper:]')
  if [ "$phase" = test ]
  then
    python -m experiments.rooted_read test
    shasum -a256 results/rooted_test_read.csv >ROOTED-TEST.sha256
  fi
  python -m experiments.rooted_policy "$phase"
  shasum -a256 results/rooted_"$phase"_lists.csv >"ROOTED-$tag-LISTS.sha256"
  python -m experiments.rooted_grade "$phase"
  shasum -a256 results/rooted_"$phase"_{quality,works,paired,probabilities,likelihood_paired,capacity,value,calibration,bids,price_paired}.csv >"ROOTED-$tag-RESULTS.sha256"
done
```

## EK. Schedule a second reader without losing its passages

[Question](CARRY.md) · [Derivation](THEORY.md#503-necessary-and-sufficient-conditions-for-a-safe-expanding-display) · [Results and price sensitivity](evidence/CARRY.md)

Run on one CPU thread after EJ. Keep the 96 real pair scores and lengths per request in the previous INFLUENCE study. The scheduler reads only the first three prices and their addresses. It gets neither response nor support labels. The grade step recomputes all possible displays and verifies the routes before selecting the transcript of the actual responses. The inspection of development responses in this study preceded finalizing the schedule comparison. Rerunning the numerical tests requires no book data.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
shasum -c CARRY-{PLAN,SOLVER,GRADE,NET}.sha256
python -m pytest -q tests/test_carry*.py
python -m experiments.carry_plan threshold
shasum -a256 results/carry_{thresholds,threshold}.csv >CARRY-THRESHOLD.sha256
python -m experiments.carry_plan test
shasum -a256 results/carry_{compute,policies}.csv >CARRY-ROUTES.sha256
python -m experiments.carry_grade
shasum -a256 results/carry_{costs,works,paired,quality,reviews}.csv >CARRY-RESULTS.sha256
python -m experiments.carry_net
shasum -a256 results/carry_net.csv >CARRY-BREAKS.sha256
```

## EL. Price review and extra words together

[Plan](TARIFF.md) · [Limit](TARIFF-LIMIT.md) · [Derivation](THEORY.md#506-how-to-price-extra-context-at-every-exchange-rate) · [Results](evidence/TARIFF.md)

Continue after EK with the same environment. The native implementation needs a C++17 compiler with signed 128-bit integer arithmetic. The independent set check reconstructs the simple rule from the original observations. It uses neither the saved purchase transcripts nor the native schedule planner. Its integer totals are four times the actual expected counts.

```sh
shasum -c TARIFF-{PLAN,LAW,CODE,CHECK}.sha256
python -m pytest -q tests/test_tariff*.py
python -m experiments.tariff_plan
shasum -a256 results/tariff_routes.csv >TARIFF-ROUTES.sha256
python -m experiments.tariff_grade
shasum -a256 results/tariff_{costs,switches,extremes,paired}.csv >TARIFF-RESULTS.sha256
python -m experiments.tariff_limit
shasum -a256 results/tariff_{independent,limit}.csv >TARIFF-LIMITS.sha256
```


## EM. Separate the type of question from the benefit of review

[Plan](REFERRAL.md) · [Question-order audit](REFERRAL-TIES.md) · [Proof](THEORY.md#510-choosing-which-answer-lists-to-send-back-for-review) · [Results](evidence/REFERRAL.md)

Use the training archives, frozen local scores, membership extension and answer addresses from CY through DA. The local fits and per-request rankings stay in `output/referral` and `tmp/enumerate/referral`. Recreate both even if replaying on another machine. The classifier files include their own run metadata. Compare the hash of the complete rank archive and the final totals as well as model predictions. Check the original seals in a fresh checkout before making new ones in a replication copy. The external model has possible exposure to public validation data.

```sh
shasum -c REFERRAL-{PLAN,PRIORITY,GRADE,TIEPLAN,TIECODE}.sha256
python -m pytest -q tests/test_referral*.py
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m experiments.referral_fit
shasum -a256 results/referral_{fits,choices}.csv >REFERRAL-ORDERS.sha256
python -m experiments.referral_grade
shasum -a256 results/referral_{edits,panels,pairs,{replace,retain}_{limit,summary,curve}}.csv >REFERRAL-REPLAY.sha256
python -m experiments.referral_ties
shasum -a256 results/referral_{boundary,robust,gains,type}.csv >REFERRAL-ROBUST.sha256
```


## EN. Price a second read across a continuum of views

[Plan](REVISION.md) · [Continuous release formula](THEORY.md#513-what-a-second-opinion-is-worth-across-a-continuous-range-of-displays) · [Results and audit](evidence/REVISION.md)

Continue after EM using the same environment and all three local score archives from CY and DA. This experiment excludes the external span specialist. The private numeric menus and models are recreated under `tmp/enumerate/revision` and `output/revision`. Reproduce in a separate checkout after verifying the original seals. The commands intentionally separate local decision making from replay of the extra scores. If a newly fitted model has changed file metadata, compare the pre-grading local archive hash and outcome counts rather than assuming a changed binary equals a changed policy.

```sh
shasum -c REVISION-{PLAN,FIT,FREEZE,GRADE,CHECKPLAN,CHECKCODE}.sha256
python -m pytest -q tests/test_revision_*.py
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m experiments.revision_fit
shasum -a256 results/revision_{fits,folds,targets}.csv >REVISION-NETS.sha256
python -m experiments.revision_freeze local
shasum -a256 results/revision_{local,ranks}.csv >REVISION-LOCAL.sha256
python -m experiments.revision_freeze full
shasum -a256 results/revision_full.csv >REVISION-FULL.sha256
python -m experiments.revision_grade
shasum -a256 results/revision_{calibration,integral,displays,benefit,pairs,association}.csv >REVISION-RESULTS.sha256
python -m experiments.revision_audit
shasum -a256 results/revision_{identity,movements,binary}.csv >REVISION-CHECK.sha256
```


## EO. Count classes and a million exact source positions

[Scaling design](CENSUS-SCALE.md) · [Sharper screen](CENSUS-COMPACT.md) · [Deficient endpoints](CENSUS-DEFECT.md) · [Results and limits](evidence/CENSUS.md)

Use the C++17 environment of DA with 128-bit integer support. The source tools reuse the earlier membership and interval code. The reserve uses the original MiniLM endpoint fits from CY, temperature .75, with no additional training. Labels play no role in the scaling experiment. The large arithmetic cases are synthetic. Each can take several hundred MB of working storage. The new comparison caps a single returned array at four million rows and solves only the indicated small examples in the adverse families.

```sh
shasum -c CENSUS-{PLAN,CORE,SCALE,EXPANSION,COMPACT,DEFECT,FIRST,TRIM}.sha256
python -m pytest -q tests/test_census.py tests/test_census_positions.py tests/test_census_compact.py
python -m experiments.census_scale small
shasum -a256 results/census_small.csv >CENSUS-SHORT.sha256
python -m experiments.census_scale reserve
shasum -a256 results/census_{search,dense,classes}.csv >CENSUS-RESERVE.sha256
python -m experiments.census_scale large
shasum -a256 results/census_large.csv >CENSUS-LARGE.sha256
python -m experiments.census_compact
shasum -a256 results/census_compact_{real,fields,growth}.csv >CENSUS-SAFETY.sha256
```


## EP. Three-depth model and the count gradient

[Design](TALLY.md) · [Optimization](TALLY-LEARN.md) · [Meaning of the gradient](THEORY.md#524-what-the-three-losses-teach)

The input audit needs the RoBERTa files from the original source manifest and the expanded archive from DA. Use the pinned Apple Silicon environment for the neural tests. The first calculation uses the CPU device explicitly. The short check includes an independent enumeration of legal paths, including adjacent answers, over lengths 1 through 8. The long check compares against the positive forward sum in C++.

```sh
shasum -c TALLY-{PLAN,LEARN,IMPLEMENTATION}.sha256
python -m pytest -q tests/test_tally_{data,law,model,optim,io}.py
python -m experiments.tally_inputs
shasum -a256 results/tally_{sizes,windows}.csv >TALLY-SIZES.sha256
python -m experiments.tally_audit
shasum -a256 results/tally_cpu_{short,long}.csv >TALLY-CPU.sha256
```

## EQ. Interpolation certificates and a second hostile field

[Plan](CHORD.md) · [Findings](evidence/CHORD.md)

Use the C++ and reserve prerequisites of EO. The program measures through one million opening and closing positions except on the concave family, which stops at 1,024 and uses exact counts for larger sizes. Only the aggregate comparisons are written.

```sh
shasum -c CHORD-{PLAN,CODE}.sha256
python -m pytest -q tests/test_chord.py
python -m experiments.chord_scale
shasum -a256 results/chord_{real,fields,rules,dense}.csv >CHORD-RESULTS.sha256
```


## ER. The first quotation under a supplied count forecast

[Design](CROWN.md) · [Rounding check](CROWN-PRECISION.md) · [Findings](evidence/CROWN.md)

Run with the prerequisites of EO and EQ. The exact branch accepts nonnegative integer coordinates below $2^{60}$ and uses unsigned 128-bit products. The synthetic and reserve experiments use binary64 log arithmetic. Preserve the observed disagreements for the last two independent checks. The precision experiment assumes the recorded two discrepancies, and a different platform may yield different cases. The final table reports the correction for a proposed singleton, separate from the original price menu.

```sh
shasum -c CROWN-{PLAN,EXACT,SCALE,PRECISION,ARITHMETIC,CORRECTION}.sha256
python -m pytest -q tests/test_crown*.py
python -m experiments.crown_integer
shasum -a256 results/crown_{integers,examples}.csv >CROWN-EXACT-RESULTS.sha256
python -m experiments.crown_scale reserve
shasum -a256 results/crown_real.csv >CROWN-RESERVE.sha256
python -m experiments.crown_scale synthetic
shasum -a256 results/crown_{prices,queries,dense}.csv >CROWN-RESULTS.sha256
python -m experiments.crown_resolve
shasum -a256 results/crown_precision.csv >CROWN-RESOLVED.sha256
python -m experiments.crown_certify
shasum -a256 results/crown_certified.csv >CROWN-CERTIFIED.sha256
```


## ES. Fit the count reader and freeze adaptive depth decisions

[Calibration and comparisons](TALLY-CHOICE.md) · [Reader training](TALLY-LEARN.md) · [Parallel allocation](RUNGS.md) · [Formal results §§531–534](THEORY.md#531-how-much-is-the-right-to-make-another-decision-worth)

Continue after EP. Prerequisites include the earlier MiniLM and SpanQualifier validation decisions for grading. Use an Apple Silicon machine with MLX, Transformers and the pinned model and tokenizer. The initial gradient tests and the untrained model comparison precede optimization. The pilot has separate state. The full fit can take hours. The choices use only the training reserve. Do not copy model checkpoints, private traces or validation answers into the repository. The essential order is to record the depths before scoring either group of answers.

```sh
shasum -c TALLY-{CHOICE,CHOICE-CODE,OBSERVE-CODE,GRADE-CODE}.sha256
shasum -c RUNGS-{PLAN,CODE,GRADE-CODE}.sha256
python -m pytest -q tests/test_tally*.py tests/test_rungs*.py
python -m experiments.tally_audit --gpu
shasum -a256 results/tally_gpu_{short,long}.csv >TALLY-GPU.sha256
python -m experiments.tally_base reference
python -m experiments.tally_base device
shasum -a256 results/tally_base.csv >TALLY-BASE.sha256
python -m experiments.tally_fit --pilot
shasum -a256 results/tally_pilot.csv >TALLY-PILOT.sha256
python -m experiments.tally_fit
shasum -a256 results/tally_fit.csv >TALLY-FIT.sha256
python -m experiments.tally_select
shasum -a256 results/tally_{search,reserve,selection}.csv >TALLY-SELECTED.sha256
python -m experiments.tally_observe
shasum -a256 results/tally_observed.csv >TALLY-OBSERVED.sha256
python -m experiments.tally_display
shasum -a256 results/tally_display.csv >TALLY-DISPLAY.sha256
python -m experiments.rungs_fit
shasum -a256 results/rungs_{model,charges,lock}.csv >RUNGS-LOCK.sha256
python -m experiments.tally_grade
shasum -a256 results/tally_{scores,zoom,effects,public,calibration}.csv >TALLY-RESULTS.sha256
python -m experiments.rungs_grade
shasum -a256 results/rungs_{scores,frontier,limits,views,changes,effects}.csv >RUNGS-RESULTS.sha256
```


## ET. Predicting a link from each end

[Scientific question](RECIPROCAL.md) · [Reader design](RECIPROCAL-FIT.md) · [Comparisons](RECIPROCAL-COMPARE.md) · [Evidence across widths](BREADTH.md)

Use the original whole-book editions, 512-position predictions, subject training outputs and earlier 64-review replies from EJ and the preceding experiments. Use the same compiler and CatBoost environment. One CPU thread suffices. The two conditional fits share their training sample. Predictions and local model files remain in `tmp/reciprocal`. These commands produce local observations, choose numerical strengths and prices on validation, and freeze the test readers before accessing their evidence labels. The last three commands are a separate analysis prompted by the results at the large candidate budget.

```sh
shasum -c RECIPROCAL-{PLAN,FIT,SAMPLE,FIT-CODE,READ,EQUATIONS,COMPARE,SELECTION,DISPLAY-CODE,GRADE-CODE}.sha256
python -m pytest -q tests/test_reciprocal*.py tests/test_breadth.py
python -m experiments.reciprocal_train examples
shasum -a256 results/reciprocal_{examples,filter,terms}.csv >RECIPROCAL-EXAMPLES.sha256
python -m experiments.reciprocal_train fit
shasum -a256 results/reciprocal_fits.csv >RECIPROCAL-TRAINED.sha256
python -m experiments.reciprocal_read pilot
python -m experiments.reciprocal_read val
shasum -a256 results/reciprocal_val_read.csv >RECIPROCAL-VAL-READ.sha256
python -m experiments.reciprocal_read test
shasum -a256 results/reciprocal_test_read.csv >RECIPROCAL-TEST-READ.sha256
python -m experiments.reciprocal_select
shasum -a256 results/reciprocal_{validation,selected}.csv >RECIPROCAL-SELECTED.sha256
python -m experiments.reciprocal_display
shasum -a256 results/reciprocal_{display,precision}.csv >RECIPROCAL-DISPLAY.sha256
python -m experiments.reciprocal_grade
shasum -a256 results/reciprocal_{cohorts,scores,works,effects}.csv >RECIPROCAL-RESULTS.sha256
shasum -c BREADTH-{PLAN,CODE}.sha256
python -m experiments.breadth_grade
shasum -a256 results/breadth_{curves,depths,bounds,bands}.csv >BREADTH-RESULTS.sha256
```

## EU. Sharing a list of candidate passages

The [procedure](EXTENT.md) and [operating points](EXTENT-FIT.md) start from the exact per-book score arrays and saved rankings in ET. The selection step uses training data from the development editions only. The reader checks the Incoming addresses for equality with ET, writes 11 local schedules, and publishes their joint checksum. The last step grades both the old and new rankings. Keep the one-thread environment for the numerical comparisons.

```sh
shasum -c EXTENT-{PLAN,FIT-PLAN,CODE,READ-CODE,GRADE-CODE}.sha256
python -m pytest -q tests/test_extent*.py
python -m experiments.extent_fit
shasum -a256 results/extent_{folds,grid,choices}.csv >EXTENT-FIT.sha256
python -m experiments.extent_read
shasum -a256 results/extent_{bills,proof,display}.csv >EXTENT-READ.sha256
python -m experiments.extent_grade
shasum -a256 results/extent_{curves,levels,costs,effects,limits,mixtures}.csv >EXTENT-RESULTS.sha256
```

## EV. A short record of passage use

Use the [frozen inputs](FLOCK-FIT.md) from the subject study and from ET and EU. The held pair of development editions changes for every fit. The full test reader uses all eight. Precomputed paid and unreviewed scores are checked before producing the new scores. The last command requires the saved schedules from EU and the earlier book orders. It checks all 505 points of the previous schedule and 216 published comparisons.

```sh
shasum -c FLOCK-{PLAN,FIT-CODE,RECORD,COMPARE,SELECT-CODE,READ-CODE,GRADE-CODE}.sha256
python -m pytest -q tests/test_flock*.py
python -m experiments.flock_fit val
shasum -a256 results/flock_{counts,val}.csv >FLOCK-VAL.sha256
python -m experiments.flock_fit test
shasum -a256 results/flock_test.csv >FLOCK-TEST.sha256
python -m experiments.flock_select
shasum -a256 results/flock_{grid,choice}.csv >FLOCK-SELECT.sha256
python -m experiments.flock_read
shasum -a256 results/flock_{display,precision}.csv >FLOCK-READ.sha256
python -m experiments.flock_grade
shasum -a256 results/flock_{views,shelves,levels,effects}.csv >FLOCK-RESULTS.sha256
```

## EW. Inspect all sixteen answers on the same question

[Findings](evidence/CUBE.md) · [Gradient placements](evidence/PROBES.md) · [Interactive experiment](output/Vectorai-Passages.html)

This is the public replay after sections EG and EH. Use the published [score tables](results/cube_test_responses.csv) and [out-of-fold predictions](results/cube_test_forecast.csv). No model, source novel, question text or reference string is required. The extra reversal checks use another enumeration of all twenty-four orders, including and excluding the empty screen. Their 95% resampling intervals over works are exploratory and pointwise. For the check in an actual browser use Python with Playwright and installed Chrome. The independent computation uses Node and NumPy.

```sh
shasum -c CUBE-TEST-{REPLIES,LEARNED,RESULTS}.sha256 PROBES-TEST-RESULTS.sha256 CUBE-PRECISION-TEST.sha256
python -m experiments.cube_reversals
python -S -m reports.cube
python -m reports.cube_check
python -m reports.cube_browser --no-shots
```

The offline tool offers a single-question budget. The main quantitative comparison across each book uses shared allowances and the decision optimizer in EG. A slider setting gives the inclusion probability of an entire marked paragraph. The independent reference uses finite differences at binary endpoints, a polynomial basis and exact discrete moments for left and midpoint quadrature. The browser test checks layout, interaction and network isolation in two color schemes at seven widths.

## EX. Bound changes in answers across views

[Experiment](DAMAGE.md) · [Early stopping](PAUSE.md) · [Results](evidence/DAMAGE.md) · [Timing](evidence/PAUSE.md)

Use the verified earlier Qwen outputs for the three intact prompts and all sixteen masks from the book studies. Only local generation products contain the actual prompts and response strings. In the study environment with NumPy, pandas and PyArrow, run

```sh
shasum -c DAMAGE{,-CODE}.sha256 PAUSE{,-CODE}.sha256
python -m pytest -q tests/test_damage*.py tests/test_pause.py
python -m experiments.damage
python -m experiments.pause
```

Tests of the fraction algorithm and the online rule use synthetic answers and need no model. The replay verifies each private answer against its earlier public digest before using the score. It uses no inference calls. For newly generated answers refresh the earlier grades first and expect new digests. The measured report uses word-overlap F1 and a zero score for abstention. The compact public tables contain no source or generated answers.

## EY. Choose a reply after an expansion

[Comparison](JURY.md) · [Results](evidence/JURY.md) · [Proof](THEORY.md#549-turning-inconsistent-answer-comparisons-into-values)

Use the answer files and whole-book sources from EX. The fit requires the study CatBoost environment on CPU. Execute the following commands in an independent copy. For a fresh replication re-seal changed inputs and every subsequent stage. Episode timings can change the fold ledger even when predictions match.

```sh
shasum -c JURY{,-FIT-CODE,-CHOOSE-CODE,-GRADE-CODE}.sha256
python -m pytest -q tests/test_jury*.py
python -m experiments.jury_inputs
shasum -a256 experiments/jury_inputs.py experiments/damage_inputs.py results/jury_inputs.csv >JURY-INPUTS.sha256
python -m experiments.jury_fit
shasum -a256 results/jury_folds.csv >JURY-FITTED.sha256
python -m experiments.jury_choose
shasum -a256 results/jury_{project,choices}.csv >JURY-OBSERVED.sha256
python -m experiments.jury_grade
shasum -a256 results/jury_{scores,works,errors,effects}.csv >JURY-RESULTS.sha256
```

Tests use synthetic data only. With real replies each held-out book's predictions are checked by digest. The final pass repeats all choices, verifies that the reference-free checks agree with the prior study and recomputes paired effects. Each of the two panels has 19 works. Treat each passage order as repeated data from its own question. Three screening and switching variants and the original book order are descriptive.

## EZ. Pass information across an omitted portion of a source

[Research question](OUTSIDE.md) · [Training and price controls](OUTSIDE-LEARN.md) · [Tests](OUTSIDE-PRICE.md) · [CPU adjustment](OUTSIDE-CPU.md) · [Cache adjustment](OUTSIDE-MEMORY.md)

Use the original SQuAD partitions and all the stored ninth-layer states from C and D, full-length teacher scores from `experiments.distill_source`, fitted locator, trained retrieval prior and the earlier `experiments.value_data tune check` arrays. Require the exact rank files on all inputs. Use independent working copies for a new fit. Keep local model snapshots under `tmp/outside` and report the fingerprints from that run. Avoid overlapping GPU work. Commands below use a shell with brace expansion.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
shasum -c OUTSIDE{,-LEARN,-PRECISION,-FIT-CODE,-MEMORY,-PRICE,-READ-CODE,-PRICE-CODE}.sha256
python -m pytest -q tests/test_outside*.py
python -m experiments.outside_cpu
python -m experiments.outside_audit --cpu
shasum -a256 results/outside_{inputs,audit}_cpu.csv >OUTSIDE-CPU.sha256
python -m experiments.outside_prepare
python -m experiments.outside_audit
shasum -a256 results/outside_{inputs,audit_gpu}.csv >OUTSIDE-GPU.sha256
for model in decay average plain local; do
  python -m experiments.outside_fit "$model" --pilot
done
shasum -a256 results/outside_pilot_{decay,average,plain,local}.csv >OUTSIDE-PILOT.sha256
for model in decay average plain local; do
  name=$(printf '%s' "$model" | tr '[:lower:]' '[:upper:]')
  python -m experiments.outside_limited "$model"
  shasum -a256 results/outside_{fit,choice,selected}_"$model".csv >"OUTSIDE-$name.sha256"
done
for model in original decay average plain local; do
  name=$(printf '%s' "$model" | tr '[:lower:]' '[:upper:]')
  python -m experiments.outside_read "$model"
  shasum -a256 "results/outside_read_$model.csv" >"OUTSIDE-READ-$name.sha256"
done
python -m experiments.outside_price
shasum -a256 results/outside_{prices,effects,scores,signals,grades,groups}.csv >OUTSIDE-PRICES.sha256
```

The first, interrupted training attempt produced no snapshot. Step one was identical to displayed precision on restart. At step 20 with the same seed the loss changed from 3.4521 to 3.4528 and the gradient norm from 12.874 to 12.872. Do not expect bitwise identical accelerator optimization. Within each fit retain and use only that fit's selected checkpoint.

## FA. Start with a complete small reader

[Plan](GRAFT.md) · [Results](evidence/GRAFT.md) · [Cost comparison](THEORY.md#552-a-fixed-comparator-with-unequal-reader-sizes)

Use section ES and the original MiniLM endpoint fits with all fourth-pass reserve and validation arrays. This stage uses the existing predictions. It runs on CPU. Keep the original data split by passage. Use a copy of the experiment directory for a fresh run, as the commands below create the certificates of that run. Native table extensions must be built and CatBoost installed.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
shasum -c GRAFT-{PLAN,FIT-CODE,DISPLAY-CODE,GRADE-CODE}.sha256
python -m pytest -q tests/test_graft*.py
python -m experiments.graft_fit
shasum -a256 results/graft_{models,folds,charges,tilt,lock}.csv >GRAFT-LOCK.sha256
python -m experiments.graft_display
shasum -a256 results/graft_display.csv >GRAFT-DISPLAY.sha256
python -m experiments.graft_grade
shasum -a256 results/graft_{static,scores,frontier,views,expansions,reliability,effects}.csv >GRAFT-RESULTS.sha256
shasum -c GRAFT*.sha256
```

Intermediate score, choice, model and address arrays stay in `tmp/enumerate/graft`. Expect serialized model fingerprints to be run specific. Check that the reloaded models reproduce the sealed purchases before reading the larger validation scores. The last program checks all earlier addresses across prices and independently reconstructs net benefits using the changes in exposure.

## FB. Transfer legal answers across count forecasts

[Design](PUPIL.md) · [Loss and optimizer](PUPIL-LEARN.md) · [Evaluation](PUPIL-TEST.md) · [Divergence](THEORY.md#553-what-to-keep-from-a-teacher-with-many-possible-answers) · [Order of two answers](THEORY.md#556-the-least-relative-entropy-needed-to-reverse-two-answers)

Use ES and the original MiniLM endpoint fits as in FA. Use fresh copies of the receipt files for a replication. The GPU commands use the same MLX environment as ES, and the reference encoder uses PyTorch. The two vocabularies and the original training and reserve splits must be available locally. Run the independent CPU audit first. Each fitting command starts afresh or from its own completed epoch record. Do not select among epochs.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
shasum -c PUPIL-{PLAN,LEARN,TEST,LAW,FIT-CODE,CHOICE-CODE,OBSERVE-CODE,DISPLAY-CODE,GRADE-CODE}.sha256
python -m pytest -q tests/test_pupil*.py
python -m experiments.pupil_audit --cpu
python -m experiments.pupil_base inputs
python -m experiments.pupil_base reference
python -m experiments.pupil_base cpu
shasum -a256 results/pupil_{inputs,cpu_base,cpu_audit}.csv >PUPIL-CPU.sha256
python -m experiments.pupil_audit
python -m experiments.pupil_base gpu
shasum -a256 results/pupil_gpu_{audit,base}.csv >PUPIL-GPU.sha256
python -m experiments.pupil_teacher
shasum -a256 results/pupil_teacher.csv >PUPIL-TEACHER.sha256
for model in hard posterior guard; do
  python -m experiments.pupil_fit "$model" --pilot
done
shasum -a256 results/pupil_pilot_{hard,posterior,guard}.csv >PUPIL-PILOT.sha256
for model in hard posterior guard; do
  name=$(printf '%s' "$model" | tr '[:lower:]' '[:upper:]')
  python -m experiments.pupil_fit "$model"
  shasum -a256 results/pupil_fit_"$model".csv >"PUPIL-FIT-$name.sha256"
  python -m experiments.pupil_select "$model"
  shasum -a256 results/pupil_{sweep,reserve,settings}_"$model".csv >"PUPIL-CHOICE-$name.sha256"
done
for model in hard posterior guard; do
  name=$(printf '%s' "$model" | tr '[:lower:]' '[:upper:]')
  python -m experiments.pupil_observe "$model"
  shasum -a256 results/pupil_observed_"$model".csv >"PUPIL-VALID-$name.sha256"
done
python -m experiments.pupil_display
shasum -a256 results/pupil_{display,views}.csv >PUPIL-DISPLAY.sha256
python -m experiments.pupil_grade
shasum -a256 results/pupil_{scores,zoom,public,effects,cost,fidelity}.csv >PUPIL-RESULTS.sha256
shasum -c PUPIL-*.sha256
```

The CPU price sweep of a finished fit can overlap GPU fitting of another configuration. Keep all fits sequential on one accelerator. Do not open the new validation observations until every set of prices is frozen. The counterfactual views use identical imposed counts. No correct count is given for ordinary answer evaluation. Preserve private teacher records and snapshots under `tmp/enumerate/pupil`.

## FC. Time the three-resolution quotation service

[Measurement design](CLERK.md) · [Accuracy convention](CLERK-CHECK.md)

First complete ES, FA and FB in the current copy, preserving the local model files and their receipts. Use one GPU without overlapping other device work. The initial CPU check can run before FB for the six methods below. For the actual comparison use a fresh process for every timed run, as launched by the runner. The timing files retain all three repetitions.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
shasum -c CLERK-{PLAN,CHECK,CODE,GRADE-CODE}.sha256
python -m pytest -q tests/test_clerk*.py
for mode in small teacher12 teacher8 discount500 signed500 fused; do
  python -m experiments.clerk_read 0 "$mode" --cpu
done
python -m experiments.clerk_run --pilot
shasum -a256 results/clerk_pilot{,_queues}.csv >CLERK-PILOT.sha256
python -m experiments.clerk_run
shasum -a256 results/clerk_time{,_queues}.csv >CLERK-TIME.sha256
python -m experiments.clerk_grade
shasum -a256 results/clerk_{scores,effects,changes,zoom,summary}.csv >CLERK-RESULTS.sha256
shasum -c CLERK-*.sha256
```

Intermediate addresses and routing decisions remain under `tmp/enumerate/clerk`. The service receives words from the request and a policy identifier. Grading compares the measured decisions with the earlier saved observations in a separate process.

## FD. Price a second look after inspecting another source

[Question](RECHECK.md) · [Registered comparisons](RECHECK-TEST.md) · [Conditional value of information](THEORY.md#559-buying-the-first-source-last)

Complete EZ, retaining all original answers in `tmp/checks` and all five short-reader response archives under `tmp/outside`. The numerical policy tests use the CPU and the local allowance extension. The archive loader also imports MLX. The model files in `tmp/recheck` are local training products. Use separate receipts for a replication. The integrity checks in the grade program include the fitted model digests.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
shasum -c OUTSIDE-PRICES.sha256 RECHECK-{PLAN,TEST,CODE,GRADE-CODE}.sha256
python -m pytest -q tests/test_recheck*.py
for model in original decay average plain local; do
  name=$(printf '%s' "$model" | tr '[:lower:]' '[:upper:]')
  python -m experiments.recheck_fit "$model"
  shasum -a256 "results/recheck_fit_$model.csv" >"RECHECK-FIT-$name.sha256"
done
python -m experiments.recheck_grade
shasum -a256 results/recheck_{scores,baseline,selection,effects}.csv >RECHECK-RESULTS.sha256
shasum -c RECHECK-*.sha256
```

The replay enumerates 2,556 designs. The predeclared ten comparisons are the only primary effects. In particular a time measurement from this program includes replays of already computed responses and cannot be reported as a cost of answering requests.

## FE. Measure the complete cost on 30,000 questions

[Success criterion](COURIER.md) · [Earlier timing](evidence/RECOVERY.md#live-requests-on-three-additional-collections) · [New controller](RECHECK.md)

Complete FD. The service also uses the original retrieval models, the archived `recovery-live.json` settings and corresponding decision trees, public SQuAD training release and the same MLX hardware as the earlier measurement. Create fresh receipts in a replication copy. The support tables can be graded without the model weights or requests once the measured results and receipts are present.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
shasum -c COURIER-{PLAN,LIVE-CODE,GRADE-CODE}.sha256
python -m pytest -q tests/test_courier*.py
python -m experiments.courier_live menu
shasum -a256 results/courier_menu.csv >COURIER-MENU.sha256
for job in pilot part1 part2 part3; do
  name=$(printf '%s' "$job" | tr '[:lower:]' '[:upper:]')
  python -m experiments.courier_live "$job"
  shasum -a256 results/courier_"$job"_{blocks,setup,run}.csv >"COURIER-$name.sha256"
done
python -m experiments.courier_grade
shasum -a256 results/courier_{articles,times,scores,effects,decision}.csv >COURIER-RESULTS.sha256
python -m experiments.courier_grade --replay
shasum -c COURIER-*.sha256
```

The replay uses only article totals, block times, setup and design records. The live reader retains addresses under `tmp/courier` for local grading. Run the jobs one by one on an otherwise idle device. The pilot has disjoint warm-up questions from the questions it times. If its validation fails, investigate and repeat the pilot with new code receipts before timing the three panels.

## FF. Decide which generated replies to buy

[Question](SURPLUS.md) · [Test criteria](SURPLUS-PRICE.md) · [Initial restart](SURPLUS-RESTART.md) · [Value of a future observation](THEORY.md#561-a-field-for-the-value-of-the-next-answer)

Complete EY with the corresponding generation and feature archives intact. The following code uses the CPU environment. The two nested scoring passes can proceed independently, each followed by its panel's policy fit. The choice program uses both. Use fresh result receipts for new runs. Labels may enter the training-side examples for every fold but must stay hidden on its test work until the purchasing record is sealed.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
shasum -c SURPLUS-{PLAN,PRICE,NESTED-CODE,FIT-CODE,APPLY-CODE,GRADE-CODE}.sha256
python -m pytest -q tests/test_surplus*.py
for panel in found given; do
  name=$(printf '%s' "$panel" | tr '[:lower:]' '[:upper:]')
  python -m experiments.surplus_scores "$panel"
  shasum -a256 "results/surplus_nested_$panel.csv" >"SURPLUS-NESTED-$name.sha256"
  python -m experiments.surplus_fit "$panel"
  shasum -a256 "results/surplus_fit_$panel.csv" >"SURPLUS-FIT-$name.sha256"
done
python -m experiments.surplus_apply
shasum -a256 results/surplus_decisions.csv >SURPLUS-APPLIED.sha256
python -m experiments.surplus_grade
shasum -a256 results/surplus_{scores,works,mixtures,minimum,effects,final}.csv >SURPLUS-RESULTS.sha256
shasum -c SURPLUS-*.sha256
```

The local `tmp/surplus` directory contains out-of-sample score arrays, model forecasts and all requested screens. Model generation time comes from each original run. Choice times are for local replay and exclude model fitting. The grading script independently checks that the fixed schedules which use all original views reproduce the earlier answer scores and declines.

## FG. Separate stories from requests before writing a language model memory

[Question](FOLIO.md) · [Local derivatives](THEORY.md#564-one-potential-per-internal-attention-head-with-an-exact-external-memory) · [QuALITY release](https://github.com/nyu-mll/quality)

Use the project CPU environment for the mathematical tests and the isolated CPython 3.11 generation environment for the tokenization inventory. In these instructions `$GEN` is the absolute path to the Python executable for `requirements-generation.txt`. The [existing model manifest](../bookfield/data/llm.json) fixes the Qwen weights, vocabulary and chat template under `../bookfield/tmp/qwen`.

```sh
mkdir -p tmp/folio
curl --fail --location --silent --show-error --retry 3 'https://raw.githubusercontent.com/nyu-mll/quality/main/data/v1.0.1/QuALITY.v1.0.1.zip' -o tmp/folio/QuALITY.v1.0.1.zip
echo '58552970c3dc4fe199654579e9f74139becd90fca61ddc2eb0b0d82cbb437341  tmp/folio/QuALITY.v1.0.1.zip' | shasum -a256 -c -
shasum -c FOLIO-{PLAN,INPUT-CODE,LAW}.sha256
python -m pytest -q tests/test_folio_data.py tests/test_folio_law.py
"$GEN" -m experiments.folio_inputs
shasum -c FOLIO-INPUTS.sha256
```

The upstream Git blob is `8337510bd999fde4c9fbcb811363fe9c52dc97ad`. Only the HTML-stripped train and development members are read. Keep all source materials local, including tokens, suffixes and the correspondence of questions to annotation IDs. Leave text out of numerical release files. All 3,552 assembled prompts must match direct full tokenization, including the version with no story. The program refuses to overwrite a different inventory item.

## FH. Validate the attention field across all layers of a small model

[Writer plan](FOLIO-PILOT.md) · [Field fitting](THEORY.md#565-fitting-the-field-of-a-smaller-bank) · [Reader](src/folio_reader.py)

Complete FG. For the independent numerical comparisons install SciPy 1.14.1 alongside the generation environment in `$GEN`. These checks use a synthetic model built from the installed Qwen3 classes. They need no story or question access. Keep the CPU and GPU records separate. Run the GPU part on an otherwise idle device.

```sh
shasum -c FOLIO-{PILOT-PLAN,FIT-CODE,READ-CODE}.sha256
python -m pytest -q tests/test_folio*.py
for dev in cpu gpu; do
  name=$(printf '%s' "$dev" | tr '[:lower:]' '[:upper:]')
  "$GEN" -m experiments.folio_audit "$dev"
  shasum -a256 "results/folio_audit_$dev.csv" >"FOLIO-$name.sha256"
  "$GEN" -m experiments.folio_validate "$dev"
  shasum -a256 "results/folio_validate_$dev.csv" >"FOLIO-READ-$name.sha256"
done
```

The first audit compares a batched single-precision writer against direct double-precision sums, constrained least squares for mass, and tall least squares for values with the same fitted masses. The optimization table gives excess **squared** loss over the constrained reference. The second audit exercises twelve combinations of suffix length and head width in three-layer random networks, including unequal repetition counts and an intentionally wrong position offset. It also checks the saved Qwen chat template. This runs the integration check even if the primary CPU environment lacks MLX-LM and skips its optional test. Neither audit measures answer quality on narratives.

## FI. Exercise the language model on short and complete training examples

[Interface and pilot settings](FOLIO-TRIAL.md) · [Study](FOLIO.md) · [Writing](src/folio_build.py) · [Requests](src/folio_call.py) · [Scoring](src/folio_score.py)

Complete FG and FH, using the generation interpreter throughout this section. The two commands that load the actual model check its files against the frozen manifest. The pilot uses only the first four training articles under the declared ordering and the interface check uses the first of those. Do not mix the short smoke test with complete article measurements. The private store refuses to replace an earlier run at the same path. Replication should start with an unused `tmp/folio/runs` directory. Keep old results separately.

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
shasum -c FOLIO-{SERVICE-CODE,TRIAL-PLAN,TRIAL-CODE,PICK-CODE}.sha256
"$GEN" -m pytest -q tests/test_folio*.py
"$GEN" -m experiments.folio_trial interface
shasum -a256 results/folio_interface{,_run,_cost}.csv >FOLIO-INTERFACE.sha256
"$GEN" -m experiments.folio_trial pilot
shasum -a256 results/folio_pilot_{0,1,2,3}.csv >FOLIO-PILOT.sha256
"$GEN" -m experiments.folio_pick
shasum -a256 results/folio_pilot_{frames,summary,errors,heads}.csv >FOLIO-PICK.sha256
shasum -c FOLIO-*.sha256
```

The call order, exact prefill tokens, number of requests, charges and heads are checked again before aggregation. An entry in `crossover` is the estimated new requests per story needed to recoup extra write time, assuming the measured per-question saving and the same workload mix indefinitely. It is empty if the per-question saving is nonpositive. This is separate from the actual billed total and it has no accuracy requirement. The pilot has few independent stories. It is for procedure selection.

## FJ. Follow the rotary trajectory and test a change of coordinates

[Motivation](ORBIT.md) · [First layer plan](ORBIT-FIRST.md) · [Projection and proof](THEORY.md#569-the-trajectory-of-a-query-at-a-new-position)

Reuse the same local QuALITY inventory and Qwen3 model as in FG. This test uses lazy loading and only the embedding and first attention block in the generation environment. The full model hash is still checked. Leave all material in `tmp/folio` private. Run in `zoom` with the same `$GEN` used in FI.

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
shasum -c ORBIT-{PLAN,LAW,FIT-CODE,FIRST-PLAN,FIRST-CODE}.sha256
"$GEN" -m pytest -q tests/test_orbit_{law,fit,first}.py
"$GEN" -m experiments.orbit_first
shasum -a256 results/orbit_{first,first_pool}.csv >ORBIT-FIRST.sha256
shasum -c ORBIT-*.sha256
```

The authoring and request phases share a model. Raw input tokens, positions, correction vectors and all activations stay local. The saved first-layer rows group all questions for one story by key-value head. A memory's byte count covers all eight groups in that layer. The count `n` includes the sampled suffix positions for all four query heads per group. Entries measuring change from the weighted parent are blank outside the folding experiment. Reducing the error of a head on new queries leaves service time an open question.

## FK. Bound the work left after compressing a prefix

[Workload](FOLIO.md) · [Proof](THEORY.md#573-how-much-work-survives-a-perfect-prefix-reduction) · [Result](evidence/PREFIX.md)

Use the ordinary CPU environment and the aggregate counts from FG. The script reads only the length inventory, its checksum and the verified model configuration.

```sh
shasum -c FOLIO-{INPUTS,LIMIT-CODE}.sha256
python -m pytest -q tests/test_folio_limit.py
python -m experiments.folio_limit
shasum -c FOLIO-LIMIT.sha256
```

## FL. Verify an upper-layer reader that updates only the last few words

[Purpose](SPINE.md) · [Exact case](THEORY.md#574-an-exact-place-to-stop-working-on-earlier-words) · [Regression](THEORY.md#575-fitting-the-unseen-change-from-the-visible-trajectory)

The double-precision tests need only NumPy. Use the same generation environment as in FJ for the checks with real Qwen3 module classes. These create small networks with random weights on the CPU. They never open a real question or article.

```sh
shasum -c SPINE-{PLAN,LAW,STATE-CODE,READ-CODE}.sha256
python -m pytest -q tests/test_spine_law.py
"$GEN" -m pytest -q tests/test_spine_{law,state,read}.py
```

Tests cover the integrated estimator versus a tall least-squares system for every individual step, its equivalent two-state penalty, projections at sampled positions, the exact final-layer shortcut, two choices of absolute positions, stopped states versus an independent full update with matching frozen inputs, masks, compression and corrections. A test of a three-layer random model cannot establish the quality or speed of an approximation in a 36-layer trained reader.

## FM. Verify unequal head budgets and the physical grouped reader

[External comparison](MATCH.md) · [Proof](THEORY.md#576-which-keys-preserve-the-largest-part-of-an-attention-field) · [Grouping tradeoff](evidence/GROUPS.md)

Keep the [authors' Qwen3-4B allocation](https://github.com/adamzweiger/compaction/blob/main/head_budget_optimization/head_budgets/Qwen3-4B/optimized_agnostic.json) local. Its Git blob is `d24d6c4545a83a12f9b9128282311b3ab6c46fb5`. The source and raw download were compared by digest. No public schedule supplies a label for an incoming question. It is still possible that the schedule was tuned on the same corpus. Use the same isolated CPython 3.11 generation environment with SciPy 1.14.1 as in FH.

```sh
mkdir -p tmp/folio
curl --fail --silent --show-error --location --retry 3 'https://raw.githubusercontent.com/adamzweiger/compaction/main/head_budget_optimization/head_budgets/Qwen3-4B/optimized_agnostic.json' -o tmp/folio/optimized_agnostic.json
echo '89cfc50cd9c708759ecb44c0ed7c2db3883fabe48f9e4ccca20c0011adf53762  tmp/folio/optimized_agnostic.json' | shasum -c -a256 -
shasum -c MATCH-{PLAN,LAW,GROUP-CODE,FIT-CODE,PACK-CODE}.sha256 SPINE-SERVICE-CODE.sha256
python -m experiments.match_groups
shasum -c MATCH-GROUPS.sha256
"$GEN" -m pytest -q tests/test_match_{budget,groups,fit,pack}.py tests/test_spine_calls.py
```

The schedule audit requires no book or model. The numerical tests use synthetic inputs and small random model weights. They cover the public method's mass normalization, clamping, power steps, least-squares calculations, zero-weight padding and equivalence under rearrangement. The stored tables report the exact probability-independent array costs and supported vertices of the grouping tradeoff. Wall time is a different measurement.

## FN. Exercise all 43 readers on a common training-only panel

[Pilot](MATCH-TRIAL.md) · [Menu](src/match_menu.py) · [Measurements](src/match_local.py)

**Stop after the interface seal below to reproduce the current study.** The original full pilot command stopped on its first training story when layouts of the same memory exceeded the drift limit. Its grader requires every pair to pass. Retain the two original commands here to reproduce that behavior. Use §GE for diagnosis and for a repeat that preserves every comparison, including the failures.

Use the generation environment and verified inputs from FG and FM. For a new run use a scratch copy of the project. Set aside the existing `results/folio_mixed_*.csv` tables and the `tmp/folio/runs/mixed*` directories in that copy, including the published short inventory. Keep the original receipts and the rest of the verified inputs intact. The first step builds a reduced random network with 36 layers, 32 query heads and eight key-value heads. Use a single local CPU thread. Fit every configuration and check both possible grouping extremes plus the last-layer shortcut. Then clear the device of competing workloads before running the timing trials.

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
shasum -c MATCH-{TRIAL-PLAN,TRIAL-CODE,SERVICE-CODE,LOCAL-CODE}.sha256
"$GEN" -m pytest -q tests/test_match_{writer,local,trial}.py
"$GEN" -m experiments.match_synthetic
shasum -a256 results/folio_mixed_synthetic.csv >MATCH-SYNTHETIC.sha256
"$GEN" -m experiments.match_trial interface
mv -n results/folio_mixed_check_0.csv results/folio_mixed_interface_0.csv
shasum -a256 results/folio_mixed_interface_0.csv results/folio_mixed_check_{parity,cost}.csv >MATCH-INTERFACE.sha256
"$GEN" -m experiments.match_trial pilot
shasum -a256 results/folio_mixed_{0,1,2,3,check_0,check_1,check_2,check_3}.csv >MATCH-PILOT.sha256
```

The short inventory and the full pilot's first parity table originally shared an output filename. The move above keeps them separate. When the repeat first wrote its parity table we restored the short inventory from its sealed local trace and recorded startup time. The restored bytes matched the original SHA-256 `3fae0e9f20abd29cdc82a819dbb09caf940ce773401d537a148bead499d3d609` before updating only its path in the interface manifest. The pilot's first parity table keeps its own filename. Use a fresh results directory when repeating the timing.

Leave the local traces in `tmp/folio/runs/mixed_check` and `tmp/folio/runs/mixed`. The pilot measures both a plain prefix run and an instrumented one that collects sampled states. The latter must produce the same keys and values. Each method pays only for the run it actually needs. Timings and corresponding hashes will vary. Rebuilding in a clean directory avoids overwriting existing evidence.

Before using any question scores, recheck all four runs against the published roster and the parity controls. Summarize the responses in the same environment.

```sh
shasum -c MATCH-{PILOT,PICK-CODE}.sha256
"$GEN" -m pytest -q tests/test_match_score.py
"$GEN" -m experiments.match_pick
shasum -a256 results/folio_mixed_{frames,summary,errors,heads}.csv >MATCH-PICK.sha256
```

## FO. Check a replacement against every outside share

Use the main Python environment including SciPy, SymPy and mpmath. The reference code in [§§579–583](THEORY.md#579-the-best-replacement-when-one-response-must-survive-all-possible-continuations) has no model or data dependency. The programs use exact arithmetic for fixed-rational continuation tests. The linear program uses floating point with independent dual and closed-form checks. In the scale table the dual column `lp_lower` refers to **relative mass error**, before transformation to the error in mixing probabilities.

```sh
shasum -c SEAM-{PLAN,LAW,CHECK,SCALE-CODE}.sha256
python -m pytest -q tests/test_seam_{law,scale}.py
python -m experiments.seam_scale
shasum -a256 results/seam_{scale,continuation}.csv >SEAM-SCALE.sha256
```

Keep the rows marked `numeric` separate from those marked `analytic`. Only the former create the probability matrix, solve the linear program and construct the synthetic replacement keys and values. The large examples use formulas alone.

## FP. Change how first-layer values compete with the incoming request

Use the Qwen and QuALITY assets from §FG and the separate generation environment. Check the first-layer controls from §FJ. A GPU run needs sole use of the experimental device. The result on an independent CPU run can differ slightly.

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
shasum -c {SEAM,ORBIT,FOLIO}*.sha256
"$GEN" -m pytest -q tests/test_seam_first.py
"$GEN" -m experiments.seam_first gpu
shasum -a256 results/seam_{first,first_pool}.csv >SEAM-FIRST.sha256
```

The anonymous score table contains total squared errors per head and story. The pooled table divides by the appropriate full norms before taking square roots for actual responses. The `integrated` column is a mean squared loss for hypothetical continuations. All seven fits share one set of keys per story. The reference method's own controls use a fresh projection of those keys.

## FQ. Check the rotary implementation on the serving device

[Reason for the correction](evidence/ANGLES.md) · [Plan](ORBIT-DEVICE.md) · [Corrected results](evidence/ORBIT.md)

Complete §FJ for the historical CPU control and §FP for the shared GPU control. Use the same frozen Qwen model and the separate generation environment on an Apple GPU. The CPU and GPU precision measurements below are specific to MLX 0.27.1 on this machine. A newer implementation can legitimately produce different errors.

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
shasum -c ORBIT-{DEVICE-PLAN,DEVICE-CODE,ANGLE-CODE,FIRST}.sha256 SEAM-FIRST.sha256
"$GEN" -m experiments.orbit_device
shasum -a256 results/orbit_{gpu,gpu_pool,devices}.csv >ORBIT-GPU.sha256
"$GEN" -m experiments.orbit_angles
shasum -a256 results/orbit_angles.csv >ORBIT-ANGLES.sha256
```

Use `orbit_gpu_pool.csv` when interpreting the first-layer comparisons. The earlier CPU results from §FJ are retained for audit only. Comparing with the direct trigonometric formula uses the same unrotated input on both devices.

## FR. Share the work across repeated names

[Scientific question](RELAY.md) · [Test plan](RELAY-CHECK.md) · [Derivation](THEORY.md#586-all-distinct-names-in-quadratic-time-including-normalized-overlaps)

Use the main Python environment with pybind11 and a C++17 compiler. The dense test is synthetic. The selective replay also requires the TALLY and PUPIL validation observations, earlier training receipts and reserve-chosen settings. It uses no validation labels. Warm up the native extensions before collecting measurements and give the process sole use of the experimental hardware.

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
shasum -c RELAY-{PLAN,CHECK,CODE,MEASURE}.sha256
python -m pytest -q tests/test_relay*.py tests/test_census.py
python -m experiments.relay_decide dense
shasum -a256 results/relay_dense.csv >RELAY-DENSE.sha256
python -m experiments.relay_decide selective
shasum -a256 results/relay_select.csv >RELAY-SELECTIVE.sha256
```

In the dense table, `steps` counts the number of word visits that direct scans would require. There is no measured old run beyond 512 words. In the selective table, `steps` refers only to the visited names for that individual method, before its additional check on the sum of occurrence weights. In both tables `scans` counts actual direct repeated scans in words. The range transformations are measured separately in `lookups`. The fixed-forecast tables cannot serve a different count forecast. To change it, run the universal calculation or recompile.

## FS. Observe and predict the final four scores

[Question](VELOCITY.md) · [Data collection](VELOCITY-TRAIN.md) · [Algebra](THEORY.md#588-a-trajectory-fit-can-collapse-to-one-direct-prediction) · [Whole-story error allowance](THEORY.md#589-charge-the-held-out-story-for-actual-early-exits)

Use the main environment for the analytical checks. Use the separate Qwen environment and assets of §FG for all forward passes. The CPU unit tests use random short networks. The training collection uses the physical model on the serving GPU.

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
shasum -c VELOCITY-{PLAN,LAW,TRAIN-PLAN,TRAIN-CODE}.sha256
python -m pytest -q tests/test_velocity_{law,risk}.py
"$GEN" -m pytest -q tests/test_velocity_trace.py
"$GEN" -m experiments.velocity_train
shasum -a256 results/folio_velocity_{warm,train}.csv >VELOCITY-TRAIN.sha256
```

An optional `--until 4` stops after the first four training stories. The full command resumes by verifying each complete earlier record before saving new ones. The archive is local at `tmp/folio/velocity/`. The numerical receipts give the error between the small projection and the original readout, plus a separate first-request check of the full immutable reader. The trace time includes the cost of collecting the additional states and readouts. It cannot be used as the latency of a full or early answer.

## FT. Calibrate less than one whole story of early answers

[Readout and risk rules](VELOCITY-RULES.md) · [Cost of a single queued decision](THEORY.md#591-an-optimal-single-depth-allocation-after-observing-confidence)

Use the main Python environment after §FS. Everything here uses private training trajectories. The selected coefficients and risk scores remain private. All reported measurements describe fitting, tuning or calibration. Do not select any thresholds from a validation run.

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
shasum -c VELOCITY-{RULES,LAW,TRAIN,FIT-CODE}.sha256
python -m pytest -q tests/test_velocity_{law,risk,fit,select}.py
python -m experiments.velocity_select
shasum -a256 results/velocity_{choices,fit,profiles,reserve}.csv >VELOCITY-FIT.sha256
```

The local file `tmp/folio/velocity/readouts.npz` is checked against the fit receipt. The reserve table shows how the confidence cutoff would change for a hypothetical queue of 100 questions. Its last two fields use the actual calibration story sizes, query lengths and earliest stop to bound the maximum possible exits and minimum possible work with a perfect selector. The same bound appears once per method and illustrative cutoff. An infinite threshold means the stated number of early answers is infeasible.

## FU. Compare to the fastest eligible reader at every shared reading price

[Moving benchmark](UNION.md) · [Endpoint argument](THEORY.md#592-how-much-can-adaptive-choice-gain-if-the-competitor-can-also-change)

The public certificate uses integer costs and anonymous differences summed over each of 237 blocks. Only the standard library is needed for the independent check. Run the first group after the results are published.

```sh
shasum -c UNION-RESULTS.sha256
python -S -m src.union_bound output/union-frontier.json.gz
```

The local reconstruction also needs the three earlier private response files and the three private files in `tmp/courier`. First reproduce the original 33-service frontier and the 14 new timings and grades. Preserve the matching result seals. Rebuilding the measured inputs on another device changes the timing coefficients.

```sh
shasum -c UNION-PLAN.sha256
shasum -c UNION-CODE.sha256
python -m pytest -q tests/test_union_bound.py tests/test_menu_bound.py
python -um experiments.union_test
```

The program checks order, strata and earlier integer scores against the old certificate. It regrades each new answer from its source coordinates and recenters both menus on the same reference. The checker reconstructs each intersection of the cheapest eligible lines. It rejects missing knots, altered comparisons and a gap between the feasible bill and the price lower bound. The reported sensitivity also grants the challenger zero measured decision and prediction time. Earlier timers include `time_preselect` and `time_focus` in that discount. The competitor always pays its normal non-reading fees.

## FV. Test the causal mask on continued prompts

[Scope](TRIANGLE.md) · [Address calculation](THEORY.md#595-counting-exposed-rows-for-the-pinned-shortcut) · [Checks](evidence/TRIANGLE.md)

Use the generation interpreter with the pinned versions for the device test. The first command with `--prior` restores the old implicit rule only inside the synthetic comparison. The normal reader always uses the corrected implementation. The saved hardware-specific measurements need not reproduce on another system.

```sh
shasum -c TRIANGLE-{PLAN,CODE}.sha256
"$GEN" -m experiments.folio_triangle --prior
"$GEN" -m experiments.folio_validate gpu
python -m pytest -q tests/test_triangle.py
python -S -m experiments.triangle_cases
"$GEN" -m experiments.triangle_grid cpu
"$GEN" -m experiments.triangle_grid gpu
```

The historical scan needs the original private prompt inputs and saved replies under `tmp/turns` and `tmp/gen_*`, plus the 96 selected account identifiers. The first six tests can use the published numerical table alone. The program validates the stored prompt digests for the later studies. It reconstructs each cache trim and counts possible exposure. The larger GPU test samples authentic final-call shapes from the same inventory and uses numerical marker vectors. Keep the saved pilot data separate from the main test.

## FW. Replay possible cache errors from the same prompt

[Retrospective protocol](TRIANGLE-REPLAY.md) · [Paired histories](src/triangle_branch.py)

Complete FV and preserve the original answers locally. For a fresh replication, save the two denser grid tables with hashes before proceeding. The paired test takes the first affected chain from each study including pilots. A saved chain is reusable only with matching prompts, limits and previous outputs.

```sh
for dev in cpu gpu; do
  name=$(printf '%s' "$dev" | tr '[:lower:]' '[:upper:]')
  shasum -a256 "results/triangle_grid_$dev.csv" >"TRIANGLE-GRID-$name.sha256"
done
shasum -c TRIANGLE-REPLAY-{PLAN,CODE}.sha256
"$GEN" -m pytest -q tests/test_triangle_{branch,replay}.py
"$GEN" -um experiments.triangle_replay pilot
"$GEN" -um experiments.triangle_replay all
```

The replay writes only to `tmp/triangle` and summary tables. It leaves earlier answers alone. The code counts each potentially exposed row and verifies its realized call against the predicted shape. On the corrected branch it supplies a mask only for a call where the original shortcut would have exposed a row. This isolates the diagnosed intervention. For the primary whole-story reader, the more conservative correction applies throughout cached multi-position calls. Record timings for the replay as diagnostic costs. The two branches share some work, so neither aggregate duration is an independently timed service.

## FX. Check whether the corrected words affect the conclusions

Use the original Python environment in `zoom` with the same local checkpoints used for the earlier cosine and entailment tests. [Scoring protocol](TRIANGLE-SCORE.md). Keep the original result tables intact. Seal both files from §FW as `TRIANGLE-REPLAY-PILOT.sha256` and `TRIANGLE-REPLAY-ALL.sha256` respectively after the new generation runs. The first two modes of the scoring script leave the results directory unchanged.

```sh
shasum -c TRIANGLE-SCORE-{PLAN,CODE}.sha256
python -m pytest -q tests/test_triangle_effect.py
python -um experiments.triangle_grade archive
python -um experiments.triangle_grade pilot
shasum -c TRIANGLE-REPLAY-ALL.sha256
python -um experiments.triangle_grade all
```

The archive control checks 576 paper answers, 192 account summaries and 3,848 novel answers including controls. It reconstructs the adjusted limits for the three primary comparisons on the second novel panel. The paired replay only replaces possibly affected calls. The pilot also tests the semantic models on changed answers. In the complete run, `triangle_effects` gives the score of each method, `triangle_ratios` the number and year totals, `triangle_contrasts` the paired novel comparisons, `triangle_papers` the earlier academic comparisons, and `triangle_cache` the check against uncached generation. The branch labeled `control` includes independently regraded changed cases. Other entries retain archived model diagnostics. `peak_drift` includes the largest item difference between the archived and reproduced score. A positive change in abstention, answer length or contradiction should not be interpreted as a quality gain.

Use 20,000 paired resamples for the effect of the correction, seed 267079, with a title or a source document as a unit. The one-title pilot has no interval. For the original contrasts use the previous title resamples for the concise instruction study (10,000, seed 5531), the progressive meaning study (5,000, seed 4617) and the paper resamples (5,000, seed 182). Adjusted limits only govern the three main F1 comparisons at the longest view on the second novel panel. Other limits are descriptive.

## FY. Repeat the timed quotation service with the stronger screen

Complete §FC and §FR in this checkout, keeping the earlier local per-question receipts. Review the [plan](RELAY-SERVICE.md) and [isolated time comparison](evidence/RELAY.md). Return to the usual Python environment of §FC. On the timed runs keep the GPU free of other requests.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
shasum -c RELAY-SERVICE-{PLAN,CODE}.sha256
python -m pytest -q tests/test_relay_service.py
for mode in small teacher12 teacher8 posterior12 guard6 discount500 signed500 fused; do
  python -um experiments.relay_worker 0 "$mode" --cpu
done
python -um experiments.relay_live --pilot
shasum -a256 results/relay_live_pilot{,_queues}.csv >RELAY-SERVICE-PILOT.sha256
python -um experiments.relay_live
shasum -a256 results/relay_live_time{,_queues}.csv >RELAY-SERVICE-TIME.sha256
python -um experiments.relay_verify
shasum -a256 results/relay_live_{scores,effects,changes,zoom,summary}.csv >RELAY-SERVICE-RESULTS.sha256
```

Each new single-policy process installs the two variants of the decision calculation for its own lifetime. The reference checks keep their original decision code. The worker stores all new addresses separately in `tmp/enumerate/relay-live`. The verifier checks the original and new receipt hashes, reconstructs the operations and payments and compares each answer to its counterpart at the same repetition. This method requires the saved local inputs and the original weights.

## FZ. Decide whether to verify before another request arrives

Prepare the immutable MRQA replies, the feedback models and the earlier survey controls in §BK. Use the original local copies with the same branches, floating-point replies and ranking. Read [the stream protocol](SENTRY-STREAM.md).

```sh
shasum -c SENTRY-{PLAN,CORE,CHECK,STREAM-PLAN,STREAM-CODE}.sha256
python -m pytest -q tests/test_sentry*.py
python -um experiments.sentry_stream --check
python -um experiments.sentry_stream
shasum -a256 results/sentry_{stream,rates,check}.csv >SENTRY-STREAM.sha256
```

The check exercises RACE and writes no result tables. The main run uses all eight deployment streams in order. `sentry_rates` separates each check schedule's planning value from its assigned status. `sentry_check` gives one replay using only the purchased replies on the realized path. Its plan cost includes all control optimizations. `sentry_stream` has one row per deployment and method. Work, tokens, grades, forecast savings and expected losses are **totals** in all new columns. Divide by the request count or appropriate subgroup size. Columns beginning with `survey_` are the earlier means or probabilities. For example, `late_win_n` counts questions whose complete winner was not reached by the fourth check in that method's order, while `late_n` uses a marked location in the original retrieval. The script runs only on existing scores.

The seed sets a separate draw for every request in the replay. Independent private randomness is necessary in a real deployment. For tiny cases the tests enumerate every outcome, including policies that visit several thresholds, and compare the propagated probabilities and paired costs to direct summation. The exact integer certificate does not depend on these numerical recurrences or on the fitted thresholds.

## GA. Protect a group that becomes visible only after a full read

Complete §FZ, then use the same local transcripts for the [hidden group study](SHIELD.md). The native module needs a C++17 compiler and the pybind11 installation from the earlier work.

```sh
shasum -c SHIELD-{PLAN,CODE}.sha256
python -m pytest -q tests/test_shield.py
python -um experiments.shield_stream --check
python -um experiments.shield_stream
shasum -a256 results/shield_{stream,draw,rates}.csv >SHIELD-STREAM.sha256
```

The check exercises RACE. The main rule is `warm_5_2`. The fixed-path calculation in `shield_stream` gives totals over requests, averaged over fresh coins. `shield_draw` uses one draw per request with the seed in the table. The realized columns `over`, `late_over` and `prefix_over` report excess counts above the overall final, late final and maximum late prefix allowances. The original and tight rules have only the overall promise. The known-population rule does not protect earlier prefixes. `shield_rates` gives the rational argument of the exponential and the verified dyadic rates. The tests compare the native propagation to independent enumeration on small inputs.

## GB. Resume checked early answers after further evidence

Complete §GA and keep its controls. Use the same environment and reader replies. The [plan](RESUME.md) covers the time-uniform group check and confidence restrictions.

```sh
shasum -c RESUME-{PLAN,CODE}.sha256
python -m pytest -q tests/test_resume.py
python -um experiments.resume_stream --check
python -um experiments.resume_stream
shasum -a256 results/resume_{stream,draw,rates,floors}.csv >RESUME-STREAM.sha256
```

Read `base_5_4_2` with `floor=none` for the main method. `warm` uses the two-discovery check from §GA. Its unmodified entries must agree with the corresponding expected and realized scores. The training table has one row for each of the additional confidence restrictions. Its cutoff is a lower bound on confidence, and its limit is on the number of incorrect offers to the late training group. In the rates table the limit is instead the greatest number of prior detections at which an offer is still allowed. Negative one requires a completed answer even with no detections. In `resume_stream`, `reopened` counts transitions from paused to eligible. For the constant control, include the first transition to eligibility. The primary method is already eligible at the start.

## GC. Bound any prefix reader with an unrestricted hidden last score

Use the same replies and measured costs as §GB. Read the [assumptions](CURTAIN.md). No training is required beyond reconstruction of the earlier arrival-order proposals.

```sh
shasum -c CURTAIN-{PLAN,CODE}.sha256
python -m pytest -q tests/test_curtain.py
python -um experiments.curtain_stream --check
python -um experiments.curtain_stream
shasum -a256 results/curtain_{stream,prices,check}.csv >CURTAIN-STREAM.sha256
```

The `exact` column of `curtain_stream` is a rational lower bound on **total** paid reads. Numerator and denominator are hexadecimal. In Python use `Fraction(*[int(t, 16) for t in s.split("/")])`. The `mean` field is this value per request. `free` assumes at least one inspection. `menu` assumes at least the first offer across all original stages. `curtain_prices` gives the bounds on early savings at each weight and both error costs. `curtain_check` compares the applicable bounds against the fixed-trajectory expected costs. Its gap is the measured mean less the restricted lower bound. The advance-information control is outside the proof.

## GD. Resolve a close interval and restore the legal summary controls

Complete §FX. Keep the 19 titles, all original questions and the original evaluation software. The [sensitivity plan](PERCENTILE.md) checks the finite simulation against the full distribution. The account comparisons need the corresponding saved `tmp/accounts/accounts_generation.npz` from the original run.

```sh
shasum -c PERCENTILE-{PLAN,CODE}.sha256 TRIANGLE-ACCOUNTS-CODE.sha256
python -m pytest -q tests/test_percentile.py
python -um experiments.percentile --check
python -um experiments.percentile
shasum -a256 results/percentile_{checks,groups}.csv >PERCENTILE-RESULTS.sha256
python -um experiments.triangle_accounts
shasum -a256 results/triangle_{accounts,account_pairs}.csv >TRIANGLE-ACCOUNTS.sha256
```

Each row of `percentile_checks` gives one grid and one contrast. A quantile labelled `q1` is at 1/120 and `q119` at 119/120. The `lo` and `hi` suffixes give the rounding bounds on that quantile. Dividing the two integer counts of nonpositive effects by `draws` bounds the probability for an independent resample. `finite_lo` and `finite_hi` bound the probability that a simulation of 10,000 resamples reports a positive adjusted lower limit. Preserve the integer columns when importing the CSV. These probabilities are unrelated to the chance of success on a new title.

The account script uses the same 3,000 whole-case resamples, seed 9071, and verifies all 418 archived contrasts and their uncertainty limits. Read the `revised` rows for the correction. The two cases called `paired` and `all` agree on point estimates here because all 96 examples have both reference levels. Their separate simulation draws can give slightly different limits. Use `paired` for comparison with the original 96-case table.

## GE. Separate a change of memory from a change of arithmetic

Follow §FN through the engineering interface. Use the same generation environment. The [diagnostic plan](MATCH-DRIFT.md) retains the three pairs returned by the first attempt as `results/folio_drift_first.csv`. The original command stops at the first discrepancy above 0.5. We did not retain the 774 individual decisions or use them to change a compression fit.

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
shasum -c MATCH-{INTERFACE,DRIFT-PLAN,DRIFT-CODE,REPEAT-CODE,PICK-CODE}.sha256
"$GEN" -m pytest -q tests/test_match*.py
"$GEN" -um experiments.match_drift
shasum -a256 results/folio_drift_{values,orders,layers}.csv >MATCH-DRIFT.sha256
```

Read `back` as prefix before suffix, `front` as suffix before prefix. Both use a causal suffix. The 32-bit version upcasts the same rounded operands and rounds the attended value to the model's hidden precision before projecting it. In `drift_orders`, `group` compares with the default grouping of that same reader. The alternative `precision_order` compares with the original 16-bit layout at the same grouping. The maximum in `drift_layers` uses all output coordinates for the comparison across groups, and at most twelve positions per head for the direct float64 check. Reuse no grading information during diagnosis.

After investigating the failure, the new recorder preserves each complete pilot file before the numerical review. It checks the original guard up to and including its first failure and reports each pair separately. It still stops on a failed native versus immutable comparison. Use the original first four training stories, all 43 readers and all 66 questions in the same order. No selection among grouping variants is allowed. Confirm the diagnostics before running the grader.

```sh
"$GEN" -um experiments.match_repeat pilot
shasum -a256 results/folio_mixed_{0,1,2,3,check_0,check_1,check_2,check_3}.csv >MATCH-PILOT.sha256
"$GEN" -um experiments.match_repeat grade
shasum -a256 results/folio_mixed_{frames,summary,errors,heads}.csv >MATCH-PICK.sha256
```

The repeat accepts `--resume N` at a completed story boundary with `N` in 1 through 3. It first rechecks every earlier trace. Repeating the shortened warmup and reloading the model could affect later timings. Disclose any restart.

## GF. Choose shared prefill blocks for the four-view sessions

Use the generation environment in §FG and the original six generation waves in §FX. Load the tokenizer locally. The accounting run does not execute the language model. It rebuilds 2,736 prompts, checks every length, and computes all the plans in [the specification](STABLE.md). The reference generation files remain private.

```sh
shasum -c STABLE-{PLAN,CODE,LIVE-PLAN}.sha256 TRIANGLE-REPLAY-CODE.sha256
"$GEN" -m pytest -q tests/test_stable.py
"$GEN" -um experiments.stable_charge
shasum -a256 results/stable_{costs,uniform}.csv >STABLE-COST.sha256
```

In `stable_costs` use `cap=512`, `grid=16`, `fee=64` and `pair=0` for the main plan. The `fixed` columns use the full cap as a fixed width. The `grid_best` columns let that control choose its best grid for each session. The `uniform_width` and `uniform_cost` columns keep a single width across a panel. Look up its corresponding token and call counts in `stable_uniform`. Each of the two second-panel roles covers the same questions in a different style. The `unsafe_implicit` column reports positions across planned blocks that would be exposed under the old implicit rule. It has no bearing on the explicit mask's correctness.

## GG. Reproduce the remaining difference and time a fixed prefill schedule

Complete §GF. Use the same Apple Silicon generation environment that produced the original sessions. The [diagnostic dispatch repair](STABLE-CASE-REPAIR.md) preserves the specified cuts when they differ from the generator's default. The diagnostic checks the pinned model and requires the original row's archived responses to reproduce. See [the intervention list](STABLE-LIVE.md). Each stored output buffer is compared through an integer view of the same width. Only the valid prompt keys and values count. The first score vector covers the entire vocabulary. The token comparison includes a stop token when present and counts the final callback at the length limit only once.

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
shasum -c STABLE-{PLAN,CODE,LIVE-PLAN,CASE-CODE,LIVE-CODE}.sha256
"$GEN" -m pytest -q tests/test_stable*.py
"$GEN" -um experiments.stable_case
shasum -a256 results/stable_case{,_shapes,_layers}.csv >STABLE-CASE.sha256
"$GEN" -um experiments.stable_live
shasum -a256 results/stable_live_{sessions,timing,summary}.csv >STABLE-LIVE.sha256
```

Read `case` as the third prompt, once per intervention with the stated comparison. A blank margin means identical answer tokens. A zero margin is a tie. The number of initial identical choices is `common`. The basis check on the actual shapes is separate from the model run.

The second experiment draws from 18 other sessions. The ordered roster of chain names and method orders, passed to `experiments.stable_live.digest` as pairs, has SHA-256 `b44290814adc16ba9a0ae94d7d5824d751a556b684a29819858c2c578f984e1a`. Every method sees 91,159 pretokenized positions before reuse. The four-view total includes planning once per session, reported on the first request. The `first` and `seconds` fields of the summary include this cost. The individual timing rows give the planner cost separately. `changed` compares generated token IDs under the same plan, `words` compares final text and `fresh_new` and `reuse_new` compare generated IDs against the existing fresh reader. Speed ratios take each named comparison's reused time divided by the current method's reused time.

The clock stops before transferring arrays for exact comparison. Cache trims, block dispatch, masking and sampling are timed. Loading, tokenization and score auditing are outside this clock. The diagnostic and service use different processes. After an interruption `--resume N` restarts the live run after N complete sessions and verifies previous receipts in `tmp/stable/live`. Report restarts and rerun for a clean clock.

## GH. Test the gradient equation and the one-step redistribution

Use [the predeclared synthetic cases](BARY-CHECK.md) with the §GG Python 3.11 MLX environment. The independent double-precision tests also run in the ordinary environment. No training or evaluation data are used.

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
shasum -c BARY-{PLAN,CHECK-CODE}.sha256
python -m pytest -q tests/test_bary_law.py
"$GEN" -m pytest -q tests/test_bary_fit.py
"$GEN" -um experiments.bary_check
shasum -a256 results/bary_{integration,precision}.csv >BARY-NUMBERS.sha256
```

In `integration` zero steps denotes the eigendecomposition at time one. All other rows are unconstrained explicit steps whose durations sum to one. In `precision` the steps have unit length and include projection, as described in [§625](THEORY.md#625-refinement-within-the-original-coordinate-ranges). Each CSV row summarizes 64 heads. Each maximum uses the same denominator as its corresponding mean. The per-head direct discrepancy takes a maximum over coordinates after dividing by one plus the absolute value of the dense reference. The other relative errors use the metrics of §§623–624.

## GI. Compare value fits at unchanged story positions

Complete §§FM and GH, including the reference allocation check and local input records. See [the training pilot](BARY-TRIAL.md). Use a clean study directory for a fresh clock. The reader freezes its inventory before obtaining the suffixes. The shortened check is in the pilot process. It saves only its grouping comparisons.

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
shasum -c BARY-{PLAN,CHECK-CODE,NUMBERS,TRIAL-PLAN,TRIAL-CODE}.sha256
"$GEN" -m pytest -q tests/test_bary_{fit,trial}.py
"$GEN" -um experiments.bary_trial pilot
shasum -a256 results/folio_bounded_{warm,{0..3},parity_{0..3}}.csv >BARY-PILOT.sha256
"$GEN" -um experiments.bary_trial grade
shasum -a256 results/folio_bounded_{frames,summary,errors,heads,bounds}.csv >BARY-PICK.sha256
```

The regular pilot is 31 readers by 66 questions. An interrupted writer can continue with `pilot --resume N` after N complete story receipts. Save the additional warm parity file and disclose the restart. The underlying per-request scores are in `tmp/folio/runs/bounded`. Verify them through the individual SHA-256 receipts before any grading. The audit operates on the original stored arrays after timing, without re-fitting. The `low` and `high` columns are log masses. The `outside` count excludes the unchanged first and last positions. The three front layouts of each fitted comparison differ only by grouping. The `back` row changes physical order as well.

## GJ. Retain the totals at every step

Use §GH first. The [follow-up](BARY-REFINE.md) uses 192 additional random heads, with one independent test matrix per head generated from the group seed plus one million. The double-precision iteration is implemented in NumPy. The MLX dependency is for the shared synthetic generator.

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
shasum -c BARY-{CHECK-CODE,REFINE-PLAN,REFINE-CODE}.sha256
python -m pytest -q tests/test_bary_refine.py
"$GEN" -um experiments.bary_refine
shasum -a256 results/bary_refine{,_cases}.csv >BARY-REFINE.sha256
```

The rows with `width=0` summarize the three individual score spreads. In the aggregate file `fraction` is the mean calibration loss ratio and `pooled_rms` is the square root of the total test error per valid query after averaging over message channels. Count `nonpositive` queries separately. The `invalid_mass` column counts illegal coefficient masses even when the new query happened to produce a positive denominator.

## GK. Isolate numerical changes in short blocks and test online reuse

Complete §§GF and GG. The [short-block diagnostic](STABLE-TAIL.md) uses the pinned Apple M1 Pro environment and the same archived prompt. Its CPU tests use small quantized and unquantized synthetic networks. The [online rules](STABLE-ONLINE.md) use the two most recent token sequences, and their planning time is charged to each request.

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
shasum -c STABLE-{TAIL-PLAN,TAIL-CODE,ONLINE-PLAN,ONLINE-COST-CODE,ONLINE-CODE}.sha256
python -m pytest -q tests/test_stable_{tail,online_cost}.py
"$GEN" -m pytest -q tests/test_stable_{switch,online}.py
python -um experiments.stable_online_cost
shasum -a256 results/stable_online_{cost,risk}.csv >STABLE-ONLINE-COST.sha256
"$GEN" -um experiments.stable_tail
shasum -a256 results/stable_tail{,_layers,_projection}.csv >STABLE-TAIL.sha256
"$GEN" -um experiments.stable_online
shasum -a256 results/stable_online_{sessions,timing,summary}.csv >STABLE-ONLINE.sha256
```

The CPU replay can be run before the timing phase of §GG. The diagnostic fields ending in `before_six` count coordinate mismatches strictly before the prompt's last six positions. The `shared` flag means the first 1,478 positions were checked bitwise for equality against both reference prompts and a private copy was available for each intervention. The `original` and `rearranged` rows reproduce the reference cases. Compare every `size` and `swap` row with each of these. In the numerical check on synthetic CPU models, changing the number of rows can change the RMS normalization bits even for identical embeddings. The tests verify those counts independently and compare the numerical values as well.

The online timing test compares every method directly with the original fresh schedule. The primary roster has 72 requests in each of four methods. The order seed is 325613. After interruption, use `--resume N` for N fully preserved sessions in `tmp/stable/online`. Compare the summary times within this run. The `planner` time already contributes to both first-output and full times in the summary table and is separate in the per-request rows.

## GL. Calibrate for one-row decisions and test a real early exit

Complete the training and selection steps in [the earlier sections](#fs-observe-and-predict-the-final-four-scores) for [the trajectory model](VELOCITY-RULES.md). Use the same CPU libraries and thread limits for calibration and serving. This [order-sensitive extension](VELOCITY-LIVE.md) needs both original and new accounts.

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
shasum -c VELOCITY-{TRAIN,FIT,LIVE-PLAN,LIVE-CODE}.sha256
"$GEN" -m pytest -q tests/test_velocity*.py
"$GEN" -um experiments.velocity_one
shasum -a256 results/velocity_{service,row_check,thresholds}.csv >VELOCITY-ONE.sha256
"$GEN" -um experiments.velocity_check
shasum -a256 results/velocity_{on_device,on_tile}.csv >VELOCITY-CHECK.sha256
```

Keep the archive `tmp/folio/velocity/per_request.npz` private. The service table records its checksum and setup time. For each readout and risk, `any` charges for every request with a possible wrong answer at that score or above, `first` uses all first-crossing answers at a common cutoff and `prefix` also limits the count. The latter two maximize over all higher cutoffs and respect the actual question order. An infinite threshold rules out the requested count. Compare the original and new accounts' counts and thresholds at the same risk. The on-device pilot verifies the first training story with both immediate service and an independent inspection of all proposals. Time on this one training example establishes no speed claim.

## GM. Thirty-two live readers on all 86 development stories

Complete the MLX setup of §FG, the prefix, reference allocation and bounded writer dependencies through §GI, and the forecast training and serving checks of §§FS, FT and GL. The [full comparison](HORIZON.md) uses the original study's story and question boundary. Read [the analysis plan](HORIZON-GRADE.md) before the main run. All calls use the Qwen environment. Tests use synthetic inputs and the CPU. The evaluation uses the same device as the prior studies.

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
shasum -c HORIZON-{PLAN,TRIAL-CODE,GRADE-PLAN,GRADE-CODE}.sha256
"$GEN" -m pytest -q tests/test_horizon*.py
"$GEN" -um experiments.horizon_trial pilot
shasum -a256 results/folio_horizon_pilot_{inventory,checks,service}.csv >HORIZON-PILOT.sha256
"$GEN" -um experiments.horizon_trial dev
shasum -a256 results/folio_horizon_{inventory,checks,service}.csv >HORIZON-PANEL.sha256
"$GEN" -um experiments.horizon_trial verify
"$GEN" -um experiments.horizon_grade
shasum -a256 results/folio_horizon_{frames,summary,local,heads,bounds,moves,levels,prices,competition,policy,static,caps,shift,readouts,contrasts,mixtures,intervals,shared,archive}.csv results/folio_horizon_replay.csv.gz >HORIZON-RESULTS.sha256
```

The pilot uses only the first training article at shortened and original sizes. On development, an optional `--until 4` completes the first four articles without publishing summary tables or opening the grades. Resume by rerunning the full command. Private files are stored under `tmp/folio/runs/horizon`. Each receipt is written last. Existing records are checked again on every resumption, including every trajectory and actual decision. To measure a new run, choose a separate work directory and retain the original inventory. Avoid other GPU workloads during all timed sessions.

The five primary intervals are in `folio_horizon_contrasts.csv`. The catalog of reader trials, per-article input checks, numerical diagnostics, decision costs, all static alternatives and auxiliary intervals use the same `folio_horizon_` prefix. `replay.csv.gz` contains one numerical observation per policy per story. No individual trajectory is published there. Reconstruct the fixed alternatives from its `kind=stop` rows. The timing table uses the corresponding actually charged layer totals from `frames.csv`. The `service.csv` table covers four live adaptive readers only. The cost of the general weight inventory is separate in `shared.csv` and excludes allocator and Python object overhead.

Use the [public replay](experiments/horizon_replay.py) with Python and NumPy alone to check [the results](evidence/HORIZON.md) without a language model. It verifies article-level sums, 12 transitions, all replayed totals on the checked metrics, the three static frontiers, all five primary intervals and the reported mixture frequencies and auxiliary intervals. The raw prompt and answer checks require the preceding private rebuild.

```sh
shasum -c HORIZON-{GRADE-CODE,REPLAY,PANEL,RESULTS}.sha256
python -m pytest -q tests/test_horizon_{stats,replay}.py
python -m experiments.horizon_replay
```

## GN. Verify five actions and their information requirements

Check the fifteen linear optima and all 24 conditional information intervals from the two compact numerical certificates. From `zoom` the following needs only a recent Python standard library. The time to recompute the nonlinear bounds is longer than the time to read the summary CSV.

```sh
python3 -S -m src.channel_verify
python3 -S -m src.channel_rates
```

To rebuild the action table, first restore the three original `recovery_live_part*.npz` archives and their grade summaries using the earlier measurement instructions. The tests, exact pivots and rate calculation can run independently of those archives. These are CPU steps with one numerical thread. The final hashes cover the original search outputs. A different optimizer build can propose other valid witnesses.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_channel*.py
shasum -c CHANNEL-PLAN.sha256 CHANNEL-RECORDS-CODE.sha256
python -um experiments.channel_records
shasum -a256 results/channel_{audit,floor}.csv output/channel-actions.json.gz >CHANNEL-RECORDS.sha256
shasum -c CHANNEL-EXACT-CODE.sha256
python -um experiments.channel_exact
shasum -a256 results/channel_{pivots,exact}.csv output/channel-optimum.json.gz >CHANNEL-EXACT.sha256
shasum -c CHANNEL-RATE-CODE.sha256
python -um experiments.channel_rates
python -S -um src.channel_rates
shasum -a256 output/channel-rates.json.gz results/channel_{fit,rates}.csv >CHANNEL-RATES.sha256
```

The anonymous histograms contain multiplicities, rank, length class, difficulty flags and signed grade changes at each action. They do not contain the questions, answers, tokens, source indices or request order. The separate block sums allow the block oracle comparison. Verification establishes optimality for that numerical problem. The [raw scoring pass](experiments/channel_records.py) checks that the original traces implement it. Read [the interpretation](evidence/CHANNEL.md) before turning the bit costs into a systems claim.

## GO. Verify fixed-length messages and transmission errors

The verifier prices every possible decoder support and derives the best encoder at the proposed prices, checks grade and cost equality for the supplied feasible lotteries, checks the fixed-decoder control separately and reproduces all noise and capacity brackets from the earlier tables. No data downloads or fitted models are needed for this pass.

```sh
python3 -S -m src.signal_verify
```

For the complete column search in the project environment, use the two published channel files from the preceding section.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
shasum -c CHANNEL-EXACT.sha256 CHANNEL-RATES.sha256 SIGNAL-PLAN.sha256 SIGNAL-SEARCH-CODE.sha256 SIGNAL-CODE.sha256
python -m pytest -q tests/test_signal_{game,verify}.py
python -um experiments.signal_costs
python -S -um src.signal_verify
shasum -a256 output/signal-laws.json.gz results/signal_{costs,minimum,limits,fixed,fit}.csv >SIGNAL-PRICES.sha256
```

In all the `signal_` tables the `errors` field is a count per **thousand** messages. Divide by ten to obtain percent. `centi` is the work allowance in hundredths of a full read. Blank endpoints in `signal_limits.csv` indicate that none of the tested noise values on that side is possible. The column-generation log counts rounds, active columns in the last restricted problem and additional rational pivots. A different valid optimal lottery can lead to a different modal decoder. [Results and conditions](evidence/SIGNAL.md).

## GP. Fit a decision before seeing the full reader's response

[Recording plan](BEACON.md) · [Pilot correction](BEACON-CORRECTION.md) · [Decision and analysis plan](BEACON-FIT.md) · [Equation](THEORY.md#643-a-forecast-for-all-sets-of-passages)

Use the main study environment for this trial, including the device stages. It is separate from the Python 3.11 language-model environment. Restore the earlier `tune` and `check` value tables, the three 10,000-request panels, the earlier five action archives and their direct and single indexes. The original `recovery_live_<panel>_index_single` directory contains the passage tokens and the search index. Use the same ordering and device precision to check numerical agreement. The fresh question pass and the 240,000 complete comparisons take time. Avoid another workload on the same GPU.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
shasum -c BEACON-PLAN.sha256 BEACON-FIT-PLAN.sha256 BEACON-*-CODE.sha256
python -m pytest -q tests/test_beacon*.py
python -um experiments.beacon_capture cpu
python -um experiments.beacon_fit
shasum -a256 results/beacon_fit.csv >BEACON-FIT.sha256
python -um experiments.beacon_select
shasum -a256 results/beacon_{selection,controls}.csv results/beacon_search.csv.gz output/beacon-settings.json >BEACON-SELECT.sha256
python -um experiments.beacon_capture pilot
shasum -a256 results/beacon_pilot.csv >BEACON-PILOT.sha256
python -um experiments.beacon_grade pilot
shasum -a256 results/beacon_pilot_{grades,receipts}.csv >BEACON-PILOT-GRADE.sha256
python -um experiments.beacon_capture capture
shasum -a256 results/beacon_part{1,2,3}.csv results/beacon_observations.csv >BEACON-PANEL.sha256
python -um experiments.beacon_grade grade
shasum -a256 results/beacon_{grades,receipts}.csv >BEACON-GRADE.sha256
python -um experiments.beacon_test
python -S -um src.beacon_bound
shasum -a256 results/beacon_{fixed,mixture,calibration,summary,intervals,envelope,paired,decision}.csv results/beacon_articles.csv.gz output/beacon-fixed.json >BEACON-TEST.sha256
```

The decision settings are JSON to retain leading zeroes in the prefix menus. For instance `018` includes the locator, the top result and all eight. The `price` grid contains zero followed by quarter-octave steps. The index of a setting in this grid is `step`. For constant counts `step` is instead the number of complete passages. The `full` flag overrides the selector with all eight.

The models, observations, source addresses, paid scores and labels remain under `tmp/beacon`. Each type of private array has its own digest and file. Restoring those files is unnecessary to run the fixed-mixture price verification on the published aggregate integers. Use `beacon_articles.csv.gz` to reproduce the paired analysis by article. The five original service outcomes carry suffix `_live` when the decision can use them. The elapsed time required to buy an arbitrary subset was not measured by this replay.

## GQ. Predict when another response can displace the true passage

[Statistical question](CANOPY.md) · [Survival calculations](THEORY.md#648-a-rival-that-can-displace-the-true-source) · [Reconstruction code](src/canopy_verify.py)

Use the main environment with the preceding section's inputs, models and sealed files. Fitting and selection need just the prior design data and the earlier learner. Test grading needs the three new paid tables, their receipts and the article controls. In the original order, the design and policy started before opening the evaluation grades. Use the fixed settings for a reproduction. Re-selecting on the test data would invalidate this comparison.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
shasum -c CANOPY-PLAN.sha256 CANOPY-*-CODE.sha256
python -m pytest -q tests/test_canopy*.py
python -um experiments.canopy_fit
shasum -a256 results/canopy_fit.csv >CANOPY-FIT.sha256
python -um experiments.canopy_select
shasum -a256 results/canopy_selection.csv results/canopy_search.csv.gz output/canopy-settings.json >CANOPY-SELECT.sha256
python -um experiments.canopy_test
shasum -a256 results/canopy_{decisions,summary,prediction,forecast,grounded,intervals,envelope,paired,decision,survival}.csv results/canopy_articles.csv.gz >CANOPY-TEST.sha256
```

An action byte uses bit zero for the first retrieval result and bit seven for the eighth. Its zero value returns the initial cheap answer. The code checks that the choices remain the same for two different prediction block sizes. The compressed search grid includes each family's settings, outcomes and eligibility metrics. The prefix variants allow either five lengths (0, 1, 2, 4 and 8) or all nine lengths. The singleton variant may always decline and can never fall back to eight.

The source-conditioned predictor uses weighted F1 and its complement. `grounded` means F1 times the correct-source indicator here. A right source alone does not establish that its answer is supported. A wrong source can still contain the right text. `canopy_survival.csv` reports the separate diagnostic using the actual event frequencies within each group. Its interior column averages over all 119 masks of sizes two through six. `canopy_prediction.csv` evaluates the learned forecast on individual examples. The `depth` of -1 indicates a method without a numerical solve.

## GR. Repeat the two article bootstrap comparisons from public results

The two compressed files of article sums suffice to reproduce the means and paired comparisons. No private inputs, fitted predictors, model downloads or generation hardware are needed. Use the main study environment. The verifier checks the histogram totals, each denominator, measured scores, 10,000 paired article resamples, fixed-depth F1 comparisons at the observed work, and the decision screens. It also checks the correct-source F1 contrasts for the second trial. It cannot verify the attribution or original scores without the private underlying examples.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
shasum -c BEACON-TEST.sha256 CANOPY-TEST.sha256 READER-REPLAY-CODE.sha256
python -m pytest -q tests/test_reader_replay.py
python -um experiments.reader_replay
python -S -um src.beacon_bound
```

## GS. Buy the first response for its effect on the next decision

[Protocol](LANTERN.md) · [Expected decision value](THEORY.md#651-what-can-one-initial-read-tell-us-about-the-rest) · [Policy boundary](src/lantern_stage.py)

For just the public grade check, use the main study environment and the aggregate article files from sections GP to GR. The source of the three sets of decisions is fixed before scoring. No model or original passages are needed for this paired resampling check.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -c 'from experiments.lantern_test import rerun; rerun()'
```

For the complete trial, first reproduce GP to GR. Keep the same earlier forecasts. A local C++17 compiler and pybind11 are needed. The [native kernel](native/lantern.cpp) builds automatically under `tmp` when first used.

```sh
shasum -c LANTERN-PLAN.sha256 LANTERN-*-CODE.sha256
python -m pytest -q tests/test_lantern*.py
python -um experiments.lantern_fit
shasum -a256 results/lantern_fit.csv >LANTERN-FIT.sha256
python -um experiments.lantern_select
shasum -a256 results/lantern_{selection.csv,search.csv.gz} output/lantern-settings.json >LANTERN-SELECT.sha256
python -um experiments.lantern_test
shasum -a256 results/lantern_{decisions,curve,calibration,summary,resolution,intervals,envelope,paired,decision}.csv results/lantern_articles.csv.gz >LANTERN-TEST.sha256
```

The primary setting is `winner_fine_target`. The fixed series `fixed_1` through `fixed_15` keeps the same actor weights and read price. Only the response partition changes. The single-batch controls charge all reads to the first round and disclose no response before all purchases are settled. In a sequential row `extra` is the proportion triggering a second round. The `first_observation_tokens` receipt counts only observations released to a subsequent decision. Use `tokens` for the entire paid count.

The no-information controls repeat the original one-round policy at separately selected prices. The executable verifies every design selection by re-querying a callback restricted to the paid first row. The [masking test](tests/test_lantern_stage.py) replaces every other response with a missing value. The response itself contains only coordinates and the original numerical reader outputs. The labels and grades are available to the scoring procedure only.

## GT. Decide after each complete observation

[Design](TRAIL.md) · [Decision equation](THEORY.md#654-a-scalar-information-state-for-any-sequence-of-paid-observations) · [Exact two-state recursion](native/trail.cpp)

The [public verification](experiments/trail_test.py) reads the published article sums from this trial and the three previous purchase experiments. It also checks the stated cost of each action and the distinction between ordinary and privileged controls in the summary.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -c 'from experiments.trail_test import rerun; rerun()'
```

For the full reconstruction use the preceding trials and main environment. The solver is C++17 with pybind11. No additional estimator is trained.

```sh
shasum -c TRAIL-PLAN.sha256 TRAIL-*-CODE.sha256
python -m pytest -q tests/test_trail*.py
python -um experiments.trail_select
shasum -a256 results/trail_{selection.csv,search.csv.gz} output/trail-settings.json >TRAIL-SELECT.sha256
python -um experiments.trail_test
shasum -a256 results/trail_{choices,ideal,summary,fixed,intervals,envelope,paired,decision}.csv results/trail_articles.csv.gz >TRAIL-TEST.sha256
```

`winner_exact_target` is the primary binary controller. `paid` forces a first read, `rank` follows the probability order, `weight` follows the order including premiums and `first` requires a first read in probability order. The suffix on `now` and `start` is the number of observable categories. These are immediate-gain rules. The latter always starts at the most probable candidate. The `oracle` families and `fixed_oracle` are privileged disclosure controls. The `full` fallback buys everything in one round.

In the search grid, the native replay reads only the next position it chose. The [live decision interface](src/trail.py) instead requests those rows through a checked callback, verifies the returned sizes and recomputes its continuation. The two paths are compared on every selected design rule. In a receipt, the little-endian 32-bit trace packs the one-based retrieval rank in four bits per step starting at the least significant bits. Zero marks an unused step. Only the digest of each panel's orders is released. `visits` counts visited solver states including any repeated fresh solves after new observations. It is not a time measurement.

## GU. Compare numerical resolution and the information in a reply

[Design](PRISM.md) · [Finite boundary](THEORY.md#659-a-finite-one-dimensional-domain-for-the-sequential-information-field) · [Strategy](THEORY.md#660-a-lower-approximation-one-can-actually-execute) · [Gap bound](THEORY.md#661-a-bound-on-the-gap-between-the-executable-and-upper-solutions) · [Code](native/prism.cpp)

Run the [public verification](experiments/prism_test.py) using the existing published article totals. It needs the main Python environment. The full reconstruction also needs the earlier paid observations, forecasts and separate panel labels.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -c 'from experiments.prism_test import rerun; rerun()'
```

```sh
shasum -c PRISM-PLAN.sha256 PRISM-*-CODE.sha256
python -m pytest -q tests/test_prism*.py
python -um experiments.prism_design
shasum -a256 results/prism_{design,fine,service}.csv >PRISM-DESIGN.sha256
python -um experiments.prism_test
shasum -a256 results/prism_{exact,precision,refinement,forecast,summary,intervals,envelope,paired,decision}.csv results/prism_articles.csv.gz >PRISM-TEST.sha256
```

`winner_15_128` is the primary method. The first number is the information available after a paid answer. The second sets numerical resolution. The value in `exact` in the mesh reports counts near-zero gaps, at most $2\cdot 10^{-10}$. `within` uses $10^{-4}$. The strict first-action margin requires a difference greater than $2\cdot 10^{-10}$. The [reference test](tests/test_prism.py) independently enumerates the Bayes-optimal decisions on small problems and separately executes every continuation under every latent winner. The public binary comparison uses an exact finite recursion with ordinary floating-point operations. Changes of order are distinct from changes of purchased set. The decision timestamps and order digests exclude training and device inference.

In [the planning measurements](src/prism_trial.py) `knots` counts nontruncated cells visited, `actions` counts competing paid actions evaluated and `lookups` counts response branches at those actions with a nonempty child grid. The last two include branches that stopped. `max_plan_bytes` counts one native plan instance and the payload of its allocated vectors. This excludes the forecasting models, Python rows and the allocations of any other grid. The optional multi-grid deployment function keeps one instance for each candidate resolution. The adaptive rule compares gaps before reading a reply. All its work counts include the earlier grids it tried. Its evaluation is assembled from the independent grid records. We verify this assembly against the actual multi-grid callback on development data and in automated tests. The reported CPU seconds cover individual solver replays, with no passage inference or training. They can vary substantially under other device workloads.

## GV. Solve for a continuous competition signal

[Design](CHIME.md) · [Bellman equation and proof](THEORY.md#663-an-exact-continuous-decision-field-with-finitely-many-slopes) · [Single-answer inversion](THEORY.md#664-turning-one-paid-answer-into-a-time-and-checking-whether-the-model-fits)

Use the main environment for the following commands. The first verification works directly with the public article summaries. The full sequence requires the prior passage models and records. As before, creating fresh serialized CatBoost models produces new file hashes. Record them in a separate clean run.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -c 'from experiments.chime_test import rerun; rerun()'
```

```sh
shasum -c CHIME-PLAN.sha256 CHIME-*-CODE.sha256
python -m pytest -q tests/test_chime*.py
python -um experiments.chime_fit
shasum -a256 results/chime_fit.csv >CHIME-FIT.sha256
python -um experiments.chime_select
shasum -a256 results/chime_{design.csv,selection.csv,search.csv.gz} output/chime-settings.json >CHIME-SELECT.sha256
python -um experiments.chime_test
shasum -a256 results/chime_{actions,contrasts,calibration,summary,intervals,envelope,paired,decision}.csv results/chime_articles.csv.gz >CHIME-TEST.sha256
```

The primary label is `fixed_winner_full_direct`. Within a method name `full` refers to unrestricted search, `weight` to benefit order, `prior` to probability order, `paid` to a compulsory start and `now` to an immediate-gain comparison. A Boolean `full` in the settings file denotes the eight-reader fallback. Methods starting with `fixed` use the two fixed prices of §GU. The four `blind` comparisons choose a subset in advance. The clock transformation uses a direct estimate of the event probability given one reply or a single likelihood update from two, five or fifteen response categories. We clip that probability to $[10^{-12},1-10^{-12}]$ before the inversion. Only the diagnostic calibration table has access to a complete row of paid replies.

The [native routine](native/chime.cpp) is called with an optional restricted replay in the design search. A deployed [live rule](src/chime.py) rebuilds the remaining decision at each step from past observations, verifies new purchases through a separate callback and uses no replay array. Cross-check both on the selected design policies. The root counts in the receipts refer to a single solve. The service counts include rebuilding. In the immediate-gain calculation the value of the next action is not the expected value of a full policy and is omitted. Timings are for the decision loop over a response archive.

## GW. Enumerate the paired session resamples

Use the main environment with the public timing tables from the two GPU trials in [§GG](#gg-reproduce-the-remaining-difference-and-time-a-fixed-prefill-schedule) and [the online study](STABLE-ONLINE.md). This is an exploratory summary added after observing the first timing comparison. The resampling unit is a session with all four levels. Within each of the nine original strata of two, select two with replacement and apply the same counts to every method. Each stratum's three possible count patterns have multiplicities 1, 2 and 1. Thus $3^9$ weight vectors cover $4^9$ ordered replicates. The [code](src/stable_pair.py) linearly interpolates the 2.5% and 97.5% percentiles over the expanded ranks. It also recomputes the original totals and leave-one-session-out ratios. This accounts only for recorded-session variation.

```sh
shasum -c STABLE-PAIR-CODE.sha256 STABLE-LIVE.sha256 STABLE-ONLINE.sha256
python -m pytest -q tests/test_stable_pair.py
python -m experiments.stable_pair live
shasum -a256 results/stable_live_pairs.csv >STABLE-LIVE-PAIRS.sha256
python -m experiments.stable_pair online
shasum -a256 results/stable_online_pairs.csv >STABLE-ONLINE-PAIRS.sha256
```

## GX. Combine evidence after each purchase

Use the main environment with the fitted probabilities and input archives from [§GV](#gv-solve-for-a-continuous-competition-signal). For a [public check](experiments/fusion_test.py) the result tables, article archives and choice files suffice. In particular no request, paid observation, source text or answer string is required by `rerun`.

```sh
shasum -c FUSION*.sha256
python -m pytest -q tests/test_fusion*.py
python -c 'from experiments.fusion_test import rerun; rerun()'
```

For a private reproduction from the numerical observations, use a separate results directory or save the earlier result tables before rewriting them. Use the same article resampling as for [the earlier readers](#gr-repeat-the-two-article-bootstrap-comparisons-from-public-results).

```sh
python -um experiments.fusion_select
shasum -a256 results/fusion_selection.csv results/fusion_search.csv.gz output/fusion-settings.json >FUSION-SELECT.sha256
python -um experiments.fusion_test
shasum -a256 results/fusion_{actions,contrasts,calibration,summary,intervals,envelope,paired,decision}.csv results/fusion_articles.csv.gz >FUSION-TEST.sha256
```

The primary is `policy_winner_sum_paid_direct`. The [live decision](src/fusion.py) requires a paid call for each element of the observation history. The search uses the [two-price identity](THEORY.md#667-computing-every-pair-of-opening-and-continuation-prices) and checks each selected decision against the live implementation. The order hash is SHA-256 on little-endian four-byte integers, one per question, using the least significant nibble for the first one-based location and zero for unused nibbles. No label contributes to these commitments. The subsequent diagnostic asks what the forecast would be with up to seven paid observations. Aggregate by weighting every question and prefix equally. Family `paid` always buys the first, `single` uses one price, and `split` admits separate opening and continuation prices. The exact continuous comparison at separate prices values a compulsory start at the continuation price and adjusts only the opening charge when comparing this value to the cheap answer.

## GY. Audit the rare short calls

Use the pinned generation environment after [the ordinary timing check](STABLE-ONLINE.md). The [test plan](STABLE-RISK.md) fixes the selected sessions using only prompt sizes and reuse. Keep the original local input and output records in order to verify which requests were served. Four class and record tests can run without the GPU.

```sh
python -m pytest -q tests/test_stable_risk.py
shasum -c STABLE-RISK-PLAN.sha256 STABLE-RISK-CODE.sha256
python -um experiments.stable_risk
shasum -a256 results/stable_risk_{sessions,timing,summary,counts}.csv >STABLE-RISK.sha256
```

The [runner](experiments/stable_risk.py) verifies the hash and call plan of any completed receipt before continuing. Use an empty `tmp/stable/risk` for an independent measurement. The timing table identifies affected requests with `risk`, and the original six-token example with `example`. The subset `new` means affected requests other than this example. It does not imply a new book. The summary uses all four requests per session.

## GZ. Learn the value of an option to continue

Use the main environment with the C++17 extension toolchain and the [training and design observations](BEACON.md) from earlier. A copy of the training library is only needed to fit the models and run their training tests. The packed [prediction code](native/snell.cpp) evaluates numerical splits on finite features and checks the address of every node. The [public replay](experiments/snell_test.py) needs the compressed article and price files, the earlier result files and the frozen choices.

```sh
shasum -c SNELL*.sha256
python -c 'from experiments.snell_test import rerun; rerun()'
```

We used the installed LightGBM 4.7.0. If the macOS loader cannot find its OpenMP runtime, the tested environment contains it in the installed scikit-learn wheel. Run Python directly after setting the fallback path in this shell. On our system wrapping this invocation in `nice` cleared the loader setting.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export DYLD_FALLBACK_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/sklearn/.dylibs:$PWD/.venv/lib/python3.13/site-packages/torch/lib:/opt/homebrew/lib:/usr/local/lib:/usr/lib"
python -m pytest -q tests/test_snell*.py
python -um experiments.snell_fit
shasum -a256 results/snell_fit.csv >SNELL-FIT.sha256
python -um experiments.snell_select
shasum -a256 results/snell_selection.csv results/snell_search.csv.gz output/snell-settings.json >SNELL-SELECT.sha256
python -um experiments.snell_test
shasum -a256 results/snell_{actions,area,summary,intervals,envelope,paired,decision}.csv results/snell_{prices,articles}.csv.gz >SNELL-TEST.sha256
```

The primary is `option_protect_single_target`. The [fit](src/snell_model.py) stores only local numerical arrays under `tmp/snell`. Training and loading use 189 cheap features for the first choice, then 243 including the observations so far. The [cutoffs](src/snell_policy.py) use zero-based premium index `level` in the order (0,0), (2,8), (2,32), (8,8), (8,32). Nonnegative `start` and `price` index `src.beacon_field.PRICES`. A `start` of −1 means to buy the first passage unconditionally. Nonnegative `fixed` denotes a fallback to zero or eight. Control `inside` constructs the subsequent fit on the same samples. Control `remaining` predicts the whole current protected loss. The [proof tests](tests/test_snell.py) include exact comparisons with signed path enumeration and direct finite-tree optimization. The [price evaluator](src/snell_grade.py) compares integrated net reward against the free answer. It checks every learned decision against a counterfactual path reconstructed after the service commitments. For the article calculations use [§GR](#gr-repeat-the-two-article-bootstrap-comparisons-from-public-results).

## HA. Balance the benefits and costs of remaining actions

Use the main environment with the OpenMP path and single-thread settings from [§GZ](#gz-learn-the-value-of-an-option-to-continue). Follow the [second stopping plan](RESERVE.md), starting with the same input and evaluation archives. The first three commands check the released records and numerical implementation. Check the test count because the training tests require a working LightGBM installation. The public calculation does not load it.

```sh
shasum -c RESERVE*.sha256
python -m pytest -q tests/test_reserve*.py
python -c 'from experiments.reserve_test import rerun; rerun()'
python -um experiments.reserve_fit
shasum -a256 results/reserve_fit.csv >RESERVE-FIT.sha256
python -um experiments.reserve_select
shasum -a256 results/reserve_selection.csv results/reserve_search.csv.gz output/reserve-settings.json >RESERVE-SELECT.sha256
python -um experiments.reserve_test
shasum -a256 results/reserve_{actions,area,residuals,summary,intervals,envelope,paired,decision}.csv results/reserve_{prices,articles}.csv.gz >RESERVE-TEST.sha256
```

The primary is `reserve_log_protect_single_target`. The [fit](src/reserve_model.py) uses the same price lookup as the earlier study and a new [objective](src/reserve.py). Its numerical files live under `tmp/reserve`. Premium indices, price indices and the two fallback types are unchanged. The [search](src/reserve_policy.py) uses the existing code to enumerate price axes and map tie-breaking rules. Each actual price comes from its own model. The [residuals](src/reserve_grade.py) use all eight possible prefixes, including unreached states. For an outcome, level and rule, average the three panel means equally. Group results by step for a conditional diagnostic or average all eight equally for the mean over potential histories. The residual is realized deficit minus predicted total cost area under the remaining price cutoffs. The single-trajectory square contains noise. It is not the squared conditional mean in the proof.

## HB. Transfer the frozen prices and explain the cost difference

Use the main environment with the OpenMP path from [§GZ](#gz-learn-the-value-of-an-option-to-continue). The [transfer plan](CROSSING.md) and [later cost analysis](CROSSING-COST.md) use the previously evaluated SQuAD 1.1 development and AdversarialQA collections. The public reproduction starts with the existing numeric files and checks 88 rows, 2,264 comparisons, the seven group contributions to the cost difference and the two exact mixture certificates.

```sh
shasum -c CROSSING*.sha256
python -m pytest -q tests/test_crossing*.py
python -m experiments.crossing_grade replay
python -m experiments.crossing_cost replay
```

For an independent rebuild recover the [candidate and paid answers](experiments/value_data.py) under `tmp/checks` for `test` and `adv` including the original versions of the datasets. Prepare the fit and selection archives through [§HA](#ha-balance-the-benefits-and-costs-of-remaining-actions), including the continuous and summed observations. Do not copy any grading records into an input archive. The first command below records the orders and charges in `tmp/crossing`, with a separate digest for each collection. On a new machine run in an independent copy. Regenerate new input and receipt digests if needed and document the differences against the released records before interpreting the new outcomes.

```sh
python -um experiments.crossing_service
shasum -a256 results/crossing_{actions,service}.csv >CROSSING-SERVICE.sha256
python -um experiments.crossing_grade
shasum -a256 results/crossing_{audit,summary,intervals,envelope,paired,decision}.csv results/crossing_articles.csv.gz >CROSSING-GRADE.sha256
python -um experiments.crossing_cost
shasum -a256 results/crossing_{breakdown,shift}.csv output/crossing-fixed.json >CROSSING-COST.sha256
```

The primary [rule](src/crossing.py) is `source_time_paid_target`. Labels `test` and `adv` denote separate collections throughout. The [grade audit](experiments/crossing_grade.py) compares literal source contexts and question text normalized with Unicode NFKC, case folding and collapsed spaces. Article comparisons use the existing labels in the respective source archives. The later [breakdown](src/crossing_cost.py) contains sums. Within a panel pick one partition, `two` or `five`. Divide `correct_source_f1` by `present` for the conditional value, and divide the two ceilings by `n`. Do not sum across partitions. Work is exactly the total of `before`, `paid_source`, `after` and `unsuccessful`. Each of the 27 entries in the cost proof is independently rebuilt from the released article totals and checked against the exact sums made directly from the scored requests.

## HC. Certify when more reading cannot help under the model

The [small exact calculation](src/ceiling.py) uses the standard Python library. The [full evaluation](CEILING-TEST.md) uses the main environment and the same C++17 extension toolchain as the previous observation experiments. It needs no model weights, downloaded data or grade archives. The [replay](experiments/ceiling_replay.py) recomputes all numerical fields except measurements of time and memory. It checks the integer tables and the full exact case digests. Supply `exact` or `scale` to check just one study.

```sh
shasum -c CEILING*.sha256
python -m pytest -q tests/test_ceiling*.py
python -um experiments.ceiling_replay
```

For new timings in a separate copy run the following programs with one thread. Use the same Python version as the original for the exact hashes, which also include the representation of the rational objects and the order of tied actions.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -um experiments.ceiling_exact
shasum -a256 results/ceiling_exact.csv results/ceiling_grid.csv.gz >CEILING-EXACT.sha256
python -um experiments.ceiling_scale
shasum -a256 results/ceiling_scale.csv >CEILING-SCALE.sha256
```

In the small problem, `stop` is the value of the best unobserved answer. `optimum` is the expected reward of the best sequential strategy after deducting costs. `charged`, `independent`, `free` and `separate` are upper values for that same task. `bayes` and `proof` are elapsed seconds for the first two groups of checks. `optimal` records zero-based addresses and −1 for stopping. Join the grid table on `row`. The [large experiment](experiments/ceiling_scale.py) measures a different calculation for equal fees only. A zero `quadratic_ns` means skipped. Time columns there are in nanoseconds. Payload counts are for arrays in the two phases, with shared storage included in each. Timing and allocation estimates are machine-dependent. The [proof](CEILING-PROOF.md) is in real arithmetic with separate integer checks of all the prefixes in this experiment.

## HD. Allow the initial answer to lose value

Complete [§HC](#hc-certify-when-more-reading-cannot-help-under-the-model) or use its released results. Use the same main Python environment. The [witness check](experiments/separator_exact.py) rebuilds each problem, uses just the one or two stored supporting lines in each certificate and maximizes over subsets once at the proposed minimum. Each of the 3,072 input rows has two certificates. The default experiment regenerates both tables and the complete proof bundle before replaying them. It does not involve real text, evaluation archives or model calls.

```sh
shasum -c SEPARATOR*.sha256
python -m pytest -q tests/test_separator.py
python -um experiments.separator_exact replay
```

For an independent rebuild in a working copy use the following commands.

```sh
python -um experiments.separator_exact
shasum -a256 results/separator_{exact,location}.csv results/separator_proofs.jsonl.gz >SEPARATOR-RESULTS.sha256
```

The [exact model](src/separator.py) uses fractions. Each row has the same number as `ceiling_exact.csv`. The test `best <= required` in exact arithmetic yields `stop`. The analogous result for simple fees is `flat`. The column `joint` is the smaller of `previous` and `separator`. Those two upper values use the revised reward logic with the original joint prices and a feasible scaling of the new fees, respectively. Their minimum can still exceed the optimum. The zero criterion and the interval for the maximized normalized score are proved [separately](SEPARATOR-PROOF.md).

## HE. Price the quotation returned to the reader

The [study](evidence/VERDICT.md) combines the VALUE model and earlier BEACON features with the [new price proof](THEORY.md#676-lower-and-upper-break-even-prices-for-the-final-answer). Check the public archive without downloading any texts or training a model.

```sh
python -m pytest -q tests/test_verdict*.py
shasum -c VERDICT*.sha256
python -um experiments.verdict_grade verify
```

The replay needs the article totals, counts, action receipts, frozen fixed-mixture certificates and previous clock summaries. The optimizer is unnecessary to check the proofs. For a full rebuild from the corresponding private archives, use the same single-thread CPU environment as the earlier studies, the VALUE checkpoints, BEACON panel and fit, CHIME direct classifier, FUSION decisions and CROSSING files. In a separate copy run in this order.

```sh
python -um experiments.verdict_select
shasum -a256 results/verdict_{selection,search}.csv output/verdict-settings.json >VERDICT-SELECT.sha256
python -um experiments.verdict_service
shasum -a256 results/verdict_{actions,service}.csv >VERDICT-SERVICE.sha256
python -um experiments.verdict_grade
shasum -a256 results/verdict_{counts,summary,limits,shares,intervals,envelope,paired,decision,expanded}.csv results/verdict_articles.csv.gz output/verdict-fixed.json >VERDICT-GRADE.sha256
python -um experiments.verdict_grade verify
python -um experiments.verdict_audit
shasum -a256 results/verdict_{numerics,returns}.csv >VERDICT-AUDIT.sha256
```

The first design run stopped before saving any scores because the two premiums had the same column names as two outcome measures. The saved program names the premiums `u` and `v`. It repeated the entire grid and checked each selected policy with separate callbacks. Each [service record](results/verdict_actions.csv) has an order, set and answer digest. One answer code is twice the zero-based rank plus one for a full answer. A cheap answer can still be returned after payment. The numerical audit uses the complete paths after evaluation, checking codes, orders and paid sets. It treats the old exhaustive fallback separately. In the numerical table depth −1 denotes a sum over all eight possible decision depths, with fully exhausted paths counted once. Timings and their file hashes will vary.

## HF. Separate three decisions about quotations

The [results](evidence/TILT.md) use the acquisition archives and models in §HE. The integer range calculation and the separate callback implementation have direct comparison tests. For public verification from the repository use these commands.

```sh
python -m pytest -q tests/test_tilt*.py tests/test_verdict*.py
shasum -c TILT*.sha256
python -um experiments.tilt_grade verify
```

This checks the six new exact costs against the columns of the earlier [fixed menu](output/verdict-fixed.json), reconciles the summary and receipt counts, and repeats all draws from the [article totals](results/tilt_articles.csv.gz). To reproduce the earlier 27- and 54-choice minimum costs too, use the verification in §HE.

In a copy with the private records regenerated as far as §HE, use the same numerical CPU environment. The service reuses the first 54 fixed decisions and the previous clock from the sealed VERDICT service, checking their private records and then their grade parity. It executes each new setting once per panel. Identical settings share that record. Every policy still carries its entire receipt.

```sh
python -um experiments.tilt_select
shasum -a256 results/tilt_{sweep,partials,selection}.csv output/tilt-settings.json >TILT-SELECT.sha256
python -um experiments.tilt_service
shasum -a256 results/tilt_{service,actions}.csv >TILT-SERVICE.sha256
python -um experiments.tilt_grade
shasum -a256 results/tilt_{counts,summary,changes,limits,shares,intervals,envelope,paired,decision,expanded}.csv results/tilt_articles.csv.gz output/tilt-fixed.json >TILT-GRADE.sha256
python -um experiments.tilt_grade verify
```

In the [settings](output/tilt-settings.json) the designated reader is `old_integral_tilt_guard` and the highlighted secondary is `source_integral_tilt_point`. The latter uses a rank premium of two for late locations and eight for difficult ones. In the action record `obtained` distinguishes direct execution, prior archives, fallback and reuse of identical settings. Times recorded for preparation or replay do not include neural verification.

## HG. Test all opening and continuation prices

Use the [price study](evidence/SWEEP.md) and its public anonymous records. The verifier uses Python integers and fractions. It does not call the optimizer, compile the native extension, run a neural model or need the question archives.

```sh
python -m pytest -q tests/test_sweep.py
shasum -c SWEEP*.sha256
python -um experiments.sweep_verify
```

The replay checks every entry in the dimension, bound, mixture and inequality tables. The [rank archive](output/sweep-ranks.npz) holds only integer data for the 16 profiles. Within a profile, column zero of the grade array gives the free action. Columns one to eight follow the paid order. The four values are relative F1, relative source hit and relative F1 restricted to the late and hard rows, scaled by 2 to the power 36. A mask's lowest bit identifies the first paid action. Opening ranks start at zero. An opening value of zero skips everyone. At every reached step, the continuation cut is an exclusive upper limit on the index of the fee.

In a separate copy, the following commands reproduce the archive from the private design observations in §HF, then run the native proposer, write out the verification tables and compare them a second time. To reselect prices from the public data alone, start at the third command. A different optimum with the same exact cost can use different actions.

```sh
python -um experiments.sweep_input
shasum -a256 results/sweep_inputs.csv output/sweep-ranks.npz >SWEEP-INPUT.sha256
python -um experiments.sweep_search
shasum -a256 results/sweep_prices.csv output/sweep-policies.json >SWEEP-SEARCH.sha256
python -um experiments.sweep_verify export
python -um experiments.sweep_verify
```

## HH. Separate the value of two decisions

For the [hindsight comparison](evidence/LEVER.md), use the same public numerical inputs as §HG. The verifier reconstructs each policy's spending, choices and grades and the minimum over each profile at the proposed prices. It also checks nesting against the earlier results.

```sh
python -m pytest -q tests/test_lever.py tests/test_sweep.py
shasum -c SWEEP*.sha256 LEVER*.sha256
python -um experiments.lever
```

To fit new mixtures on the same recorded inputs, use a separate copy. A proposal requires SciPy. Replay requires neither an optimizer nor a text archive. A value of −1 in a price field indicates that the corresponding decision was given to the oracle or did not apply to the exhaustive action. The two policy arrays are paid depth and final choice, where zero is the locator and a positive integer is a position in the purchase order, starting at one.

```sh
python -um experiments.lever propose
python -um experiments.lever export
python -um experiments.lever
```

## HI. Estimate what a new quotation could repair

The [word-distance study](evidence/NEARBY.md) uses the SQuAD partitions and the precomputed candidate token streams of the earlier short-reader experiments. The independent tests visit every word for each question token and compare with the fast nearest-distance calculation. The archive replay recomputes 20 forecasts' reported statistics and 108 comparisons from 960 sets of article totals. It requires the numerical packages, including CatBoost for imports. Tests require the C++17 compiler and pybind11.

```sh
python -m pytest -q tests/test_nearby.py
shasum -c NEARBY*.sha256
python -um experiments.nearby_compare
```

To refit in a separate copy, provide the original tuning and design records for VALUE, the earlier question and document files in `tmp/aperture`, the main tuning anchor file, the tuning retrieval ranks and the SQuAD training release. The first command checks all 3,072 shared feature rows and answer scores against the larger group built from the original records. No extra full replies are computed. Timings and metadata from fresh fits may change.

```sh
python -um experiments.nearby_data
python -um experiments.nearby_fit
shasum -a256 results/nearby_fit.csv >NEARBY-FIT.sha256
python -um experiments.nearby_compare export
python -um experiments.nearby_compare
```

## HJ. Ask if a new reply could win

For the [moving purchase order](evidence/OVERTAKE.md), verify the two public archives. The result check loads the previous 90 fixed methods and four older readers directly from TILT. It verifies all 108 fixed columns, article sums, six exact minima, new depth histograms and 10,000 article resamples.

```sh
python -m pytest -q tests/test_overtake*.py
shasum -c OVERTAKE*.sha256 TILT*.sha256 NEARBY*.sha256
python -um experiments.overtake_grade verify
```

In a copy with the private observations, use the models from §HI and original services from §HF. Include the SQuAD training and development files, adversarial questions, BGE tokenizer, saved tokens from the three RECOVERY collections, and the original question and document files for SQuAD development and the adversarial set. The displacement probabilities use the empirical distribution recorded in training. Each view shares that fit. The deployment path requests and pays for one reply per active question in a round.

```sh
python -um experiments.overtake_select
shasum -a256 results/overtake_{scores,sweep,partials,selection}.csv output/overtake-settings.json >OVERTAKE-SELECT.sha256
python -um experiments.overtake_service
shasum -a256 results/overtake_{service,actions}.csv >OVERTAKE-SERVICE.sha256
python -um experiments.overtake_grade
shasum -a256 results/overtake_{counts,limits,shares,summary,intervals,envelope,paired,decision,expanded}.csv results/overtake_articles.csv.gz output/overtake-fixed.json >OVERTAKE-GRADE.sha256
python -um experiments.overtake_grade verify
```

The first stream dry run used an additional exclusion list. The membership check rejected it before any service decision. The released version uses the original RECOVERY list and verifies all three request hashes, all address lengths and both ends of all proposals. A separate first grade attempt stopped when the verifier assumed that all historical methods returned the original free quotation at zero cost. The previous utility controls legitimately chose a different free quotation. The check now verifies the earlier 90 columns directly against the previous certificate and applies the locator equality to the new zero-cost entries. The grade run was repeated from the unchanged, committed receipts. Service timings in this study are for replay and exclude the paid neural inference.

## HK. Enlarge the fixed comparison

Use the [expanded fixed study](evidence/YARDSTICK.md) with the public archives of §HJ and §HF. The independent replay reconstructs all new exact fixed costs and compares all overlapping columns. It also recomputes 10,000 paired article resamples and optimizes the fixed mixture again within each one.

```sh
python -m pytest -q tests/test_yardstick*.py
shasum -c YARDSTICK*.sha256 OVERTAKE*.sha256 TILT*.sha256
python -um experiments.yardstick_grade verify
```

In a separate copy with §HJ replicated through the service and grade steps, use the commands below to generate the new paid orders, verify them and compute the article totals.

```sh
python -um experiments.yardstick_service
shasum -a256 results/yardstick_service.csv >YARDSTICK-SERVICE.sha256
python -um experiments.yardstick_grade
shasum -a256 results/yardstick_{limits,shares,depths,envelope}.csv output/yardstick-totals.npz output/yardstick-fixed.json >YARDSTICK-GRADE.sha256
python -um experiments.yardstick_grade verify
```

The public NPZ has two integer arrays per panel, in the same article order as the earlier scores. The four counts are overall twice, late and hard. The final axis of the table has two integers for F1, one for source hits and two each for late and hard F1. For a pair `a,b` the sum is `(a * 2**48 + b) / 2**96`. The [method order](src/yardstick.py) starts at the small original input, zero premiums, no terminal bonus and zero reads. The rightmost index changes fastest. In a name such as `static_field_2_8_1_4`, two and eight are the premiums, one indexes the bonus list starting at zero, and four is the fixed depth. Indices in the saved mixture refer to the original 108 settings followed by this list of 1,800.

## HL. Check uncertainty around the initial quotation

[Opening comparison](HALO.md) · [Follow-up](HALO-ERRORS.md) · [Evidence](evidence/HALO.md). All paths below start in `zoom`. These are CPU checks. Use the same environment as in §HI, including CatBoost. A public replay reads the aggregated article totals. It needs no trained predictor, GPU or source passage.

```sh
python -m pytest -q tests/test_halo*.py
shasum -c HALO*.sha256
python -um experiments.halo_grade
python -um experiments.halo_error
```

To regenerate the observations, use the tuning and design inputs from §HI and the archived main, `qlocal` and `qflow` pointer outputs for the same rows. The logit files contain independent start, end and midpoint scores. Only the leading paragraph is required from the primary logit archive, although the stronger second pointers use all eight sets of opening scores. The earlier forecasts must have their fitted weights available locally.

```sh
python -um experiments.halo_fit
shasum -a256 results/halo_fit.csv >HALO-FIT.sha256
python -um experiments.halo_grade export
shasum -a256 results/halo_{articles,summary,changes,timing,check}.csv >HALO-GRADE.sha256
python -um experiments.halo_error export
shasum -a256 results/halo_{decomposition,errors,phrases}.csv >HALO-ERROR.sha256
python -um experiments.halo_grade
python -um experiments.halo_error
```

The maximum legal quotation length is 30. Check the first position and the six archived locator statistics before the measurement. The timing sweep includes a separate synthetic test with longer legal alternatives. Count the largest two times as single measurements only. The first table uses 10,000 article resamples with seed 691406, the second uses 189103. Keep the saved forecasts and all source observations local.

## HM. Check the best possible overlap under the locator

[Scope](DICE.md) · [Integer conventions](DICE-NUMERIC.md) · [Evidence](evidence/DICE.md). From `zoom` the public checks require the numerical environment in §HL, a C++17 compiler with an unsigned 128-bit integer type, and pybind11. They unpack only aggregate article statistics. The original measurements used the default Apple C++ compiler, one low-priority CPU thread, and the same active story comparison as §HL.

```sh
python -m pytest -q tests/test_dice*.py
shasum -c DICE*.sha256
python -um experiments.dice_grade
python -um experiments.dice_scale
```

Regenerate the large-scale timings independently with `python -um experiments.dice_scale export`. This creates aggregate timing and integer separation records. Input generation is outside the clocks. For the original paragraph experiment recover the §HL material and fitted weights first. The acquisition script rebuilds the opening decisions from the frozen forecasts without looking at the grading archive. Scoring verifies each receipt against its recorded hash.

```sh
python -um experiments.dice_trial
shasum -a256 results/dice_{trial,time,adaptive}.csv >DICE-TRIAL.sha256
python -um experiments.dice_grade export
shasum -a256 results/dice_{quality,changes}.csv results/dice_articles.csv.gz >DICE-GRADE.sha256
python -um experiments.dice_scale export
shasum -a256 results/dice_{scale,integer}.csv >DICE-SCALE.sha256
python -um experiments.dice_grade
python -um experiments.dice_scale
```

Exactness here starts with the integer masses. Different hardware can round exponential evaluations differently before that point. The article intervals use seed 83591. One row in the compressed archive represents an article at a particular strength, reader and cut. No answer text or question-level identifiers are needed to reproduce the differences.

## HN. Resolve the remaining contenders

[Plan](DUEL.md) · [Result](evidence/DUEL.md) · [Certificate](THEORY.md#692-recovering-a-close-decision-from-small-neighborhoods). Use the same numerical environment as §HM. The public replay verifies arithmetic consistency of the recorded bills and does not rerun any timers.

```sh
python -m pytest -q tests/test_duel.py tests/test_dice*.py
shasum -c DUEL*.sha256
python -um experiments.duel_trial
```

With the earlier private §HM acquisitions, obtain fresh times with `python -um experiments.duel_trial export`. This also regenerates the two synthetic patterns. Verify the same exact answers against the earlier receipts and compare the methods in deterministic shuffled order. The inputs have no reference answers in this step. Aggregate invoices contain local entries read, including repeat visits, and estimated bytes of prefix tables alone. The rerun checks the analytic answer at every synthetic size.

```sh
shasum -a256 results/duel_{trial,scale,baseline}.csv >DUEL-RESULTS.sha256
python -um experiments.duel_trial
```

## HO. Predict the cost of trimming a passage

[Question](MARGIN.md) · [Evidence](evidence/MARGIN.md) · [Derivation](THEORY.md#693-calculating-support-for-any-cut-with-two-boundary-fields). From `zoom` use the numerical environment in §HI with pybind11 and a C++17 compiler. The public verification reads the anonymous article totals. It does not need the passages or learned weights.

```sh
python -m pytest -q tests/test_margin.py tests/test_margin_grade.py tests/test_windows.py
shasum -c MARGIN*.sha256
python -um experiments.margin_grade verify
```

For the measurements, retain the earlier `tune` and `check` pointer logits, three short crop archives, query and document token streams and the four paid answers at each address (see §BN and §HI). Restrict numerical libraries to one thread. Use the same version of CatBoost as in §HI. Do this in a copy if keeping the measured timing columns.

```sh
python -um experiments.margin_fit
shasum -a256 results/margin_{fit,inputs}.csv output/margin-models.json >MARGIN-FIT.sha256
python -um experiments.margin_grade
shasum -a256 results/margin_{check,errors,articles,risks,widths,contrasts}.csv >MARGIN-CHECK.sha256
python -um experiments.margin_grade verify
```

The timing covers proposal placements and support probabilities once the scores are in memory. The two anonymous article tables allow verification of all 124 choices, nine forecast risks and 28 comparisons. After producing the tables a corruption test showed that an impossible zero **fixed** bill could itself become the supposed lower limit. The current grade checks the absolute range and matching reference totals as well. The original measurements and summaries passed unchanged. The optimizer uses the unrounded bill per resampled collection.

## HP. Choose one excerpt without an answer key

[Plan](IRIS.md) · [Evidence](evidence/IRIS.md) · [Proof](THEORY.md#695-isolating-the-value-of-resolution-at-one-predicted-source). The CPU setup in §HO also covers this study. Public verification needs neither text nor predictor weights. The paired comparisons use the [integer article totals](output/iris-totals.npz) with the axes and grade units in [the grading module](src/iris_grade.py).

```sh
python -m pytest -q tests/test_iris.py tests/test_allowance.py
shasum -c IRIS*.sha256
python -um experiments.iris_grade verify
```

To regenerate the decisions, retain the §HI bag-of-words source predictor and the §HO predictors. Use the same input archives for `check`, `test` and `adv`. In a separate copy run the following, sealing the choices before allowing any paid or grade records.

```sh
python -um experiments.iris_service
shasum -a256 results/iris_{service,actions}.csv >IRIS-SERVICE.sha256
python -um experiments.iris_grade
shasum -a256 results/iris_{summary,frontier,paired}.csv output/iris-totals.npz >IRIS-GRADE.sha256
python -um experiments.iris_grade verify
```

For the three sets there are 131 blocks per budget in all. The comparison uses the full dynamic program on all 393 allocations for the uncertain margins. The optional time column is the generation of all policy choices after feature preparation, including optimizer checks. It is not a request latency. The source observations, width choices by question and grade tables stay local. The aggregate draw seed is 961102.

## HQ. Compare the locations of different question words

[Projection training](GATHER.md) · [Position comparison](GATHER-FIELD.md) · [Results](evidence/GATHER.md) · [Gradient](THEORY.md#696-a-gradient-for-evidence-from-other-words). From `zoom` use the environment in §HI with PyTorch, safetensors, pybind11 and a C++17 compiler. The arithmetic tests include a dense comparison, signed maxima with padding, finite differences of energy and the effect of rounding. The public verification reads the anonymous article statistics.

```sh
python -m pytest -q tests/test_gather*.py tests/test_nearby*.py
shasum -c GATHER*.sha256
python -um experiments.gather_grade verify
```

To regenerate the measurements keep the earlier ninth-layer arrays and candidate rankings from `fit`, `spare`, `extra`, `stress`, `tune`, `check`, `test` and `adv`. The four training sets require the source paragraph labels. The analysis uses the same paid observations and training records as §HI. Use a single CPU thread and the frozen model versions, working in a separate copy for timing. The optional pilot trains only on the first 256 examples, checks the dimensions and does not write the official model.

```sh
python -um experiments.gather_train pilot
python -um experiments.gather_train
shasum -a256 results/gather_{fit,select}.csv output/gather.safetensors >GATHER-FIT.sha256
python -um experiments.gather_fit
shasum -a256 results/gather_{prepare,models}.csv >GATHER-MODELS.sha256
python -um experiments.gather_grade
shasum -a256 results/gather_{timing,articles,summary,paired}.csv >GATHER-GRADE.sha256
python -um experiments.gather_grade verify
```

For the uncalibrated locator order and hard-group definition use prior plus twice the opening signal. The separate vote for the original free quotation also uses the 0.15 peak term. The estimate of when to keep that free quotation is trained conditional on the latter address being the source. Its evaluation is separate from the source-choice measurement. For the article comparisons the seed is 98521. Wordpiece states and document codes stay local. The projection file contains only six small learned arrays.

## HR. Compare stronger ranking at fixed and adaptive depths

[Design](SCOUT.md) · [Results](evidence/SCOUT.md) · [Nested comparisons](THEORY.md#698-when-additional-features-strengthen-the-fixed-comparison)

```sh
python -m pytest -q tests/test_scout*.py tests/test_overtake*.py tests/test_yardstick*.py
shasum -c SCOUT-*.sha256
python -um experiments.scout_grade verify
```

The public check reconstructs all 14,900 rows of the eight comparison tables using the earlier fixed totals, new fixed totals and anonymous adaptive article sums. It requires the public files for TILT, OVERTAKE and YARDSTICK. A fresh acquisition additionally requires the original eight-answer receipts, CPU encoder, the learned models and word features from §HQ, and the token banks in [the preparation plan](SCOUT-PREP.md). The four stages run in order.

```sh
python -um experiments.scout_prepare
python -um experiments.scout_select
python -um experiments.scout_service
python -um experiments.scout_grade
```

Use the published seals as historical receipts. Time fields vary on regeneration. In a separate reproduction checkout update the run-specific input, selection and service seals for the new outputs after checking their structure and deterministic values. The test for changed prices and controls uses the distributed settings. All new fixed prefixes are checked against direct maxima. Only the final command opens the new grade files for this comparison.

## HS. Remove the initial locator from a second estimate

[Fit](RESCUE-FIT.md) · [Plan](RESCUE.md) · [Results](evidence/RESCUE.md) · [Derivation](THEORY.md#699-how-to-turn-off-the-first-locators-influence)

```sh
python -m pytest -q tests/test_rescue*.py tests/test_scout*.py tests/test_gather*.py
shasum -c RESCUE-*.sha256
python -um experiments.rescue_grade verify
```

The replay uses the public SCOUT comparison and its predecessors, sums and receipts. Check the 30,322 derived rows against the released records. The following sequence also needs the full inputs for §HR, including the private word and response banks. Keep new training metadata, elapsed times and action hashes separate and reseal each new output set after checking it before the next stage.

```sh
python -um experiments.rescue_fit
python -um experiments.rescue_select
python -um experiments.rescue_service
python -um experiments.rescue_grade
```

Four classifiers are trained on the original fitting sample. The selection step checks all 144 design outcomes against a sequential reader. Fixed acquisition and charged reading use recorded answers. The all-reply comparison of the probability estimates takes place in grading. Each record in the public stage totals refers to a group of questions.

## HT. Check field precision and the minimum number of observations

[Original question](STRIDE.md) · [Test settings](STRIDE-TEST.md) · [Minimax check](STRIDE-OPTIMAL.md) · [Faster arithmetic](STRIDE-BLOCKS.md) · [Evidence](evidence/STRIDE.md)

Use the ordinary numerical environment and a C++17 compiler with an unsigned 128-bit integer type. The build [disables multiply-add contraction](src/native.py). Keep nearest rounding, subnormals and standard floating-point behavior. The full experiment needs no language model, network connection or corpus. Keep all result changes in a fresh copy for replication. The manageable public replay uses the small direct cases, all recorded probe sequences of the whole traversals, the minimum window sizes and the timing identities.

```sh
shasum -c STRIDE-*.sha256
python -m pytest -q tests/test_strand.py tests/test_strata*.py tests/test_stride*.py
python -um experiments.stride_verify
```

This does not rerun 68.7 billion residuals. The following independent experiment explicitly visits all the positions, including that largest path. Use one numerical CPU thread. Progress appears at the start and end of each path, with a long interval for the last one. Per-size checkpoints go to `tmp/stride`. Larger implicit domains are used only by the local experiment.

```sh
python -um experiments.stride_full
python -um experiments.stride_local
python -um experiments.stride_optimal
python -um experiments.stride_blocks
```

The last two commands check the preceding numerical records by digest before comparing methods. The final script runs all six permutations of the three implementations. Compare answers, counts and coverage. Timing, pressure on shared hardware and the resulting hashes of files containing times can differ. The exact proofs cover the represented inputs under the specified arithmetic. A system with stored word features must pay its own acquisition and memory costs.

## HU. Compare three views of each chapter

[Design](PORTRAIT.md) · [Overlap model](THEORY.md#711-distinguishing-two-chapters-by-exposed-terms) · [Reading process](THEORY.md#712-how-semantic-exposure-changes-a-field) · [Findings](evidence/PORTRAIT.md)

Reuse the previously frozen BookSum assignments and the earlier automatic chapter-matching protocol. No books, synopses or evaluation model are needed for the numerical comparisons.

```sh
python -m pytest -q tests/test_portrait*.py
python -um experiments.portrait_report verify
```

For the full local run, use the book steps above including `python -m experiments.address_data train` to generate the private inputs `output/chapter_terms.cbm` and `output/chapter_terms.npy` on the training volumes. Rebuild the previous chapter evaluation if needed. The public writer manifest records the hashes of these local prerequisites. For a fresh fit with different hashes check what changed before regenerating local manifests. Keep the public originals for comparison.

Use the CPU environment with CatBoost, PyTorch, Transformers and the frozen MiniLM model. Start in an independent copy without the earlier `output/portrait-positions.npz`. The writer refuses to replace an archive. It completes both sets without reading their descriptions. Preserve the staged summaries before proceeding.

```sh
python -um experiments.portrait_write
shasum -a256 output/portrait-positions.npz results/portrait_cost.csv results/portrait_views.csv >PORTRAIT-POSITIONS.sha256
python -um experiments.portrait_judge
shasum -a256 results/portrait_chapters.csv.gz results/portrait_judge.csv >PORTRAIT-GRADES.sha256
python -um experiments.portrait_report
```

The result archive has one set of bit masks per book for every rule and width. Its units are identified by their ordinal in the exact source edition. A separate copy of the source and its unit boundaries is required to recover text. Compare matches, words, coverage, grouping, paired differences and the full-source control. Times can change without altering a selection.

### HV · Protecting part of the earlier account

The [retention test](EMPHASIS.md) compares 21 nested writers at three widths. The public audit requires the earlier PORTRAIT report tables, the two position archives, and the EMPHASIS public code and numeric tables. It does not import fitted estimators or text. The cost and retention totals use the literal word occurrences in the two matching source editions.

```sh
python -m pytest -q tests/test_emphasis*.py
python -um experiments.emphasis_report verify
```

For new predictions, complete A and HU first including the validation **and** test displays from `story_extension`. Check the original chapter alignments and budget configurations. Work in a separate copy with no existing EMPHASIS output archive, contracts or chapter grades. The writer compares every specialist excerpt with its earlier display and compares five other methods with the earlier position archive. It requires the chapter predictors and the private inputs named in `EMPHASIS-LOCAL.sha256`. A separately trained model may have a different file identity. Preserve the original receipts and record the new inputs in the copy before rerunning all dependent stages.

```sh
python -um experiments.emphasis_write
shasum -a256 output/emphasis-positions.npz results/emphasis_contract.csv.gz results/emphasis_{cost,times}.csv >EMPHASIS-MASKS.sha256
python -um experiments.emphasis_judge
shasum -a256 results/emphasis_chapters.csv.gz results/emphasis_judge.csv >EMPHASIS-GRADES.sha256
python -um experiments.emphasis_report
```

The second stage requires the independent MiniLM model. The lexical control counts each unique query stem once and uses $\log((N+1)/(df+0.5))$ on just the displayed text. The chapter file contains numerical scores. The matching contract file records integers for the two different length measures and the future budget checks. The public replay checks the numerical implications of retention. Verifying the addresses against the words requires the source editions.

## HW. Solve a learned equation for answer words

[Plan](FEATHER.md) · [Paired fit](FEATHER-FIT.md) · [Scoring](FEATHER-QUOTE.md) · [Findings](evidence/FEATHER.md)

The public comparison uses article totals for the two solvers and their controls. Use the numerical CPU environment from the retrieval experiments, a C++17 compiler and PyTorch. The native solver is built on demand. No model download is needed for the score replay.

```sh
python -m pytest -q tests/test_feather*.py
python -um experiments.feather_grade verify
```

For the complete experiment first reproduce C, D, HQ and HR, including the original six additional controls and their stored projections. The local base weights are `output/aperture-main.safetensors`. The six projection weights come from the earlier q and d comparisons with flow, local and once variants. Private identifiers, passage arrays and user-supplied editions remain local. Begin with a fresh copy. Keep the public weights and receipts for comparison. Regenerate local input digests if a different fit changes them and record the divergence.

Set one CPU thread as in HQ. Train the two operators separately in the listed order. Every training batch size, seed and optimizer step follows the same schedule. The quote stage needs the earlier article splits and saved pairs from the open-collection experiments, including the first three 10,000-request panels. It rebuilds their nine-layer projections before selecting quotations. Allow working space for seven local forecast archives in `tmp/feather`. The last two stages compare each receipt with its earlier predictions before scoring.

```sh
python -um experiments.feather_train equilibrium
python -um experiments.feather_train step
shasum -a256 results/feather_{equilibrium,step}.csv output/feather-{equilibrium,step}.safetensors >FEATHER-FIT.sha256
python -um experiments.feather_quotes
shasum -a256 results/feather_{openings,compute}.csv >FEATHER-QUOTE.sha256
python -um experiments.feather_grade
shasum -a256 results/feather_{answers,differences}.csv results/feather_articles.csv.gz >FEATHER-RESULTS.sha256
python -um experiments.feather_grade verify
```

Compare numerical checks, fitted parameter counts, source positions and paired differences. Independent training can yield different weights, times and final spans. The panel names `test` and `adv` designate SQuAD development and AdversarialQA.

## HX. Pay for at most one new proposal before buying

[Fit design](DIVIDEND-FIT.md) · [Evaluation design](DIVIDEND.md) · [Findings](evidence/DIVIDEND.md)

For a public replay keep the older fixed-study tables, settings, article totals and certificates through HS. The replay verifies all panel comparisons and the exact fixed-work minima without the source text or per-query model outputs.

```sh
python -m pytest -q tests/test_dividend*.py
python -um experiments.dividend_report verify
```

For the original experiment complete HR, HS and HW including the private quotation archives, training histories, word-match arrays and paid responses. Preserve the assessment action archives before opening the assessment answer keys. Run in an independent copy. Use the CatBoost environment with one CPU thread. Changing upstream fits can change the input digests and requires corresponding new receipts throughout. The design and assessment sets have separate roles.

```sh
python -um experiments.dividend_fit
shasum -a256 results/dividend_fit.csv >DIVIDEND-FIT.sha256
python -um experiments.dividend_select
shasum -a256 output/dividend-settings.json results/dividend_{selection,sweep,calibration,design}.csv >DIVIDEND-SELECT.sha256
python -um experiments.dividend_service
shasum -a256 results/dividend_{actions,service}.csv >DIVIDEND-SERVICE.sha256
python -um experiments.dividend_grade
shasum -a256 results/dividend_{counts,exact}.csv results/dividend_articles.csv.gz >DIVIDEND-GRADES.sha256
python -um experiments.dividend_report
shasum -a256 output/dividend-fixed.json results/dividend_{summary,limits,shares,depths,envelope,intervals,paired,decision}.csv >DIVIDEND-REPORT.sha256
python -um experiments.dividend_report verify
```

The local service experiment reissues decisions against stored replies. Stored elapsed times include replaying many policies and omit the time for the original models to produce their inputs. Repeating this stage cannot measure live speed.

## HY. Ask whether to skip the new quotation

[Design](PLEDGE.md) · [Proof of the limit](THEORY.md#725-exact-lower-work-for-policies-that-may-skip-a-proposal) · [Results](evidence/PLEDGE.md)

Use the CatBoost environment. For the report, keep all public article totals, comparison tables and proofs up to HX. Numeric checks of the earlier paid traces use the public receipts. Full verification at the individual question level requires the earlier private response archives.

```sh
python -m pytest -q tests/test_pledge*.py
python -um experiments.pledge_report verify
```

For the complete experiment, finish HX first. Reuse its exact settings and prepare an independent working copy without earlier model or service files in `tmp/pledge`. The forecast training uses only observed inputs and the preceding model's predicted scores. The service records prices and acquisition logs. The next step checks every saved choice before using the assessment grades.

```sh
python -um experiments.pledge_fit
shasum -a256 results/pledge_fit.csv >PLEDGE-FIT.sha256
python -um experiments.pledge_service
shasum -a256 results/pledge_{service,actions,calibration,bounds}.csv >PLEDGE-SERVICE.sha256
python -um experiments.pledge_grade
shasum -a256 results/pledge_{counts,design}.csv results/pledge_articles.csv.gz >PLEDGE-GRADES.sha256
python -um experiments.pledge_report
shasum -a256 results/pledge_{summary,envelope,intervals,paired,decision,costs,effects}.csv >PLEDGE-REPORT.sha256
python -um experiments.pledge_report verify
```

Check the price units carefully. An entry such as `surplus_50` uses a threshold of 50 thousandths of the opening price. The proposal cost column in the evaluation is a separate assumption. The matched-count alternatives may see a whole batch of predictions before routing. The other rules require no future questions.

## HZ. Connect question and passage in one equation

[Design](JUNCTION.md) · [Numerical test](JUNCTION-READ.md) · [Evidence](evidence/JUNCTION.md)

Use the same CPU environment with Torch, safetensors, pybind11 and the compiler used for the previous path model. Run from `zoom`. These checks do not require individual assessment material.

```sh
python -m pytest -q tests/test_junction*.py
python -um experiments.junction_grade verify
python -um experiments.junction_audit verify
python -um experiments.junction_compare verify
```

For the full paired run finish FEATHER, GATHER and the SCOUT inputs. Use the same one-thread settings, earlier warm start, word arrays, local model caches, native solver and training order. Begin with no target predictions in `tmp/junction` or existing generated model destinations in the new working copy. Grade only after both fits and the entire set of responses are fixed.

```sh
python -um experiments.junction_train coupled
python -um experiments.junction_train exchange
shasum -a256 results/junction_{coupled,exchange}.csv output/junction-{coupled,exchange}.safetensors >JUNCTION-FIT.sha256
python -um experiments.junction_read
shasum -a256 results/junction_{compute,preparation,bounds,batches,first}.csv >JUNCTION-READ.sha256
python -um experiments.junction_grade
shasum -a256 results/junction_{answers,differences}.csv results/junction_articles.csv.gz >JUNCTION-GRADES.sha256
python -um experiments.junction_audit
shasum -a256 results/junction_{numerical,stopping,levels}.csv >JUNCTION-BOUNDS.sha256
python -um experiments.junction_compare
shasum -a256 results/junction_contrasts.csv >JUNCTION-COMPARE.sha256
```

The final comparison adds the one-exchange reader against the original path after inspecting the primary paired comparison. The uncertainty calculation resamples articles, keeping the model weights fixed. Both end-to-end fits would need repetition to measure sensitivity to training seed.

## IA. Separate opening, search and answer choice

[Design](ACCORD.md) · [Results and diagnosis](evidence/ACCORD.md) · [Proof](THEORY.md#729-what-can-change-when-the-final-vote-is-separate)

Use the CatBoost environment. Public verification needs the comparison files through HY and the new receipts, compressed article totals and certificates. The fixed archive has two shared columns followed by 448 alternatives. It retains each word score at its original binary precision.

```sh
python -m pytest -q tests/test_accord*.py
python -um experiments.accord_report verify
python -um experiments.accord_paths verify
```

For the full private run complete HX and HY and start in a working copy with no previous `tmp/accord` decisions. Save the action receipt before opening grades. The path diagnosis was added after the primary comparison. It cannot change any purchase.

```sh
python -um experiments.accord_service
shasum -a256 results/accord_{actions,service}.csv >ACCORD-SERVICE.sha256
python -um experiments.accord_grade
shasum -a256 results/accord_{counts.csv,articles.csv.gz} output/accord-totals.npz >ACCORD-GRADES.sha256
python -um experiments.accord_report
shasum -a256 results/accord_{summary,limits,shares,depths,envelope,costs,intervals,paired,decision}.csv output/accord-fixed.json >ACCORD-REPORT.sha256
python -um experiments.accord_paths
shasum -a256 results/accord_{paths,changes,stages,moves}.csv >ACCORD-PATHS.sha256
```

## IB. Allocate a hard limit on full reads

[Design](CAPACITY.md) · [Results and sample size effects](evidence/CAPACITY.md) · [Proof and resampling](THEORY.md#731-a-single-price-that-enforces-a-queue-budget)

Use the CatBoost environment and a C++17 compiler. The public verification uses the preceding fixed comparison archives, aggregate article data, signed corrections for reallocating the queue on each draw and the new exact certificates. The 27 tests include full expansion of repeated articles on small synthetic queues.

```sh
python -m pytest -q tests/test_capacity*.py
python -um experiments.capacity_report verify
```

For the private run complete IA and start without existing decisions under `tmp/capacity`. Seal the receipts before auditing against the full counterfactual paths. Seal the audit before grading. Reallocation is separate for each original panel even when computing a pooled result. Regenerating the signed corrections needs the full paths.

```sh
python -um experiments.capacity_service
shasum -a256 results/capacity_{actions,rounds,batches,service,fixed}.csv >CAPACITY-SERVICE.sha256
python -um experiments.capacity_validate
shasum -a256 results/capacity_audit.csv >CAPACITY-AUDIT.sha256
python -um experiments.capacity_grade
shasum -a256 results/capacity_{counts.csv,paths.csv,articles.csv.gz} output/capacity-{totals,shifts}.npz >CAPACITY-GRADES.sha256
python -um experiments.capacity_report
shasum -a256 results/capacity_{summary,limits,shares,depths,intervals,decision,paired,envelope,frozen,stages}.csv output/capacity-fixed.json >CAPACITY-REPORT.sha256
```

## IC. Replace the first reader and its uncertainty estimate

[Design](CONDUIT.md) · [Study](evidence/CONDUIT.md) · [Proof](THEORY.md#734-using-a-distribution-of-answer-spans-as-an-uncertainty-measurement)

Use IB for the previous fixed menu and queue comparison. The public check needs article totals, collapsed queue adjustments and exact certificates. The 35 tests include exhaustive normalized span probabilities, integrity checks, enforcing the one-address observation limit, explicit replication of queue copies and the two orders of changing reader components.

```sh
python -m pytest -q tests/test_conduit*.py
python -um experiments.conduit_report verify
```

Complete the one-exchange reader in HZ and prepare the earlier queues through IB. The full run uses the PyTorch and CatBoost environment on one CPU thread. Start without earlier responses under `tmp/conduit`. The service uses the known proposal at each requested location. The complete paid paths are opened only after the new decisions are sealed. The two diagnostic substitutions are charged for the second proposal wherever they stop.

```sh
python -um experiments.conduit_read
shasum -a256 results/conduit_openings.csv >CONDUIT-READ.sha256
python -um experiments.conduit_fit
shasum -a256 results/conduit_fit.csv >CONDUIT-FIT.sha256
python -um experiments.conduit_service
shasum -a256 results/conduit_{service,actions,batches,rounds}.csv >CONDUIT-SERVICE.sha256
python -um experiments.conduit_validate
shasum -a256 results/conduit_audit.csv >CONDUIT-AUDIT.sha256
python -um experiments.conduit_grade
shasum -a256 results/conduit_{counts.csv,paths.csv,calibration.csv,exact.csv,moves.csv,articles.csv.gz} output/conduit-shifts.npz >CONDUIT-GRADES.sha256
python -um experiments.conduit_report
shasum -a256 results/conduit_{summary,limits,shares,free,decision,intervals,paired,envelope,effects,transitions,stages}.csv output/conduit-fixed.json >CONDUIT-REPORT.sha256
```

## ID. Reduce synchronization and check speculative purchases

Read the [concurrency plan](RELEASE.md), [two proofs](THEORY.md#736-what-can-still-be-spent-on-one-question) and [outcome](evidence/RELEASE.md). The public comparison uses only manifests, the original decisions and round totals. It recomputes the counts, budget, correction limits, retained fingerprints and totals. No question text or individual model output is needed.

```sh
shasum -c RELEASE*.sha256
python -m experiments.release_replay
python -m pytest -q tests/test_release.py
```

For the causal experiment, complete IC and keep the original private caches. In a separate checkout after verifying the released files, run the design panel, the five comparison queues and the report. The resulting CSVs include measured seconds and will have different hashes. Use a fresh manifest for replay after any regeneration. The recorded full-output checks and ordered masks use the exact same fixed-response archive, which is essential to the statement proved here.

```sh
python -m experiments.release_service pilot
python -m experiments.release_service
shasum -a 256 results/release_{bounds,waves,schedule,repair}.csv > RELEASE-RESULTS.sha256
python -m experiments.release_replay export
```

## IE. Compute proposal statistics from moving sums

[Plan](FAST-QUOTE.md) · [Measurements](evidence/FAST-QUOTE.md) · [Derivation](THEORY.md#738-uncertainty-around-the-best-span-without-the-full-table)

The tests use synthetic paths, changing window lengths, ties and independent dense solves. The one-exchange factorization test requires MLX. The compiled statistics use the same local build mechanism as the path solver.

```sh
shasum -c FAST-QUOTE*.sha256
python -m pytest -q tests/test_quote_stats.py tests/test_fast_quote.py
```

To regenerate the timing data, retain the models and private design inputs through IC. Use one numerical thread for the host comparison. As in earlier timing tests, verify the released hashes before writing new times in a separate checkout. The first command checks the regenerated scores and stores the corresponding input rows and logits under `tmp/fast_quote`. Renew the local timing receipt before the network comparison.

```sh
python -m experiments.fast_quote_data
shasum -a 256 results/fast_quote_{source,time,statistics}.csv > FAST-QUOTE-STATS.sha256
python -m experiments.fast_quote_device cpu
python -m experiments.fast_quote_device
shasum -a 256 results/fast_quote_gpu_{solves,times,setup,impact}.csv > FAST-QUOTE-GPU.sha256
```

To audit the published times and reconstruct the solver choice on the original receipts without MLX, models or input strings, run the commands below. The replay checks every randomized slot, work count, reported median and path bound in the public tables. The direct calculation is needed to verify each state and individual source coordinate.

```sh
python -m experiments.fast_quote_replay
python -m pytest -q tests/test_fast_quote_replay.py
```

## IF. Time a complete allocation and its strongest competitors

[Plan](QUEUE-LIVE.md) · [Component limits](THEORY.md#740-a-necessary-improvement-for-an-end-to-end-target) · [Nine decision checks](results/queue_live_parity.csv)

Verify the available releases first. The unit tests generate independent inputs. The interface rehearsal runs with three freshly built indexes on the host. It requires the private models and earlier observations through IC, plus the 432-question design decisions in the [transfer study](SQUADSHIFTS.md). It checks all fourteen deliveries and their bills without treating its times as results. The older service in `experiments.queue_live` is separate. Its result files remain unchanged.

```sh
shasum -c QUEUE-LIVE*.sha256
python -m pytest -q tests/test_queue_budget.py tests/test_queue_receipts.py
python -m experiments.queue_live_parity
python -m experiments.queue_live_run cpu
python -m experiments.queue_live_grade cpu
```

## IG. Score insertions and distinguish chapters

[Study question](DISTINCTION.md) · [Selection before scoring](DISTINCTION-MENU.md) · [Word gains](THEORY.md#742-joining-two-ordered-matches-with-a-short-table) · [Competition](THEORY.md#743-the-cost-of-attracting-another-chapters-reader)

Run the public checks from the study directory. These read numeric scores and position receipts for chapters, including the comparison to the earlier EMPHASIS grades. They require neither the books nor fitting a new network.

```sh
shasum -c DISTINCTION*.sha256 SPLICE*.sha256
python -m pytest -q tests/test_distinction*.py tests/test_splice.py
python -m experiments.distinction_report val
python -m experiments.distinction_report test
python -m experiments.splice
```

For new measurements prepare the sources, book splits, fitted teachers and masks through HU and HV first. Check the local model hashes. Keep the published files separately. The writer and judge require unused paths for their respective position archives and compressed grades. Regenerate the local receipts in the same order as the measurements. The three fitted students and example tables stay in `tmp/distinction`. Code compilation, the [comparison of marginal scores](SPLICE.md) and evaluation use the study Python environment with one numerical thread. The MiniLM weights are required only for the judge.

```sh
python -m experiments.distinction_fit data
shasum -a 256 results/distinction_{training,chapters_fit,margins}.csv >DISTINCTION-DATA.sha256
python -m experiments.distinction_fit fit
shasum -a 256 results/distinction_fit.csv >DISTINCTION-FIT.sha256
python -m experiments.splice run
shasum -a 256 results/splice_{cases,times,summary}.csv >SPLICE-RESULTS.sha256
python -m experiments.splice
```

Use validation before test. The loop below freezes the entire 19-book choice and the direct comparator before producing any new test display. It uses Bash or Zsh brace expansion. Earlier experiments had already studied these same books.

```sh
set -e
for part in val test
do
  tag=$(printf '%s' "$part" | tr '[:lower:]' '[:upper:]')
  p="results/distinction_${part}_"
  python -m experiments.distinction_write "$part"
  shasum -a 256 "output/distinction-$part.npz" "$p"{cost,times,potential}.csv "$p"contract.csv.gz >"DISTINCTION-$tag-POSITIONS.sha256"
  python -m experiments.distinction_judge "$part"
  shasum -a 256 "$p"grades.csv.gz "$p"judge.csv >"DISTINCTION-$tag-GRADES.sha256"
  python -m experiments.distinction_report "$part" export
  if [ "$part" = val ]
  then
    shasum -a 256 output/distinction-choice.json >DISTINCTION-CHOICE.sha256
  fi
  shasum -a 256 "$p"{books,audit,summary,contrasts,goals,changes}.csv >"DISTINCTION-$tag-REPORT.sha256"
  python -m experiments.distinction_report "$part"
done
```

## IH. Predict chapter descriptions and choose an order of budgets

[Question](VOICE.md) · [Fitting](VOICE-FIT.md) · [Choice rule](VOICE-MENU.md) · [Derivative](THEORY.md#745-how-a-change-in-attention-moves-a-chapters-direction) · [Balanced probabilities](THEORY.md#746-which-changes-in-a-books-retrieval-scores-should-cost-nothing)

Inspect available receipts and run the numerical, stopping and reporting tests. The fitting tests require CPU PyTorch. The test collector skips these when that optional dependency is absent. The balance tests compare finite differences, changes of row and column origin, the two log score bounds and the tangent field on the constrained set.

```sh
shasum -c VOICE*.sha256
python -m pytest -q tests/test_voice*.py
```

For new runs complete IG including its independent grades, the frozen teachers, the private editions and both local encoders. Use a separate working copy for new receipts. Retain the same BGE model and tokenizer through both stages. Use one numerical thread. The encoding script can resume its own content-checked partial arrays in `tmp/voice`. The forecast network and all vectors stay local. The displayed positions can be checked against the exact source addresses from IG.

```sh
python -m experiments.voice_encode pilot
python -m experiments.voice_encode run
shasum -a 256 results/voice_{weights,encoding}.csv >VOICE-ARRAYS.sha256
python -m experiments.voice_fit pilot
python -m experiments.voice_write pilot
python -m experiments.voice_fit run
shasum -a 256 results/voice_{features,fit,model}.csv >VOICE-FIT.sha256
```

Write one panel, seal the positions, then open its descriptions. The writer and judge expect unused output paths. Freeze the choices on validation before writing the test panel. For a replay of published grades and the book resampling calculations alone, run the two `voice_report` commands without `export` after both sets of receipts are available. Model weights and the source text are unnecessary for that replay.

```sh
set -e
for part in val test
do
  tag=$(printf '%s' "$part" | tr '[:lower:]' '[:upper:]')
  p="results/voice_${part}_"
  python -m experiments.voice_write "$part"
  shasum -a 256 "output/voice-$part.npz" "$p"{cost,rounds}.csv "$p"contract.csv.gz >"VOICE-$tag-POSITIONS.sha256"
  python -m experiments.voice_judge "$part"
  shasum -a 256 "$p"grades.csv.gz "$p"judge.csv >"VOICE-$tag-GRADES.sha256"
  python -m experiments.voice_report "$part" export
  if [ "$part" = val ]
  then
    shasum -a 256 output/voice-choice.json >VOICE-CHOICE.sha256
  fi
  shasum -a 256 "$p"{books,audit,retention,summary,contrasts,goals,changes,direct}.csv >"VOICE-$tag-REPORT.sha256"
  python -m experiments.voice_report "$part"
done
```

The [secondary comparison](evidence/VOICE.md) was added after the primary report. It uses only the public per-book rows and the earlier pair of fixed choices. Run `python -m experiments.voice_secondary` to check those 1,296 rows. To create them in a separate run, use `python -m experiments.voice_secondary export` after the two report seals above.

## II. Query a continuous change of attention

[Plan](ORIENT.md) · [Moment equation](THEORY.md#749-what-a-finite-set-of-directions-says-about-a-continuum-of-requests) · [Unseen directions](THEORY.md#750-how-much-can-an-unseen-direction-change-the-winning-chapter) · [Direct comparison](THEORY.md#751-what-can-a-direct-interpolation-guarantee)

```sh
shasum -c ORIENT*.sha256
python -m pytest -q tests/test_orient*.py
```

Use IH for the fixed source units, writer and forecasts. For a rehearsal use `python -m experiments.orient_read pilot` after both fitting and writing pilots in IH. It uses two training volumes only. For each panel build the private memories from its source and forecasts first. Only the next command introduces the queries. The compact binary records are separate from the complete memory used by the verifier. Their published sizes and checksums identify the actual numerical payloads.

```sh
set -e
for part in val test
do
  tag=$(printf '%s' "$part" | tr '[:lower:]' '[:upper:]')
  p="results/orient_${part}_"
  python -m experiments.orient_build "$part"
  shasum -a 256 "$p"records.csv >"ORIENT-$tag-RECORDS.sha256"
  python -m experiments.orient_read "$part"
  shasum -a 256 "$p"{answers,profiles,prefix}.csv.gz "$p"{questions,times}.csv >"ORIENT-$tag-REQUESTS.sha256"
  python -m experiments.orient_report "$part" export
  shasum -a 256 "$p"{summary,limits,books,depth,settings,frontier,clock}.csv >"ORIENT-$tag-REPORT.sha256"
  python -m experiments.orient_report "$part"
done
```

The last command per split also runs from the public numeric tables when available. It checks every request setting, charge for each new projection, early exit and fallback count. A new measurement of the actual timing requires the local arrays, C++ extension and the same machine conditions.

## IJ. Certify the chapter throughout an interval

[Question](BEND.md) · [Methods and controls](BEND-TEST.md) · [Enclosure](THEORY.md#755-a-certificate-for-every-setting-of-one-control)

Use the same CPU environment and one numerical thread as IH and II. The [binary record](src/bend.py) contains no identifier for a question. The [native reader](native/bend.cpp) receives the basis and the scalar curves. The independent [checks](src/bend_reader.py) also need the unit vectors of the source. These remain local. Test the procedure on generated data first. The training rehearsal additionally needs the two training books and the fitting rehearsal of IH.

```sh
shasum -c BEND*.sha256
python -m pytest -q tests/test_bend*.py
python -m experiments.bend_read pilot
```

Complete IH and II first. Each request uses its original description vector and the same setting as II. The direct interpolation controls receive the same held-out requests. In a separate working copy for a fresh numerical run, update the local measurement checksums when timings change.

```sh
set -e
for part in val test
do
  tag=$(printf '%s' "$part" | tr '[:lower:]' '[:upper:]')
  p="results/bend_${part}_"
  python -m experiments.bend_build "$part"
  shasum -a 256 "$p"records.csv >"BEND-$tag-RECORDS.sha256"
  python -m experiments.bend_read "$part"
  shasum -a 256 "$p"{points,paths,leaves,rasters,levels,uniform}.csv.gz "$p"times.csv >"BEND-$tag-REQUESTS.sha256"
  python -m experiments.bend_report "$part" export
  shasum -a 256 "$p"{points_summary,limits,books,paths_summary,levels_summary,uniform_summary,raster_summary,settings,clock,prices,repeat}.csv >"BEND-$tag-REPORT.sha256"
  python -m experiments.bend_report "$part"
done
```

The last command per split also checks the released numerical tables alone. The leaves use integer endpoints from 0 to 32,768. Divide by 8,192 to recover the attention setting. Chapters start at one. Winner zero means the interval is unresolved. When looking up a setting at a shared endpoint, prefer the interval to the right except at the upper limit. The verification probes test both adjacent closed intervals.

## IK. Predict all required sections of a story

[Study](FABLE.md) · [Reading budgets](FABLE-READ.md) · [Training and choices](FABLE-FIT.md) · [Grading](FABLE-TEST.md) · [Derivation](THEORY.md#756-representing-required-passages-as-a-flow)

Use one CPU thread and the build environment above. Keep the archived results unchanged. The numeric checks include exact small cases for the [compiled solver](native/fable.cpp), the finite-time path integral, the attention to each candidate and the independent display option. The tests and replay do not require a trained model. To replay a completed grade panel use the corresponding `fable_report` command below without `export`. The remaining commands are for a fresh working copy where the corresponding derived tables, display files and choice do not already exist. Recompute any hashes affected by new timings or serialization as each stage completes.

```sh
shasum -c FABLE*.sha256
python -m pytest -q tests/test_fable*.py
```

The local regeneration run requires CPU PyTorch, Transformers and the same BGE and MS MARCO MiniLM L6 weights used in the other evidence studies. Fitting used LightGBM 4.7.0. On macOS supply the OpenMP runtime as for the other LightGBM experiments. The data importer downloads the pinned [FairytaleQA archive](https://github.com/uci-edu/FairytaleQAData/tree/a24ddc17364666b7c13a425b9970c87368b03417) if missing. All source material and trained models stay under `tmp/fable`. The two encoder pilots use two fitting stories and the model pilots use eight. No validation grade is required for these steps.

```sh
set -e
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python -m experiments.fable_data
shasum -a 256 tests/test_fable_data.py experiments/fable_data.py results/fable_data.csv > FABLE-DATA.sha256
for engine in bge msmarco
do
  tag=$(printf '%s' "$engine" | tr '[:lower:]' '[:upper:]')
  python -m experiments.fable_encode "$engine" pilot
  python -m experiments.fable_encode "$engine"
  shasum -a 256 "results/fable_$engine.csv" >"FABLE-$tag.sha256"
done
for budget in word dense joint
do
  tag=$(printf '%s' "$budget" | tr '[:lower:]' '[:upper:]')
  python -m experiments.fable_fit "$budget" pilot
  python -m experiments.fable_fit "$budget" fit
  python -m experiments.fable_fit "$budget" check
  shasum -a 256 results/fable_"$budget"_{prep,fit,scores}.csv >"FABLE-$tag-FIT.sha256"
done
```

Each information budget is self-contained. In the recorded run the first two fitting and validation display calculations could proceed as soon as their own inputs were ready. The labels enter only after **all three** displays for the split have been saved and sealed. No downstream score is used to choose the representation of the test panel. Every position array gives three section masks per question and method, in the order defined in [the menu](src/fable_view.py).

```sh
for part in val test
do
  p=$(printf '%s' "$part" | tr '[:lower:]' '[:upper:]')
  for budget in word dense joint
  do
    tag=$(printf '%s' "$budget" | tr '[:lower:]' '[:upper:]')
    stem=fable_"$budget"_"$part"
    python -m experiments.fable_display "$budget" "$part"
    shasum -a 256 "output/$stem.npz" results/"$stem"_{views,solver}.csv >"FABLE-$tag-$p-VIEWS.sha256"
    if [ "$part" = test ]
    then
      python -m experiments.fable_display "$budget" time
      shasum -a 256 "results/${stem}_time.csv" >"FABLE-$tag-TIME.sha256"
    fi
  done
  python -m experiments.fable_grade "$part"
  shasum -a 256 "results/fable_${part}_grades.csv.gz" >"FABLE-$p-GRADES.sha256"
  python -m experiments.fable_report "$part" export
  if [ "$part" = val ]
  then
    shasum -a 256 output/fable-choice.json > FABLE-CHOICE.sha256
    shasum -a 256 results/fable_val_{summary,contrasts,goals,work,budgets}.csv > FABLE-VAL-REPORT.sha256
  else
    shasum -a 256 results/fable_test_{summary,contrasts,goals,work,budgets,clock}.csv > FABLE-TEST-REPORT.sha256
  fi
  python -m experiments.fable_report "$part"
done
```

## IL. Compare resolutions on 100 books

[Plan](GUTEN.md) · [Writer](GUTEN-READ.md) · [Equation](GUTEN-FIELD.md) · [Numerical results](evidence/GUTEN-FIELD.md)

Use the main environment with a single numerical thread and the build tools above. The recount needs just the committed numeric tables. Changing the timestamps of the source may cause the local extension to rebuild. Run the rest in a fresh tree with no published output tables of the same name. Update the checksums of any new measurements in that copy. The source loader obtains both pinned Parquet files if absent, verifies the bytes and reads just the sources, passage order and unlabeled requests. Keep `tmp/guten` and `tmp/fable/sources` private. For this part there is no need to run an encoder.

```sh
shasum -c GUTEN*.sha256
python -m pytest -q tests/test_guten*.py
python -m experiments.guten_sampling
```

```sh
python -m experiments.guten_data
shasum -a 256 experiments/guten_data.py tests/test_guten_data.py results/guten_data.csv > GUTEN-DATA.sha256
python -m experiments.guten_field trial
python -m experiments.guten_field
shasum -a 256 results/guten_field.csv results/guten_clock.csv > GUTEN-PEAKS.sha256
python -m experiments.guten_sampling export
python -m experiments.guten_sampling
```

For the optional BGE controls obtain the pinned `bge` model in [the fetch script](experiments/fetch.py). Each book has a separate digest and a private receipt. An interrupted writer verifies previously completed books before continuing. For a planned pause at a boundary create an empty `tmp/guten/hold` file. The writer exits with status 3 at the next book. Clear that marker to continue. Numerical comparisons use the same local checkpoints for all methods. Passage encoding and neighborhood encoding times are reported separately.

```sh
python -m experiments.guten_encode trial
python -m experiments.guten_encode
shasum -a 256 results/guten_bge.csv > GUTEN-BGE.sha256
```

## IM. Verify a chapter at a single setting in two passes

[Plan](CONE.md) · [Decision](CONE-TEST.md) · [Calculation](THEORY.md#767-comparing-two-normalized-responses-without-separately-bounding-their-lengths) · [Results](evidence/CONE.md)

The tests and summary replays use the primary environment and public measurements. Use one numerical thread. The compiled extension is built on demand.

```sh
shasum -c CONE*.sha256
python -m pytest -q tests/test_cone*.py
python -m experiments.cone_report val
python -m experiments.cone_report test
```

To repeat all projections, finish [the interval run](#ij-certify-the-chapter-throughout-an-interval) in a fresh copy first. Keep the corresponding local indexed books, vectors and records. Use the same variables, compiler and thread settings. In that copy set aside published CONE measurement and choice files and re-create the receipts. Timing may choose a different basis size. The test reads the chosen setting from validation, including the second choice by projection count.

```sh
python -m experiments.cone_read val
shasum -a 256 results/cone_val_{records,times}.csv results/cone_val_points.csv.gz > CONE-VAL-READ.sha256
python -m experiments.cone_report val export
shasum -a 256 output/cone-choice.json > CONE-CHOICE.sha256
shasum -a 256 results/cone_val_{summary,comparison}.csv > CONE-VAL-REPORT.sha256
python -m experiments.cone_read test
shasum -a 256 results/cone_test_{records,times,stress}.csv results/cone_test_points.csv.gz > CONE-TEST-READ.sha256
python -m experiments.cone_report test export
shasum -a 256 results/cone_test_{summary,comparison,checks}.csv > CONE-TEST-REPORT.sha256
```

## IN. Read first mentions in order

[Study](GLIMPSE.md) · [Position index](GLIMPSE-WRITE.md) · [Fitting](GLIMPSE-FIT.md) · [Timing](GLIMPSE-LIVE.md) · [Results](evidence/GLIMPSE.md)

Use the main Python environment, one numerical thread and the build tools above. Reproduce the comparisons from the public numerical files without loading a novel.

```sh
shasum -c GLIMPSE*.sha256
python -m pytest -q tests/test_glimpse*.py
python -m experiments.glimpse_report val
python -m experiments.glimpse_report test
python -m experiments.glimpse_timing
```

For new fits and timings, use a fresh copy. Prepare the aligned editions and descriptions as in [the book study](STORY.md). Verify the earlier shared predictor, controls and chapter terms. In the copy set aside the old GLIMPSE measured files and their manifests. Keep the scripts, method protocols and history. Use the same seeds and a single numerical thread. The compiler builds the Python extensions on first use. Current scripts require Python 3.11 or later. These stages retain books, dictionaries, locations and prompts only locally.

```sh
shasum -c ADDRESS_SELECTION.sha256 RECOGNITION_SELECTION.sha256 GLIMPSE-HISTORY.sha256
python -m experiments.glimpse_build
shasum -a 256 results/glimpse_books.csv > GLIMPSE-BOOKS.sha256
python -m experiments.glimpse_fit
shasum -a 256 output/glimpse-fits.npz results/glimpse_{prep,fit}.csv > GLIMPSE-MODELS.sha256
for part in val test
do
  tag=$(echo "$part" | tr '[:lower:]' '[:upper:]')
  python -m experiments.glimpse_score "$part"
  shasum -a 256 results/glimpse_"$part"_scores.csv.gz > "GLIMPSE-$tag-SCORES.sha256"
  python -m experiments.glimpse_report "$part" export
  if [ "$part" = val ]
  then
    shasum -a 256 results/glimpse_val_{trials,fixed,contrasts,adaptive,conditions,prices,paired,books,grid}.csv > GLIMPSE-VAL-REPORT.sha256
    shasum -a 256 output/glimpse-choice.json > GLIMPSE-CHOICE.sha256
  else
    shasum -a 256 results/glimpse_test_{trials,fixed,contrasts,adaptive,conditions,prices,paired,books}.csv > GLIMPSE-TEST-REPORT.sha256
  fi
done
python -m experiments.glimpse_live trial
python -m experiments.glimpse_live
shasum -a 256 results/glimpse_live_{arithmetic,times,checks,setup}.csv > GLIMPSE-LIVE.sha256
python -m experiments.glimpse_timing export
shasum -a 256 results/glimpse_live_{clock,numeric,ends}.csv > GLIMPSE-CLOCK.sha256
```

## IO. Replay early decisions

[Protocol](GLIDE.md) · [Outcomes](evidence/GLIDE.md)

Use the same main Python environment as §IN with one numerical thread. The numerical replay does not require the books or fitted models.

```sh
shasum -c GLIDE*.sha256 GLIMPSE-{CHOICE,TEST-SCORES,VAL-SCORES}.sha256
python -m pytest -q tests/test_glide*.py
python -m experiments.glide_routes val
python -m experiments.glide_routes test
python -m experiments.glide_timing
```

To select again and remeasure, set aside the old GLIDE choices and results with their manifests in a fresh copy. Use the same input files, readers and fits as §IN. Choose on validation before replaying test. Both live runs require the local books.

```sh
python -m experiments.glide_routes val export
shasum -a256 results/glide_val_{fixed,summary,stages,paired,books,menu}.csv >GLIDE-VAL.sha256
shasum -a256 output/glide-choice.json >GLIDE-CHOICE.sha256
python -m experiments.glide_routes test export
shasum -a256 results/glide_test_{fixed,summary,stages,paired,books}.csv >GLIDE-TEST.sha256
python -m experiments.glide_live trial
python -m experiments.glide_live
shasum -a256 results/glide_live_{answers,costs,setup}.csv >GLIDE-LIVE.sha256
python -m experiments.glide_timing export
shasum -a256 results/glide_live_clock.csv >GLIDE-CLOCK.sha256
```

## IP. Price perfect stopping information

[Limit study](CREST.md) · [Outcomes](evidence/CREST.md)

No GPU or original material is needed for the public arithmetic check. It rebuilds each pooled envelope from anonymous within-story increments. It also checks totals for the two quotas and consistency of the cap sweep. It cannot recompute the individual forecast choices or cheapest human corrections from the published totals.

```sh
shasum -c CREST*.sha256
python -Sm experiments.crest_replay
python -m pytest -q tests/test_crest.py
```

To rederive those quantities, retain the private files and frozen fits of §GM, with archived labels and trajectories in the same environment. Run in a copy with the old CREST trial results set aside.

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$GEN" -m pytest -q tests/test_crest*.py
"$GEN" -um experiments.crest_limits
shasum -a256 results/crest_{books,depths,grades,checks,calibration,summary,frontier}.csv > CREST-TRIAL.sha256
python -Sm experiments.crest_replay
```

## IQ. Select among seven early forecasts

[Plan](COUNCIL.md) · [Findings](evidence/COUNCIL.md)

The public replay only needs NumPy, Python and the committed numerical inputs. It rebuilds 114 fixed and 42 adaptive totals, 126 equal-cost comparisons, 54 paired effects and three price intervals. The private rebuild also needs the training and development trajectories in §§GM and IP.

```sh
shasum -c COUNCIL*.sha256
python -m experiments.council_results
```

For the private rebuild use a clean copy without the old COUNCIL numerical outputs, selected settings, study data manifests or fitted voter files. Preserve the code, protocol and original velocity files. All new individual paths and coefficients in `tmp/folio/council` stay local. Select and reproduce the decisions on validation before testing.

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$GEN" -m pytest -q tests/test_council*.py
"$GEN" -um experiments.council_inputs train
shasum -a256 results/council_train{,_check}.csv >COUNCIL-TRAIN.sha256
"$GEN" -um experiments.council_fit
shasum -a256 results/council_fit.csv results/council_val.csv >COUNCIL-FIT.sha256
shasum -a256 results/council_choice.json >COUNCIL-CHOICE.sha256
"$GEN" -um experiments.council_deploy val
"$GEN" -um experiments.council_inputs test
shasum -a256 results/council_test{,_check}.csv >COUNCIL-TEST.sha256
"$GEN" -um experiments.council_deploy test
shasum -a256 results/council_test_{books,stages,potential}.csv >COUNCIL-OBSERVATIONS.sha256
python -um experiments.council_results export
shasum -a256 results/council_test_{summary,fixed,effects,ratios}.csv >COUNCIL-RESULTS.sha256
```

## IR. Replay the 39 sessions that change class

First reproduce the [selected sessions](STABLE-RISK.md) from the generation experiment in this guide. Then use the main environment. The public check needs only the numerical tables for those 39 sessions. It replays every schedule and accounting identity, checks denominators and runs the descriptive stratified paired resampling with seed 325627.

```sh
python -m pytest -q tests/test_stable_risk*.py
shasum -c STABLE-RISK.sha256 STABLE-RISK-REPLAY-CODE.sha256
python -um experiments.stable_risk_replay export
python -um experiments.stable_risk_replay
shasum -a256 results/stable_risk_pairs.csv >STABLE-RISK-PAIRS.sha256
```

## IS. Time the compiled string-to-chapter service

After §§IN and IO, retain every method and rule, use one numerical thread and record [warm and cold spelling passes](GLIDE-FAST.md). The native module includes the original chapter updates. While verifying a published copy, omit the live runs and use the final read-only replay. A new measurement needs its own set of checksums.

```sh
python -m pytest -q tests/test_glide*.py
shasum -c GLIDE-FAST-PLAN.sha256 GLIDE-FAST-SERVICE.sha256 GLIDE-FAST-REPORT.sha256
python -um experiments.glide_fast trial
python -um experiments.glide_fast
shasum -a256 results/glide_fast_{answers,costs,setup,phases}.csv >GLIDE-FAST-LIVE.sha256
python -um experiments.glide_profile export
python -um experiments.glide_profile
shasum -a256 results/glide_fast_{clock,pieces}.csv >GLIDE-FAST-CLOCK.sha256
```

## IT. Vary the vocabulary while reading a description

Complete §§IN, IO and IS. Keep the original chapter indexes private. [GLINT](GLINT.md) reuses the fitted readers, with [one clarification about spelling](GLINT-STEMS.md). To replay the calculations from published scores, omit the recording, live runs and all `export` flags. The cost sweeps and quality comparisons use anonymous score files. A clean run should create its own choice and output files without replacing the originals.

```sh
python -m pytest -q tests/test_glint*.py
shasum -c GLINT-{PLAN,GRID,RECORD,ANALYSIS,SERVICE,DRIVER,CLOCK-CODE}.sha256
python -um experiments.glint_record val
shasum -a256 results/glint_val_scores.csv.gz >GLINT-VAL-SCORES.sha256
python -um experiments.glint_routes val export
python -um experiments.glint_routes val
shasum -a256 results/glint_val_{menu,fixed,summary,books}.csv >GLINT-VAL.sha256
shasum -a256 output/glint-choice.json >GLINT-CHOICE.sha256
python -um experiments.glint_record test
shasum -a256 results/glint_test_scores.csv.gz >GLINT-TEST-SCORES.sha256
python -um experiments.glint_routes test export
python -um experiments.glint_routes test
shasum -a256 results/glint_test_{fixed,summary,books}.csv >GLINT-TEST.sha256
python -um experiments.glint_live trial
python -um experiments.glint_live
shasum -a256 results/glint_live_{answers,costs,setup}.csv >GLINT-LIVE.sha256
python -um experiments.glint_timing export
python -um experiments.glint_timing
shasum -a256 results/glint_live_clock.csv >GLINT-CLOCK.sha256
```

## IU. Transfer to four new collections

[Before testing](SQUADSHIFTS.md) · [Results and diagnostics](evidence/SQUADSHIFTS.md) · [Release and license](https://modestyachts.github.io/squadshifts-website/) · [Choice of unit](results/squadshifts_inputs.csv)

The public replay reads numeric totals, resampled changes and short certificates. It needs no device, weights, text or network. It checks all five mixture optima, the four eligibility tests and the resampled competitors. Timing summaries for the different purchase schedules are separate. Individual responses are private.

```sh
shasum -c SQUADSHIFTS*.sha256 RELEASE*.sha256
python -m pytest -q tests/test_squadshifts*.py
python -m experiments.squadshifts_report verify
python -m experiments.release_replay shift
```

To regenerate the underlying observations, use a fresh working directory with the earlier private inputs through IC and their matching digests. The download checks each original file. The menu comparison regenerates earlier methods before asking the new questions. Run the new collection capture on an MLX device. Its 128-question pilot uses the old development set. Use one numerical host thread and the same weights throughout. The following zsh function refreshes only the explicitly named local output files from a previous manifest, using a temporary file before replacing a local copy. Always check published files before rerunning a measurement.

```sh
refresh_vectorai_receipt() {
    python - "$1" <<'PY'
from pathlib import Path
import hashlib, sys
p = Path(sys.argv[1] + ".sha256")
files = [line.split("  ", 1)[1] for line in p.read_text().splitlines()]
text = "".join(hashlib.sha256(Path(v).read_bytes()).hexdigest() + "  " + v + "\n" for v in files)
part = p.with_suffix(".updated")
part.write_text(text)
part.replace(p)
PY
}
python -m experiments.squadshifts_data fetch
python -m experiments.squadshifts_data
python -m experiments.squadshifts_data verify
python -m experiments.squadshifts_parity
refresh_vectorai_receipt SQUADSHIFTS-PARITY
python -m experiments.squadshifts_capture pilot
refresh_vectorai_receipt SQUADSHIFTS-PILOT
python -m experiments.squadshifts_capture
refresh_vectorai_receipt SQUADSHIFTS-CAPTURE
python -m experiments.squadshifts_open
refresh_vectorai_receipt SQUADSHIFTS-OPEN
python -m experiments.squadshifts_service
refresh_vectorai_receipt SQUADSHIFTS-SERVICE
python -m experiments.squadshifts_validate
refresh_vectorai_receipt SQUADSHIFTS-AUDIT
python -m experiments.squadshifts_grade
refresh_vectorai_receipt SQUADSHIFTS-GRADES
python -m experiments.squadshifts_report
refresh_vectorai_receipt SQUADSHIFTS-RESULTS
python -m experiments.squadshifts_report verify
python -m experiments.release_service shift
refresh_vectorai_receipt RELEASE-SHIFT
python -m experiments.release_replay shift export
python -m experiments.release_replay shift
```

Tests on fresh outputs retain all four domains, correct source coordinates and the original question order after deduplication. Re-estimating the costs of live decisions at different numerical precision is another experiment. The public verification cannot recreate private model calls.

## IV. Time the entire one-read queue

[Trial](QUEUE-LIVE.md) · [Device choice](FAST-QUOTE.md) · [Timing definitions](src/queue_budget.py)

First run the public verification steps. These use the anonymous service logs, instrumented scheduling decisions and totals by article. The declarations of the underlying device models are separate.

```sh
shasum -c QUEUE-LIVE*.sha256
python -m pytest -q tests/test_queue_{budget,receipts}.py
python -m experiments.queue_live_report
```

For the measurements recreate the original collections, weights, earlier purchase policies and quotation comparison. Use the same binary32 quotation solver selected by the independent rehearsal. Work on an MLX device in a fresh copy. See IU for the local `refresh_vectorai_receipt` function. Keep serving alone on the device. Some lightweight single-thread work can run on the host. A repetition reruns the whole request stage. Keep `tmp/queue_timed` private. The grader reopens each stored delivery including the actual words and positions.

```sh
python -um experiments.queue_live_run pilot
refresh_vectorai_receipt QUEUE-LIVE-PILOT
for part in part1 part2 part3; do
  python -um experiments.queue_live_run "$part"
done
refresh_vectorai_receipt QUEUE-LIVE-DELIVERIES
python -um experiments.queue_live_grade
refresh_vectorai_receipt QUEUE-LIVE-GRADES
python -um experiments.queue_live_report export
refresh_vectorai_receipt QUEUE-LIVE-REPORT
python -m experiments.queue_live_report
```

## IW. Inspect evidence by word, window and neural input

[Primary question](GUTEN.md) · [Ranking](GUTEN-RANK.md) · [Training](GUTEN-FORECAST.md) · [View selection](GUTEN-DISPLAY.md) · [Inspection](GUTEN-INSPECTION.md) · [Time](GUTEN-TIMING.md)

### Public replay

Use the main environment with one numerical thread and the build tools of §IL. The prediction addresses, hits, anonymous receipts and integer measures are public. The following replay does not run the neural models or use original text. The certificate replay repeats the inspections and solves the minimum-price problem a second way. The mixed-policy bootstrap reselects competitors for each sample of books. Reproducing model input, actual text matching or times requires the separate data workflow below.

```sh
shasum -c GUTEN*.sha256
python -m pytest -q tests/test_guten*.py
python -m experiments.guten_sampling
for split in val test; do
  python -m experiments.guten_report "$split" verify
  python -m experiments.guten_inspection_report "$split" verify
done
python -m experiments.guten_certificate verify
python -m experiments.guten_timing verify
python -m experiments.guten_live_report verify
python -m experiments.guten_retrieval check
```

### New observations

Follow §IL through both book encodings, including `guten_sampling export`. Use fresh temporary and result paths by working in a separate clean copy without the generated outputs. Use the local receipt helper from §IU to record new outputs before a subsequent step consumes them. Retain the published source digests to check the code. Run the models from the [download script](experiments/fetch.py) with their listed local names `bge`, `msmarco`, `ettin` and `reader`. The original measurements used the host for BGE, LightGBM and book geometry, and the MLX device for the three joint models. Keep one host numerical thread. The private directory `tmp/guten` contains model observations and text. A capture continuation after a duplicated output keyword is [documented](GUTEN-PARTITION.md). Complete and hash the frozen predictions for all 100 books before extracting fitting marks.

```sh
python -um experiments.guten_capture pilot
python -um experiments.guten_capture serve
refresh_vectorai_receipt GUTEN-OBSERVATIONS
python -um experiments.guten_enroll
refresh_vectorai_receipt GUTEN-LEARNING
python -um experiments.guten_resolution export
python -um experiments.guten_resolution verify
refresh_vectorai_receipt GUTEN-RESOLUTION-RESULTS
python -um experiments.guten_fit
refresh_vectorai_receipt GUTEN-FIT
python -um experiments.guten_forecast pilot
```

### Lock decisions, then repeat on unseen books

In the following loop write and sign the displays and inspection decisions separately. Validation generates both choices. Start the new book measurements before opening the test marks. The live trial and the integration benchmark should run separately. The time trial assumes the published choices. If validation selects a different reader in a new run, report that discrepancy and adapt the trial to the new choice before testing. The original reader configuration is asserted in code.

```sh
for split in val test; do
  if test "$split" = val; then
    part=VAL
    main_report=SELECTION
    inspection_report=INSPECTION-CHOICE
  else
    part=TEST
    main_report=TEST-REPORT
    inspection_report=INSPECTION-REPORT
  fi
  python -um experiments.guten_forecast "$split"
  refresh_vectorai_receipt "GUTEN-$part-FORECASTS"
  python -um experiments.guten_show "$split"
  refresh_vectorai_receipt "GUTEN-$part-VIEWS"
  python -um experiments.guten_reveal "$split"
  refresh_vectorai_receipt "GUTEN-$part-ORDERS"
  if test "$split" = test; then
    python -um experiments.guten_timing benchmark
    refresh_vectorai_receipt GUTEN-TIMES
    python -um experiments.guten_timing export
    refresh_vectorai_receipt GUTEN-TIME-REPORT
    python -um experiments.guten_live pilot
    refresh_vectorai_receipt GUTEN-LIVE-PILOT
    python -um experiments.guten_live run
    refresh_vectorai_receipt GUTEN-LIVE-DELIVERIES
  fi
  python -um experiments.guten_grade "$split"
  refresh_vectorai_receipt "GUTEN-$part-GRADES"
  python -um experiments.guten_report "$split" export
  refresh_vectorai_receipt "GUTEN-$main_report"
  python -um experiments.guten_inspection_grade "$split"
  refresh_vectorai_receipt "GUTEN-$part-INSPECTION-HITS"
  python -um experiments.guten_inspection_report "$split" export
  refresh_vectorai_receipt "GUTEN-$inspection_report"
done
python -um experiments.guten_live_grade
refresh_vectorai_receipt GUTEN-LIVE-GRADES
python -um experiments.guten_live_report export
refresh_vectorai_receipt GUTEN-LIVE-REPORT
python -um experiments.guten_certificate export
refresh_vectorai_receipt GUTEN-CERTIFICATES
python -um experiments.guten_retrieval grade
refresh_vectorai_receipt GUTEN-RETRIEVAL-BOOKS
python -um experiments.guten_retrieval export
refresh_vectorai_receipt GUTEN-RETRIEVAL-REPORT
```

Use the public checks again on your outputs. The two lower-bound algorithms have different failure modes. The first branches on a possible winning plan. The second keeps just the local assignment at the widest view. A densely clustered example gave slow branching in a synthetic service test. The [local check](src/guten_local.py) bounds that example by the number of nearby cores. The tests include it as well as comparison to exhaustive subset enumeration. Neither hindsight calculation is allowed in the deployed reading order.

## IX. Compare a shorter article cache with stopping on each question

[Plan](VANTAGE.md) · [Why positions and masks both matter](THEORY.md#797-a-single-attention-field-for-independent-suffixes)

Use the same model, QuALITY v1.0.1 archive and isolated MLX environment as §GM. The private rebuild requires the original training and validation observations and the two fitted archives in §§GM and IQ. Reuse those weights and thresholds throughout. In a clean copy keep the code and plan seals, set `GEN` as in those sections, omit old numeric outputs and grading seals and start without `tmp/folio/vantage`. Prefixes and questions live in separate files. The pilot uses only the first non-Gutenberg training article. Do not mix any of its timings or answers into the new evaluation.

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$GEN" -m pytest -q tests/test_vantage*.py
"$GEN" -um experiments.vantage_inputs
shasum -a256 results/vantage_inputs.csv >VANTAGE-INPUTS.sha256
"$GEN" -um experiments.vantage_trial pilot
shasum -a256 results/vantage_pilot.csv >VANTAGE-PILOT.sha256
"$GEN" -um experiments.vantage_trial run
shasum -a256 results/vantage_deliveries.csv >VANTAGE-DELIVERIES.sha256
"$GEN" -um experiments.vantage_trial verify
"$GEN" -um experiments.vantage_grade grade
"$GEN" -um experiments.vantage_grade check
shasum -a256 results/vantage_{books,overhead}.csv >VANTAGE-GRADES.sha256
python -um experiments.vantage_report export
shasum -a256 results/vantage_{summary,crossover,effects,challenge,winners}.csv >VANTAGE-REPORT.sha256
```

For the **public** replay only, use the main environment with the host's numerical threads set to one. No model, human labels or original prompts are required. The report reconstructs the paired resamples from per-article counts and times. It excludes the separate diagnostic trajectory from the cost of each decision.

```sh
shasum -c VANTAGE*.sha256
python -m pytest -q tests/test_vantage_report.py
python -m experiments.vantage_report verify
```

## IY. Price a jump between excerpts

[Question](BIND.md) · [Scaling](BIND-TRIAL.md) · [Display rules](BIND-DISPLAY.md) · [Proof](THEORY.md#798-paying-for-an-address-by-extending-each-interval)

Use the main environment and the same C++ build tools as §IW. The public data include all 460,075 integer hypotheses for 1,800 questions, all returned word addresses and the individual binary outcomes. The scale study regenerates independent inputs and repeats full numerical verification, including both one-million cases. Runtimes of the old measurements are excluded from equality checks. Allow memory for the scale study and run it alone when timing.

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
shasum -c BIND*.sha256
python -m pytest -q tests/test_bind*.py
python -m experiments.bind_sizes verify
python -m experiments.bind_views verify
python -m experiments.bind_report verify
```

To regenerate the quote forecasts, reproduce §IW first. Use a clean copy without old BIND results and archives, retaining the numerical receipts as templates for the shell function of §IU. The new views must reproduce the zero-charge one-window starts from the original study. Seal them before checking the actual words and the independently marked addresses.

```sh
python -um experiments.bind_sizes export
refresh_vectorai_receipt BIND-SIZES
python -um experiments.bind_inputs
refresh_vectorai_receipt BIND-INPUTS
python -um experiments.bind_views export
refresh_vectorai_receipt BIND-VIEWS
python -um experiments.bind_grade
refresh_vectorai_receipt BIND-GRADES
python -um experiments.bind_report export
refresh_vectorai_receipt BIND-REPORT
python -m experiments.bind_report verify
```

## IZ. Prove the display without buying its score

[Design](VETO.md) · [Proofs](THEORY.md#803-optimism-when-the-possible-phrase-boundaries-are-public) · [Findings](evidence/VETO.md)

In the main environment with the C++ toolchain from §IW, recover the original unscored public geometry from 40 bytes per distinct core plus a shared index and compression. The reconstruction was checked with Python 3.13.2, NumPy 2.5.5 and zlib 1.2.12. A different ZIP writer or deflate implementation could change archive bytes even for identical arrays. The compact public archive and the original checksum are independent. `restore` writes only a missing file and checks the exact byte hash first. The replay needs no questions, book text, answer annotations or trained model.

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.veto_pack restore
shasum -c VETO*.sha256
python -m pytest -q tests/test_veto*.py
python -m experiments.veto_views verify
python -m experiments.veto_bound verify
python -m experiments.veto_report verify
```

The first replay repeats all 19,800 selections. The second solves the separate minimum-payment problems by branching on witnesses and comparing all saved arrays. The third uses the original independent binary judgments to reconstruct the tables, including the paired resamples. Timing observations are retained. For a fresh build of the sealed inputs and grades, reproduce §IW with the text and references, retain the receipt templates of §IU and use a clean copy without old VETO results and archives.

```sh
python -um experiments.veto_inputs export
refresh_vectorai_receipt VETO-INPUTS
python -um experiments.veto_pack export
refresh_vectorai_receipt VETO-PACK
python -um experiments.veto_views export
refresh_vectorai_receipt VETO-VIEWS
python -um experiments.veto_grade
refresh_vectorai_receipt VETO-GRADES
python -um experiments.veto_bound export
refresh_vectorai_receipt VETO-BOUND
python -um experiments.veto_report export
refresh_vectorai_receipt VETO-REPORT
python -m experiments.veto_report verify
```

## JA. Delay phrase computation for both observed and unobserved locations

[Initial rules](DEFER.md) · [Proofs](THEORY.md#809-commuting-the-choice-of-a-reader-with-the-construction-of-a-forecast) · [Input results](evidence/DEFER.md) · [Live plan](DEFER-LIVE.md)

In the main environment, use the public validation and test receipts. The first command below tests all policies on simulated replies and the delayed computation against complete enumeration on random intervals. The public validation replay uses numerical scores, fixed addresses and their binary marks. Test replay calls each policy, checks payments and verifies its recorded integer score and addresses against the independently computed full forecast at the corresponding fixed count. To recompute the expansions themselves use `rebuild` with the local forecast banks.

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
shasum -c DEFER*.sha256
python -m pytest -q tests/test_defer*.py
python -m experiments.defer_val verify
python -m experiments.defer_views verify
python -m experiments.defer_report verify
```

For the local build reproduce the previously measured forecasts, responses and independently graded eager control views of §IW. Use clean output paths, keeping the receipt templates for §IU.

```sh
python -um experiments.defer_val prepare
refresh_vectorai_receipt DEFER-VAL
python -um experiments.defer_val grade
refresh_vectorai_receipt DEFER-VAL-HITS
python -um experiments.defer_val select
refresh_vectorai_receipt DEFER-CHOICE
python -um experiments.defer_views export
refresh_vectorai_receipt DEFER-VIEWS
python -um experiments.defer_report export
refresh_vectorai_receipt DEFER-REPORT
python -um experiments.defer_val rebuild
python -um experiments.defer_views rebuild
```

## JB. Compare each choice with all mixtures of two fixed orders

[Rules](DEFER-PRICES.md) · [Results](evidence/DEFER-PRICES.md) · [Proof](THEORY.md#811-three-different-cost-comparisons-at-one-operating-point)

Use the main environment with the receipts in §JA. The public verification reruns all decisions, checks the independent linear programs and the optimal bill with an answer key. No trained reader or original article is needed.

```sh
python -m pytest -q tests/test_defer_prices.py
python -m experiments.defer_prices verify
```

To regenerate the two tables of decisions and graded consequences, retain the receipt templates of §IU in a clean copy without the prior products.

```sh
python -um experiments.defer_prices commit
refresh_vectorai_receipt DEFER-PRICES-VIEWS
python -um experiments.defer_prices export
refresh_vectorai_receipt DEFER-PRICES
```

## JC. Deliver the delayed forecasts to a queue of new questions

[Live protocol](DEFER-LIVE.md) · [Decision rules](DEFER.md) · [Exact delayed evaluation](THEORY.md#809-commuting-the-choice-of-a-reader-with-the-construction-of-a-forecast)

Use the same MLX, model files, book indexes, dependent measurements and environment as §§IW and JA. Build in a clean copy without old `defer_live` result tables, `defer-live` arrays or local per-book `-defer` ledgers. Keep all 15 services in the same process, in the randomized order in the protocol, including the first training book as warmup. The live reader never receives gold passages, marks or precomputed query results. Separate record and verification steps allow resuming after each completed book while preserving independent deliveries for comparison.

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -um experiments.defer_live pilot
refresh_vectorai_receipt DEFER-LIVE-PILOT
python -um experiments.defer_live run
refresh_vectorai_receipt DEFER-LIVE-DELIVERIES
python -um experiments.defer_live_grade
refresh_vectorai_receipt DEFER-LIVE-GRADES
python -um experiments.defer_live_report export
refresh_vectorai_receipt DEFER-LIVE-REPORT
```

For the public numerical replay in the main environment, run the following. All alternatives are selected again on each sample of books. Checking the actual supplied words and regenerating their marks requires the original corpus.

```sh
python -m pytest -q tests/test_defer*.py
python -m experiments.defer_live_report verify
```

## JD. Search a book without contextual embeddings

[Field and direct control](SPARSE.md) · [Local budgets](evidence/SPARSE-PATHS.md) · [Selection](SPARSE-VIEWS.md) · [Paired view prices](evidence/SPARSE-VIEWS.md)

Use the main environment and preceding measurements through §§IW and JC. The public checks require the numerical files and their receipts. No copies of the original books, encoder weights or model replies are needed to check the stored searches, policy decisions and price comparisons.

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_sparse*.py
python -m experiments.sparse_lists verify
python -m experiments.sparse_retrieve verify
python -m experiments.sparse_select verify
python -m experiments.sparse_report verify
```

Regeneration uses the unmarked passages and questions, the three reader directories even for the common model identity and the fitting labels created in §IW. The optional localized path comparison requires the earlier detailed local forecasts as well. In a clean copy without the old output files for these steps or `tmp/sparse`, retain the receipt templates and use the helper in §IU. The two neural experiments on the same device must run separately for timing. The new lists and validation choices have to be written before the steps that depend on them.

```sh
python -um experiments.sparse_lists pilot
python -um experiments.sparse_lists run
refresh_vectorai_receipt SPARSE-LISTS
python -um experiments.sparse_lists verify
python -um experiments.sparse_capture pilot
refresh_vectorai_receipt SPARSE-CAPTURE-PILOT
python -um experiments.sparse_capture run
refresh_vectorai_receipt SPARSE-OBSERVATIONS
python -um experiments.sparse_fit
refresh_vectorai_receipt SPARSE-FIT
python -um experiments.sparse_paths run
refresh_vectorai_receipt SPARSE-PATHS
python -um experiments.sparse_views pilot
python -um experiments.sparse_views val
refresh_vectorai_receipt SPARSE-VAL-VIEWS
python -um experiments.sparse_grade val
refresh_vectorai_receipt SPARSE-VAL-HITS
python -um experiments.sparse_select select
refresh_vectorai_receipt SPARSE-CHOICE
python -um experiments.sparse_select verify
python -um experiments.sparse_views test
refresh_vectorai_receipt SPARSE-TEST-VIEWS
python -um experiments.sparse_grade test
refresh_vectorai_receipt SPARSE-TEST-HITS
python -um experiments.sparse_retrieve grade
refresh_vectorai_receipt SPARSE-RANKS-HITS
python -um experiments.sparse_retrieve export
refresh_vectorai_receipt SPARSE-RETRIEVAL
python -um experiments.sparse_retrieve verify
python -um experiments.sparse_report export
refresh_vectorai_receipt SPARSE-REPORT
python -um experiments.sparse_report verify
```

## JE. Rebuild dense memory on the device and deliver fresh quotations

[Accelerated writer](SPARSE-WRITE.md) · [Live comparison](SPARSE-LIVE.md)

Use the same book inputs, original BGE arrays, earlier time records and device configuration as §JC. The writer may also run before §JD. The live calls need the fitted heads from §JD and should have their own uninterrupted use of the accelerator. Keep `tmp/sparse` from the fitting and writer steps for all dependent calls. Use a fresh directory without previous live receipts to remeasure every call. The numerical replay compares each decision, price and graded outcome, whereas text and token identity checks require a complete local regeneration.

```sh
python -um experiments.sparse_write pilot
refresh_vectorai_receipt SPARSE-WRITE-PILOT
python -um experiments.sparse_write run
refresh_vectorai_receipt SPARSE-WRITE
python -um experiments.sparse_live pilot
refresh_vectorai_receipt SPARSE-LIVE-PILOT
python -um experiments.sparse_live run
refresh_vectorai_receipt SPARSE-LIVE-DELIVERIES
python -um experiments.sparse_live_grade
refresh_vectorai_receipt SPARSE-LIVE-GRADES
python -um experiments.sparse_live_report export
refresh_vectorai_receipt SPARSE-LIVE-REPORT
python -um experiments.sparse_live_report verify
```

With published files, run only the final verification command in §JE. Replaying all generated positions from the test split without a device is also possible by preparing the same source books and running the independent grading step in a clean destination.

## JF. Rebuild the quotation index from punctuation

[Design](PUNCT.md) · [Verification](evidence/PUNCT.md)

The full run uses the unmarked book inputs, the saved word-product observations from §JD and the measured request sequence from §JE. Rebuild the native extension with the standard environment and keep one numerical thread. The final verification can run on published files alone. It uses an independent enumeration from the released codes and checks all earlier digests. The original text is needed to verify the extraction of the codes and to compare the inputs to the phrase model.

```sh
python -um experiments.punct pilot
python -um experiments.punct run
refresh_vectorai_receipt PUNCT-CODES
python -um experiments.punct_report export
refresh_vectorai_receipt PUNCT-REPORT
python -um experiments.punct_report verify
```

## JG. Solve the position field from a learned vocabulary

[Design](RADIAL.md) · [Held choices](RADIAL-VIEWS.md) · [Rank verification](evidence/RADIAL.md) · [Prices and changes](evidence/RADIAL-VIEWS.md)

Use the original inputs and model environment from §§JD–JE. The first call downloads the pinned Lattice tokenizer and weights, verifying both hashes. Book construction and projections use one numerical thread. The capture step uses the accelerator. Keep `tmp/radial` and `tmp/lattice` for all later calls. Fit requires the original training targets from the GutenQA workflow. All new predictions, including the complete evaluation views, precede their respective grades. The extra paired changes break down the results by width.

```sh
python -um experiments.radial_data
python -um experiments.radial_lists pilot
python -um experiments.radial_lists run
refresh_vectorai_receipt RADIAL-LISTS
python -um experiments.radial_lists verify
python -um experiments.radial_capture pilot
refresh_vectorai_receipt RADIAL-CAPTURE-PILOT
python -um experiments.radial_capture run
refresh_vectorai_receipt RADIAL-OBSERVATIONS
python -um experiments.radial_retrieve grade
refresh_vectorai_receipt RADIAL-RANKS-HITS
python -um experiments.radial_retrieve export
refresh_vectorai_receipt RADIAL-RETRIEVAL
python -um experiments.radial_retrieve verify
python -um experiments.radial_fit
refresh_vectorai_receipt RADIAL-FIT
python -um experiments.radial_views pilot
python -um experiments.radial_views val
refresh_vectorai_receipt RADIAL-VAL-VIEWS
python -um experiments.radial_grade val
refresh_vectorai_receipt RADIAL-VAL-HITS
python -um experiments.radial_select select
refresh_vectorai_receipt RADIAL-CHOICE
python -um experiments.radial_select verify
python -um experiments.radial_views test
refresh_vectorai_receipt RADIAL-TEST-VIEWS
python -um experiments.radial_grade test
refresh_vectorai_receipt RADIAL-TEST-HITS
python -um experiments.radial_report export
refresh_vectorai_receipt RADIAL-REPORT
python -um experiments.radial_report verify
python -um experiments.radial_changes export
refresh_vectorai_receipt RADIAL-CHANGES
python -um experiments.radial_changes verify
```

On published files, run the five `verify` commands only. They check the shortlist and parent geometry, retrieval reports, validation choices, full price comparisons and breakdown by width. New text extraction, independent neural recomputation and the static-vector parity checks require the book and model files.

## JH. Read either the whole passage or just the regions

[Representation](POOL.md) · [Selection](POOL-VIEWS.md) · [Quality of retrieval](evidence/POOL.md)

Use the original inputs, fitting targets and model environment from §§JD–JG. The first call downloads the pinned encoders with verified digests. The parity comparison needs CPU PyTorch, Transformers and MLX. Use a single numerical thread and the same Metal device for both models. Retain the new files under `tmp/pool` and `tmp/small_writers` for subsequent calls. The ranking and final price verifications can be run with the released numerical files. The collection, training and grading commands need the original inputs.

```sh
python -um experiments.pool_data
python -um experiments.pool_parity run
refresh_vectorai_receipt POOL-PARITY
python -um experiments.pool_write pilot
refresh_vectorai_receipt POOL-WRITE-PILOT
python -um experiments.pool_write run
refresh_vectorai_receipt POOL-WRITE
python -um experiments.pool_write verify
python -um experiments.pool_lists pilot
python -um experiments.pool_lists run
refresh_vectorai_receipt POOL-LISTS
python -um experiments.pool_lists verify
python -um experiments.pool_retrieve grade
refresh_vectorai_receipt POOL-RANKS-HITS
python -um experiments.pool_retrieve export
refresh_vectorai_receipt POOL-RETRIEVAL
python -um experiments.pool_retrieve verify
python -um experiments.pool_capture pilot
refresh_vectorai_receipt POOL-CAPTURE-PILOT
python -um experiments.pool_capture run
refresh_vectorai_receipt POOL-OBSERVATIONS
python -um experiments.pool_fit
refresh_vectorai_receipt POOL-FIT
python -um experiments.pool_views pilot
python -um experiments.pool_views val
refresh_vectorai_receipt POOL-VAL-VIEWS
python -um experiments.pool_grade val
refresh_vectorai_receipt POOL-VAL-HITS
python -um experiments.pool_select select
refresh_vectorai_receipt POOL-CHOICE
python -um experiments.pool_select verify
python -um experiments.pool_views test
refresh_vectorai_receipt POOL-TEST-VIEWS
python -um experiments.pool_grade test
refresh_vectorai_receipt POOL-TEST-HITS
python -um experiments.pool_report export
refresh_vectorai_receipt POOL-REPORT
python -um experiments.pool_report verify
```

## JI. Time five new memories and thirty book readers

[Plan](POOL-LIVE.md) · [Measured times](evidence/POOL-LIVE.md) · [Reuse criterion](THEORY.md#828-all-possible-reuse-counts-in-a-single-interval)

Retain the training models, original context vectors and book inputs from §§JD–JH. The device arm writes a fresh memory from each unmarked book and serves raw questions independently. The grading arm retrieves the previous vectors from local archives only after the new predictions have been committed. It checks each new digest and the actual strings separately. There is one accelerator, with warm-up on a training book. The final report is a CPU replay of the released numeric files. No weights or question texts are needed to reproduce its arithmetic.

```sh
python -um experiments.pool_live pilot
refresh_vectorai_receipt POOL-LIVE-PILOT
python -um experiments.pool_live run
refresh_vectorai_receipt POOL-LIVE-DELIVERIES
python -um experiments.pool_live_grade
refresh_vectorai_receipt POOL-LIVE-GRADES
python -um experiments.pool_live_report export
refresh_vectorai_receipt POOL-LIVE-REPORT
python -um experiments.pool_live_report verify
```

## JJ. Measure progressive directions on the same unmarked text

[Writer and errors](GROVE.md) · [Reader choices](GROVE-VIEWS.md) · [Proofs](THEORY.md#829-a-directional-field-at-a-fractional-word-resolution)

Keep the word layout, text and receipts from §§JD–JH. Retain the frozen Bekko writer, lists, captured question-region replies and trained models. Use the same one-thread settings. The precision, selection and final report verification steps can run from the published tables and arrays. The fit, live writer, decoding and grading steps also need the local materials. The writer needs the Apple device. The other steps use CPU inference.

```sh
python -um experiments.grove_capture pilot
refresh_vectorai_receipt GROVE-PILOT
python -um experiments.grove_capture run
refresh_vectorai_receipt GROVE-CAPTURE
python -um experiments.grove_precision export
refresh_vectorai_receipt GROVE-PRECISION
python -um experiments.grove_precision verify
python -um experiments.grove_fit
refresh_vectorai_receipt GROVE-FIT
python -um experiments.grove_views pilot
python -um experiments.grove_views val
refresh_vectorai_receipt GROVE-VAL-VIEWS
python -um experiments.grove_grade val
refresh_vectorai_receipt GROVE-VAL-HITS
python -um experiments.grove_select select
refresh_vectorai_receipt GROVE-CHOICE
python -um experiments.grove_select verify
python -um experiments.grove_views test
refresh_vectorai_receipt GROVE-TEST-VIEWS
python -um experiments.grove_grade test
refresh_vectorai_receipt GROVE-TEST-HITS
python -um experiments.grove_report export
refresh_vectorai_receipt GROVE-REPORT
python -um experiments.grove_report verify
```

## JK. Check tree scoring, rank fusion and within-phrase counts

[Host protocol](SPRUCE.md) · [Numerical audit](evidence/SPRUCE.md) · [Live protocol](SPRUCE-LIVE.md) · [Finite thresholds](THEORY.md#834-preserve-the-threshold-function-the-reader-actually-sees)

The host test requires the local arrays and frozen weights from §JH. The service test also requires §JI and the reader and writer on the device. Run the numerical libraries and LightGBM with one thread. Use the previous explicit environment for the OpenMP library on macOS. The numerical modules build on the first invocation. The host command reads only the paid cells from the saved responses for the timed calculation, then checks the inputs outside the timer. The service uses fresh calls throughout. The two report verification commands run on the published receipts without weights or book text. The 60 evaluation books are paired in both.

```sh
python -um experiments.spruce_host pilot
refresh_vectorai_receipt SPRUCE-HOST-PILOT
python -um experiments.spruce_host run
refresh_vectorai_receipt SPRUCE-HOST
python -um experiments.spruce_report export
refresh_vectorai_receipt SPRUCE-HOST-REPORT
python -um experiments.spruce_report verify
python -um experiments.spruce_live pilot
refresh_vectorai_receipt SPRUCE-LIVE-PILOT
python -um experiments.spruce_live run
refresh_vectorai_receipt SPRUCE-LIVE-DELIVERIES
python -um experiments.spruce_live_grade
refresh_vectorai_receipt SPRUCE-LIVE-GRADES
python -um experiments.spruce_live_report export
refresh_vectorai_receipt SPRUCE-LIVE-REPORT
python -um experiments.spruce_live_report verify
```

## JL. Compare thirteen neural readers on the same passages

[Design](BIRCH.md) · [Decision rule](BIRCH-VIEWS.md) · [Cost derivation](THEORY.md#837-what-a-prefix-tells-us-about-changing-neural-costs)

Retain the complete §JH records and all §JJ comparisons. Rebuild the six student checkpoints from [the trajectory experiment](SHORTCUT-FIT.md), restore the six [released readers](SLIM.md) and check the tokenizer. Use the same device as for the original reader with the OpenMP library available, and one numerical thread. The capture saves each book independently. A completed book can be loaded on resumption only if all hashes, ordering and model identities still match. The verification of capture summaries uses only the published tables, as do choice and report verification given their required position files. Run the entire sequence in a clean replication directory.

```sh
python -um experiments.birch_capture pilot
refresh_vectorai_receipt BIRCH-PILOT
python -um experiments.birch_capture run
refresh_vectorai_receipt BIRCH-CAPTURE
python -um experiments.birch_capture verify
python -um experiments.birch_fit
refresh_vectorai_receipt BIRCH-FIT
python -um experiments.birch_views pilot
python -um experiments.birch_views val
refresh_vectorai_receipt BIRCH-VAL-VIEWS
python -um experiments.birch_grade val
refresh_vectorai_receipt BIRCH-VAL-HITS
python -um experiments.birch_select select
refresh_vectorai_receipt BIRCH-CHOICE
python -um experiments.birch_select verify
python -um experiments.birch_views test
refresh_vectorai_receipt BIRCH-TEST-VIEWS
python -um experiments.birch_grade test
refresh_vectorai_receipt BIRCH-TEST-HITS
python -um experiments.birch_report export
refresh_vectorai_receipt BIRCH-REPORT
python -um experiments.birch_report verify
```

## JM. Verify an exact choice from a variable number of bits

[Goal and controls](WILLOW.md) · [Packed test](WILLOW-TEST.md) · [Proof and numerical allowances](THEORY.md#838-a-lossless-direction-whose-first-bits-give-an-approximation)

Use the original numerical environment of §JJ to rebuild the directions. The direct and selective scans use the local numerical extension compiler and one CPU thread. Fit on 24 books only. The measured retrieval is a separate calculation after the restored fields pass their original numerical checks. Reserve about a gigabyte for the private arrays containing the full directions. The verification commands for capture, fitting and report can be run on the published receipts independently of that cache. The fast direct scan uses ARM vector instructions on arm64 and a scalar multi-accumulator fallback elsewhere.

```sh
python -um experiments.willow_capture pilot
refresh_vectorai_receipt WILLOW-PILOT
python -um experiments.willow_capture run
refresh_vectorai_receipt WILLOW-CAPTURE
python -um experiments.willow_capture verify
python -um experiments.willow_fit fit
refresh_vectorai_receipt WILLOW-FIT
python -um experiments.willow_fit verify
python -um experiments.willow_test pilot
refresh_vectorai_receipt WILLOW-TEST-PILOT
python -um experiments.willow_test run
refresh_vectorai_receipt WILLOW-TEST
python -um experiments.willow_report export
refresh_vectorai_receipt WILLOW-REPORT
python -um experiments.willow_report verify
```

## JN. Measure the smaller networks in a prepared service

[Timed controls and selection](BIRCH-LIVE.md) · [Purchase replay](experiments/birch_live_report.py)

Begin with the §JL book results and the §JK service report. The timing board is reconstructed from the validation choices and the disclosed supplemental fixed policies. Verify the 60 services before any new timed calls. Keep the question encoder, teacher, twelve alternatives, calibrated trees and the shared prepared book in memory. Load the text and the two stored sets of directions, leaving the query archive closed. For timing, avoid other active work on the device. Run with the same single-thread host settings. Verify the purchase order, token count at every paid site, padded dimensions, nesting, output hashes and grades on the released numerical inputs. Grading needs the private text and marks, report verification uses published files.

```sh
python -um experiments.birch_board select
refresh_vectorai_receipt BIRCH-BOARD
python -um experiments.birch_board verify
python -um experiments.birch_live pilot
refresh_vectorai_receipt BIRCH-LIVE-PILOT
python -um experiments.birch_live run
refresh_vectorai_receipt BIRCH-LIVE-DELIVERIES
python -um experiments.birch_live_grade
refresh_vectorai_receipt BIRCH-LIVE-GRADES
python -um experiments.birch_live_report export
refresh_vectorai_receipt BIRCH-LIVE-REPORT
python -um experiments.birch_live_report verify
```

## JO. Separate numerical changes in replies from the effect of fitting on them

[Crossed comparison](BIRCH-CROSS.md) · [Paired report](experiments/birch_cross_report.py)

Use the original and new 12-layer replies saved locally in the POOL and BIRCH trials together with the corresponding fitted heads. The two original combinations must be reproduced before the other two can be exported. The public verification step uses only the saved numerical comparisons and their two original diagonals. It checks all four choices across the same three schedules and 33 fixed counts.

```sh
python -um experiments.birch_cross
refresh_vectorai_receipt BIRCH-CROSS-VIEWS
python -um experiments.birch_cross_report export
refresh_vectorai_receipt BIRCH-CROSS-REPORT
python -um experiments.birch_cross_report verify
```

## JP. Estimate the value of buying more evidence

[Planning model](CEDAR.md) · [Accuracy of the planner](CEDAR-PRECISION.md) · [Choice code](experiments/cedar_select.py)

Use the stored 32-region forecasts, actual replies, fixed-prefix outcomes and word prices from §§JH and JL. Use the same single-thread host and C++ extension configuration as §JM. The timing study is independent. This experiment needs the saved arrays and earlier scoring digests. The selection command sees only the 16 validation books. It saves the selected policy in each family before evaluating the 60 books. The fixed frontier includes all eligible original, refitted and student schedules. The report compares simulated shuffles with the analytic expectation and covariance. It charges every level tried by the adaptive planner and separately evaluates the joint reader.

```sh
python -m pytest -q tests/test_cedar*.py
python -um experiments.cedar_fixed export
refresh_vectorai_receipt CEDAR-FIXED
python -um experiments.cedar_fixed verify
python -um experiments.cedar_select select
refresh_vectorai_receipt CEDAR-CHOICE
python -um experiments.cedar_select verify
python -um experiments.cedar_report export
refresh_vectorai_receipt CEDAR-REPORT
python -um experiments.cedar_report verify
```

## JQ. Stop updating some question positions on a complete article

[Scientific question and controls](ELM.md) · [Position selection](src/elm.py) · [Timed inference](experiments/elm_trial.py)

Start from §IX, keeping the previous local article, suffix and graded development records. Use the previous MLX environment and set `GEN` as in that section. Keep one numerical host thread and the GPU free of other workloads. In a separate clean copy omit previous generated ELM results, retaining the source and design receipts. Use `refresh_vectorai_receipt` as defined in §IU. The first training article is for the pilot only. Two development cohorts choose the policies. Freeze both choices before running the live comparison on the remaining training articles. No article text or per-request outputs are needed for the final paired comparison of the public measurements.

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$GEN" -m pytest -q tests/test_elm*.py
"$GEN" -um experiments.elm_trial pilot run
refresh_vectorai_receipt ELM-PILOT
"$GEN" -um experiments.elm_trial pilot verify
"$GEN" -um experiments.elm_trial screen run
refresh_vectorai_receipt ELM-SCREEN
"$GEN" -um experiments.elm_trial screen verify
"$GEN" -um experiments.elm_grade screen grade
refresh_vectorai_receipt ELM-SCREEN-CHOICES
"$GEN" -um experiments.elm_grade screen verify
"$GEN" -um experiments.elm_trial confirm run
refresh_vectorai_receipt ELM-CONFIRM
"$GEN" -um experiments.elm_trial confirm verify
"$GEN" -um experiments.elm_grade confirm grade
refresh_vectorai_receipt ELM-CONFIRM-CHOICES
"$GEN" -um experiments.elm_grade confirm verify
"$GEN" -um experiments.elm_trial transfer run
refresh_vectorai_receipt ELM-TRANSFER
"$GEN" -um experiments.elm_trial transfer verify
"$GEN" -um experiments.elm_grade transfer grade
refresh_vectorai_receipt ELM-TRANSFER-GRADES
"$GEN" -um experiments.elm_grade transfer verify
"$GEN" -um experiments.elm_report export
refresh_vectorai_receipt ELM-REPORT
"$GEN" -um experiments.elm_report verify
```

## JR. Solve for a reading budget from the probability of a higher score

[Comparison](ALDER.md) · [Integral and error bound](THEORY.md#851-integrate-over-possible-winning-scores) · [C++ solvers](native/alder.cpp)

Continue from §JP in the host environment, with one thread and a C++17 compiler. Set the thread limits before starting Python. Keep other work off the machine for the timed run. Use a fresh copy without the three new output receipts and their generated files, with the helper in §IU. The first call compiles the numerical code. It takes place outside the measured sections. Time again to obtain your own results, or run the last verification alone to recompute the cost table from the saved measurements.

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_alder*.py
python -um experiments.alder_check export
refresh_vectorai_receipt ALDER-CHECK
python -um experiments.alder_check verify
python -um experiments.alder_time run
refresh_vectorai_receipt ALDER-TIMING
python -um experiments.alder_time export
refresh_vectorai_receipt ALDER-COST
python -um experiments.alder_time verify
```

## JS. Estimate the training effect of fitting and marking the same books

[Book splits](LARCH.md) · [Training and grading](experiments/larch_data.py)

Use the host environment and existing training records from the one-pass reader in §JP. Keep the 24 books in catalog order. Run LightGBM on one thread. In a clean copy omit the previous fold receipt and its associated outputs. The replacements include a local numerical archive and two public tables. Durations are machine specific.

```sh
python -m pytest -q tests/test_larch_data.py
python -um experiments.larch_data run
refresh_vectorai_receipt LARCH-FOLDS
python -um experiments.larch_data verify
```

## JT. Predict the signed gain in the next view using diffusion

[Model and controls](LARCH-VIEWS.md) · [Heat equation](THEORY.md#855-what-diffuses-between-two-requests) · [Results](evidence/LARCH.md)

After §JS and §JP keep the same host environment, with one thread. Use a clean copy without LARCH-CHOICE or LARCH-REPORT and their generated outputs. Preserve the validation choice before evaluating the 60 books. On the second pass the code re-fits the fields, checks the chosen actions through the causal callback and replaces the unused observations with missing values to confirm that they cannot affect a choice.

```sh
python -m pytest -q tests/test_larch*.py
python -um experiments.larch_select select
refresh_vectorai_receipt LARCH-CHOICE
python -um experiments.larch_select verify
python -um experiments.larch_report export
refresh_vectorai_receipt LARCH-REPORT
python -um experiments.larch_report verify
```

## JU. Measure two-stage planners on prepared books

[Timing decision](CEDAR-LIVE.md) · [Reader](src/cedar_service.py) · [Time and quality analysis](experiments/cedar_live_report.py)

Continue with the original prepared indices of §§JK and JN, the selected settings of §JP and the numerical work in §§JR–JT. Use the same host environment with MLX and LightGBM. Avoid other device activity during timing. Start with a clean copy of the output locations for this stage. As in §IU, regenerate your own receipts after each acquisition. The small pilot fixes the requested services before the main run. Rebuild the strings from the original sources and stored locations for grading. Preserve the private per-book files if you want to resume an interrupted measurement. The report can be rechecked from the published numerical tables.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_cedar_{schedule,live}.py
python -um experiments.cedar_live pilot
refresh_vectorai_receipt CEDAR-LIVE-PILOT
refresh_vectorai_receipt CEDAR-LIVE-BOARD
python -um experiments.cedar_live run
refresh_vectorai_receipt CEDAR-LIVE-DELIVERIES
python -um experiments.cedar_live_grade
refresh_vectorai_receipt CEDAR-LIVE-GRADES
python -um experiments.cedar_live_report export
refresh_vectorai_receipt CEDAR-LIVE-REPORT
python -um experiments.cedar_live_report verify
```

## JV. Choose a distribution on paths of expanding views

[Design and proof target](HICKORY.md) · [Fitting and testing](HICKORY-FIT.md) · [Derivation](THEORY.md#858-an-error-that-cannot-change-a-choice-of-excerpts)

Use the original SciZoom views and their links from §§S and BD. Rebuild the scaling and exhaustive checks independently of the language task. Use the host environment with LightGBM for fitting. The independent cosine measurement uses the frozen sentence encoder of §S. Use the same local encoder and reference dependencies. Do not mix the library paths for the numerical fitting and the separate sentence model. Keep private checkpoints and source extracts in the study cache. Use the receipt helper from §IU in a clean copy.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_hickory*.py
python -um experiments.hickory_check
refresh_vectorai_receipt HICKORY-CHECK
python -um experiments.hickory_design scale
refresh_vectorai_receipt HICKORY-SCALE
python -um experiments.hickory_design menus
refresh_vectorai_receipt HICKORY-DESIGN
python -um experiments.hickory_fit pilot
refresh_vectorai_receipt HICKORY-PILOT
python -um experiments.hickory_fit fit
refresh_vectorai_receipt HICKORY-FIT
python -um experiments.hickory_select select
refresh_vectorai_receipt HICKORY-SELECTION
python -um experiments.hickory_select serve
refresh_vectorai_receipt HICKORY-PLANS
python -um experiments.hickory_select verify
python -um experiments.hickory_grade export
refresh_vectorai_receipt HICKORY-GRADES
python -um experiments.hickory_grade verify
python -um experiments.hickory_report score export
refresh_vectorai_receipt HICKORY-REPORT
python -um experiments.hickory_report score verify
python -um experiments.hickory_cosine
refresh_vectorai_receipt HICKORY-COSINE
python -um experiments.hickory_report cosine export
refresh_vectorai_receipt HICKORY-SEMANTIC
python -um experiments.hickory_report cosine verify
```

## JW. Calculate how much each passage word affects a full answer

[Teacher and experiment](ROWAN.md) · [Teacher code](src/rowan_field.py) · [Derivative](THEORY.md#863-the-influence-of-context-through-the-rest-of-the-model)

Restore the SQuAD partitions, document states, requests, stored rank arrays and joint teacher from §§C–D, including the four groups of fitting pairs from `experiments.distill_source`. Use the original local MiniLM, the host environment with MLX and the helper from §IU. Use a fresh cache for the new measurements. Audit CPU numerics first and then the GPU. The pilot and the one-thousand-question diagnostic draw from the tuning titles. The larger captures generate local supervision, never inputs for a new question. Preserve the local arrays under `tmp/rowan` if continuing to the next studies.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_rowan*.py
python -um experiments.rowan_audit cpu
refresh_vectorai_receipt ROWAN-AUDIT-CPU
python -um experiments.rowan_audit gpu
refresh_vectorai_receipt ROWAN-AUDIT-GPU
python -um experiments.rowan_limits pilot
refresh_vectorai_receipt ROWAN-PILOT
python -um experiments.rowan_capture pilot
refresh_vectorai_receipt ROWAN-FIELD-PILOT
python -um experiments.rowan_limits tune
refresh_vectorai_receipt ROWAN-LIMITS
python -um experiments.rowan_report export
refresh_vectorai_receipt ROWAN-REPORT
python -um experiments.rowan_report verify
python -um experiments.rowan_capture tune
refresh_vectorai_receipt ROWAN-FIELD-TUNE
python -um experiments.rowan_capture fit
refresh_vectorai_receipt ROWAN-FIELD-FIT
python -um experiments.rowan_capture spare
refresh_vectorai_receipt ROWAN-FIELD-SPARE
python -um experiments.rowan_capture extra
refresh_vectorai_receipt ROWAN-FIELD-EXTRA
python -um experiments.rowan_capture stress
refresh_vectorai_receipt ROWAN-FIELD-STRESS
```

## JX. Predict context influence before a joint read

[Predictor design](MAPLE.md) · [Model](src/maple.py) · [Inputs](src/maple_data.py)

Continue with all the teacher captures in §JW. Restore the original fitted locator from §D and word projection from §HQ. A pilot needs both the tiny tuning sample and the fitting capture. Train the shared network in the host MLX environment. Save the predicted distributions on `check` before invoking the full reader for the comparison. Retain the local checkpoint and forecast file for the next experiment. Do not resume a run with stale local weights. Use §IU for the sequence of receipt updates. A first attempt stopped during the first training pass under host memory pressure. The sustained training and larger assessments use `experiments.maple_cache` to cap idle MLX buffers at 192 MiB. The input data, model, seed and optimizer are unchanged.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_maple.py
python -um experiments.maple_fit pilot
refresh_vectorai_receipt MAPLE-PILOT
python -um experiments.maple_check pilot
refresh_vectorai_receipt MAPLE-DRY
python -um experiments.maple_cache maple_fit fit
refresh_vectorai_receipt MAPLE-FIT
python -um experiments.maple_cache maple_check plan
refresh_vectorai_receipt MAPLE-OFFERS
python -um experiments.maple_cache maple_check grade
refresh_vectorai_receipt MAPLE-GRADES
python -um experiments.maple_report export
refresh_vectorai_receipt MAPLE-REPORT
python -um experiments.maple_report verify
```

## JY. Compute the optimum for every integer allowance

[Problem](OAK.md) · [Price field and proof](THEORY.md#866-one-price-field-and-a-finite-choice-at-every-word) · [General solver](native/oak_more.cpp)

Use a C++17 compiler and the host numerical environment. No corpus, stored predictions or accelerator is required. The initial comparison builds two extensions under `tmp`. Keep the CPU free of competing work for the timing run. The last check recomputes the outputs including the largest instance and compares all fields except time. Use the helper from §IU and a new location for fresh results.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_oak.py
python -um experiments.oak_check
refresh_vectorai_receipt OAK-AGREEMENT
python -um experiments.oak_time export
refresh_vectorai_receipt OAK-TIME
python -um experiments.oak_time verify
```

## JZ. Choose word depth before reading the passage

[Model and decision](PINE.md) · [Training](experiments/pine_fit.py) · [Heat equation](THEORY.md#871-diffusing-a-context-forecast-on-a-passage)

Build the forecasts and teacher captures in §§JW–JX and complete the exact checks in §JY. Use the original training labels of §D. The reader always uses the same stored vocabulary and absolute positions. Train one copy across all eight selectors and three rates in the host MLX environment. Save the original and adapted reader responses before scoring. The pilot uses `tune`. The larger comparison uses only `check` and remains a development diagnostic. Preserve `tmp/pine` in a clean working copy for verification and use the helper from §IU.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_pine*.py
python -um experiments.maple_cache pine_index tune
refresh_vectorai_receipt PINE-INDEX-TUNE
python -um experiments.maple_cache pine_index fit
refresh_vectorai_receipt PINE-INDEX-FIT
python -um experiments.maple_cache pine_fit pilot
refresh_vectorai_receipt PINE-PILOT
python -um experiments.maple_cache pine_read pilot
refresh_vectorai_receipt PINE-TINY
python -um experiments.pine_grade pilot
python -um experiments.maple_cache pine_index spare
refresh_vectorai_receipt PINE-INDEX-SPARE
python -um experiments.maple_cache pine_index extra
refresh_vectorai_receipt PINE-INDEX-EXTRA
python -um experiments.maple_cache pine_index stress
refresh_vectorai_receipt PINE-INDEX-STRESS
python -um experiments.maple_cache pine_fit fit
refresh_vectorai_receipt PINE-FIT
python -um experiments.maple_cache pine_read export
refresh_vectorai_receipt PINE-READ
python -um experiments.pine_grade export
refresh_vectorai_receipt PINE-REPORT
python -um experiments.pine_grade verify
```

## KA. Overlap independent stages in the retrieval pipeline

[Trial design](FIR.md) · [Independent jobs](src/fir.py) · [Device schedule](src/fir_device.py)

Use the prepared original models from §§HQ and IV. Run in the host environment, with one thread inside the numerical libraries and no competing device workload. The schedule itself uses several host workers. The pilot includes a partial batch. Use the §IU receipt helper. The larger comparison chooses the writer and the reader independently on tuning questions. A timing result on another computer can select a different schedule.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_fir.py
python -um experiments.fir_time pilot
refresh_vectorai_receipt FIR-PILOT
python -um experiments.fir_time export
refresh_vectorai_receipt FIR-TIME
```

## KB. Record all open-collection candidate replies for development

[Development sample](YEW.md) · [Device code](src/yew_reader.py) · [Auditor](src/yew_record.py)

Continue with the forecast, adapted reader and schedule of §§JX, JZ and KA. The original weights, paragraph texts and both development splits must be local and unchanged. This stage writes confidential arrays under `tmp/yew` including model states, answer locations and scores at paid words. Keep them out of source control. The public tables are counts and fingerprints only. Allow space for both completed queues. Start in an empty location and use the §IU receipt helper. The pilot has an incomplete last batch.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_yew.py
python -um experiments.maple_cache yew_capture pilot
refresh_vectorai_receipt YEW-PILOT
python -um experiments.maple_cache yew_capture tune
refresh_vectorai_receipt YEW-TUNE
python -um experiments.maple_cache yew_capture check
refresh_vectorai_receipt YEW-CHECK
```

## KC. Recover missing answer positions from a shortened read

[Restoration](ASH.md) · [Equilibrium and proof](THEORY.md) · [Scoring](src/ash_score.py)

Use both local deliveries and the pilot in §KB. The heat extension, ordinary controls and evaluation use the host numerical environment. Compare paid endpoints in original coordinates. Grade only after all restored scores have been used to select the outputs. The two winning settings must be recorded before using the second queue. Keep the saved arrays under `tmp/ash` private. Use the receipt helper from §IU. The final report can be rechecked from the released aggregates.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_ash*.py
python -um experiments.ash_read pilot read
refresh_vectorai_receipt ASH-PILOT
python -um experiments.ash_read pilot verify && python -um experiments.ash_grade pilot grade
refresh_vectorai_receipt ASH-AUDIT
python -um experiments.ash_read tune read
refresh_vectorai_receipt ASH-TUNE
python -um experiments.ash_grade tune grade
refresh_vectorai_receipt ASH-CHOICE
python -um experiments.ash_read check read
refresh_vectorai_receipt ASH-CHECK
python -um experiments.ash_grade check grade
refresh_vectorai_receipt ASH-EVIDENCE
python -um experiments.ash_report export
refresh_vectorai_receipt ASH-REPORT
python -um experiments.ash_grade tune verify && python -um experiments.ash_grade check verify && python -um experiments.ash_report verify
python -um experiments.ash_read check verify && python -um experiments.ash_read tune verify
```

## KD. Take larger steps on legal reading paths

[Trial](JUNIPER.md) · [Proof and numerical resolution](THEORY.md#877-why-a-global-step-can-be-slow-even-on-independent-levels) · [Local computation](src/juniper.py)

Continue with the numerical observations in §JV, including the scale and menu tables from the unmodified multiplicative method. Use the same host environment and keep the CPU free of competing work during timings. Each method proposes 16 moves. Rejections count against that allowance. The report uses only the aggregate observations. Use the helper from §IU.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_juniper*.py
python -um experiments.juniper_check
refresh_vectorai_receipt JUNIPER-CHECK
python -um experiments.juniper_run scale
refresh_vectorai_receipt JUNIPER-SCALE
python -um experiments.juniper_run menus
refresh_vectorai_receipt JUNIPER-MENUS
python -um experiments.juniper_report export
refresh_vectorai_receipt JUNIPER-REPORT
python -um experiments.juniper_report verify
```

## KE. Recheck the comparison on deep graphs

[Why replay the earlier result](REDWOOD.md) · [Centering](THEORY.md#881-centering-the-adjacent-velocity-before-taking-conditional-expectations) · [Trial code](src/redwood.py)

Use the §KD observations and the helper from §IU. The replay compares 252 saved checkpoints directly. Use a single host thread and keep other workloads stopped for the scale comparison. A new host or a change to the linear algebra libraries can change the rejection history of a floating-point boundary test.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_redwood*.py
python -um experiments.redwood_check
refresh_vectorai_receipt REDWOOD-CHECK
python -um experiments.redwood_replay
refresh_vectorai_receipt REDWOOD-REPLAY
python -um experiments.redwood_scale
refresh_vectorai_receipt REDWOOD-SCALE
python -um experiments.redwood_report export
refresh_vectorai_receipt REDWOOD-REPORT
python -um experiments.redwood_report verify
```

## KF. Restore the original groups of wordpieces inside the faster pipeline

[Recorded choice](CYPRESS.md) · [Projection queue](src/cypress.py) · [Execution](src/cypress_device.py)

Use the original numerical receipts and models from §KA. The synthetic calculation uses the real projection with random states. The three timed calls need the host MLX environment including the SQuAD partitions and the C++17 extensions. Avoid other device activity and refresh receipts as in §IU. Use the same input arrays and grouping as §KA including the vocabulary and source strings.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_cypress.py
python -um experiments.cypress_check
refresh_vectorai_receipt CYPRESS-CHECK
python -um experiments.cypress_time pilot
refresh_vectorai_receipt CYPRESS-PILOT
python -um experiments.cypress_time tune
refresh_vectorai_receipt CYPRESS-TUNE
python -um experiments.cypress_time check
refresh_vectorai_receipt CYPRESS-CHECK-TIME
```

## KG. Select the depth of a paid passage from its predicted context

[Design](PEAR.md) · [Retention and cost bounds](THEORY.md#882-the-probability-of-keeping-a-legal-answer) · [Metered replay](src/pear_read.py)

Restore the original controls from §IV, both development captures of §KB and the assessment code in §KC. Keep the private reader responses and layouts intact. Use the same host environment, with MLX and SciPy. Leave the discovery queue and the evaluation queue in their original order. Finish the tuning receipts before serving the second queue. Use §IU for the sequence of receipt updates. The final report can be rechecked from the published summaries alone.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_pear.py
python -um experiments.pear_read pilot
refresh_vectorai_receipt PEAR-PILOT
python -um experiments.pear_grade pilot grade
refresh_vectorai_receipt PEAR-DRY
python -um experiments.pear_read tune
refresh_vectorai_receipt PEAR-TUNE
python -um experiments.pear_grade tune grade
refresh_vectorai_receipt PEAR-CHOICE
python -um experiments.pear_read check
refresh_vectorai_receipt PEAR-CHECK
python -um experiments.pear_grade check grade
refresh_vectorai_receipt PEAR-SCORES
python -um experiments.pear_report report
refresh_vectorai_receipt PEAR-REPORT
python -um experiments.pear_grade tune verify && python -um experiments.pear_grade check verify && python -um experiments.pear_report verify
```

## KH. Prove and check what a record of word occurrences preserves

[Question](WALNUT.md) · [Derivation](THEORY.md#885-a-field-that-answers-every-expected-word-overlap-query) · [Exact certificates](src/walnut_risk.py)

These checks require the numerical host environment, with no neural checkpoint or article corpus. The small-rank calculation tests a linear lower bound and compares direct and analytic expectations. The second stage uses rational arithmetic to construct both a best possible approximation and two probability laws limiting all decoders. Use the helper from §IU. The final script recomputes every coefficient and probability.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_walnut.py
python -um experiments.walnut_check rank
refresh_vectorai_receipt WALNUT-RANK
python -um experiments.walnut_check risk
refresh_vectorai_receipt WALNUT-RISK
python -um experiments.walnut_check verify
```

## KI. Count independent word-overlap queries on real source passages

[Design](ACORN.md) · [Elimination](src/acorn.py) · [Independent count report](experiments/acorn_report.py)

Restore the original SQuAD training data and published wordpiece conventions. Use the local `check` document offsets of §JW. No predictor weights, GPU or answer key are required for counting. The pilot repeats the first eight passages of the full count. See §IU to update receipts after each stage. The last two calls can be run on the public counts alone.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_acorn.py
python -um experiments.acorn_read pilot
refresh_vectorai_receipt ACORN-PILOT
python -um experiments.acorn_read all
refresh_vectorai_receipt ACORN-ALL
python -um experiments.acorn_report report
refresh_vectorai_receipt ACORN-REPORT
python -um experiments.acorn_report verify
```

## KJ. Determine when a high posterior peak forces the best words

[Study](OLIVE.md) · [Thresholds](THEORY.md#891-the-exact-peak-needed-to-stop-given-the-answer-length) · [Exact calculation](src/olive.py)

Reuse the occurrence routines in §KH. All distributions are synthetic. The test starts with exhaustive triples and then compares the reduced formula with an independent maximization over all possible overlap counts and lengths. Use one numerical thread and the helper from §IU.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_olive.py
python -um experiments.olive_check export
refresh_vectorai_receipt OLIVE-EXACT
python -um experiments.olive_check verify
```

## KK. Choose the best words for a given answer distribution

[Choices and controls](PLUM.md) · [Measured decoding](PLUM-TIME.md) · [Equations](THEORY.md#893-decisions-from-the-same-uncertain-quotation)

Restore the source probability model and the developer archives of §KB. Use the fixed holdings of §KC, the word calculation in §KH, the thresholds from §KJ, the host environment, CatBoost and a C++17 compiler with unsigned 128-bit support. Use an empty local output folder and the receipt helper from §IU. The short pilot exercises all readers. Grade the first queue and record its selected temperatures before reading the other queue. The final timing runs start from fixed scores and use one numerical thread. Keep other compute workloads idle. The report and timing summary can be rechecked from the published tables alone.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_plum*.py
python -um experiments.plum_read pilot
refresh_vectorai_receipt PLUM-PILOT
python -um experiments.plum_read tune
refresh_vectorai_receipt PLUM-TUNE
python -um experiments.plum_grade pilot grade
refresh_vectorai_receipt PLUM-AUDIT
python -um experiments.plum_grade tune grade
refresh_vectorai_receipt PLUM-CHOICE
python -um experiments.plum_read check
refresh_vectorai_receipt PLUM-CHECK
python -um experiments.plum_grade check grade
refresh_vectorai_receipt PLUM-SCORES
python -um experiments.plum_report report
refresh_vectorai_receipt PLUM-REPORT
python -um experiments.plum_grade check verify && python -um experiments.plum_grade tune verify && python -um experiments.plum_report verify
python -um experiments.plum_time pilot
refresh_vectorai_receipt PLUM-TIME-PILOT
python -um experiments.plum_time check
refresh_vectorai_receipt PLUM-TIME-CHECK
python -um experiments.plum_time summarize
refresh_vectorai_receipt PLUM-TIME-REPORT
python -um experiments.plum_time verify
```

## KL. Certify a proposal using its overlaps with possible answers

[Recorded question](LIME.md) · [Proof and sharp examples](THEORY.md#895-how-much-evidence-is-enough-to-prove-the-best-phrase) · [Exact check](experiments/lime_check.py)

Use the rational tests from §KJ and one numerical thread. The tests need no language model or article data. All larger comparisons use the seeds in the calculation. Update the receipt with the helper from §IU. The verification recomputes every integer, including all witness distributions.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_lime.py
python -um experiments.lime_check export
refresh_vectorai_receipt LIME-COUNTS
python -um experiments.lime_check verify
```

## KM. Avoid storing all candidate quotations and certify the original mode

[Design](BEECH.md) · [Block representation](THEORY.md#898-storing-only-word-cuts-within-a-block) · [Decision](native/beech_solve.h)

Reuse the selected readers and timing fixtures from §KK and the sharper tests of §KL. Retain the C++17 and CatBoost environment. First verify the compact representation on the pilot and every allowable interval of the second collection. The auditor compares the integer allocations against the earlier implementation. A platform with different rounded outcomes should report them before comparing times. Run the timing steps with one numerical thread and no other device activity. Use the §IU helper to update receipts in a clean working copy.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_beech.py
python -um experiments.beech_check pilot
refresh_vectorai_receipt BEECH-PILOT
python -um experiments.beech_check check
refresh_vectorai_receipt BEECH-TEST
python -um experiments.beech_time pilot
refresh_vectorai_receipt BEECH-TIME-PILOT
python -um experiments.beech_time check
refresh_vectorai_receipt BEECH-TIME
python -um experiments.beech_report export
refresh_vectorai_receipt BEECH-REPORT
python -um experiments.beech_report verify
```

## KN. Keep skipped words available through their keys and values

[Study](ASPEN.md) · [Proof](THEORY.md#900-treat-an-inactive-word-as-a-boundary-condition-on-a-trajectory) · [Joint attention](src/aspen_device.py)

Reuse the original and adapted reader, input forecasts and earlier checks from [PINE](PINE.md) in the same MLX environment. Keep the two readers and five position layouts fixed. Recreate passage-only states batch by batch. The simulation requires neither a full passage cache on disk nor a new model. The output sizes include both controls with access to the true joint reader and options that could work from a cache. Seal predictions before scoring. The verifier regenerates the source restrictions and all article comparisons from the recorded predictions. Use the helper in §IU for local receipts.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_aspen.py
python -um experiments.aspen_read pilot
refresh_vectorai_receipt ASPEN-PILOT
python -um experiments.aspen_read tune
refresh_vectorai_receipt ASPEN-TUNE
python -um experiments.aspen_read check
refresh_vectorai_receipt ASPEN-CHECK
python -um experiments.aspen_grade export
refresh_vectorai_receipt ASPEN-SCORES
python -um experiments.aspen_report export
refresh_vectorai_receipt ASPEN-REPORT
python -um experiments.aspen_grade verify && python -um experiments.aspen_report verify
```

## KO. Determine the best worst-case influence of stored context

[Error model](CHESTNUT.md) · [Proof](THEORY.md#902-the-exact-cost-of-trusting-stale-context) · [Finite optimization](src/chestnut.py)

The isolated attention problem needs NumPy and SciPy in the project environment. It uses no source text or model activations. Recompute the fixed controls and the 1,200 seeded cases with one numerical thread. The tests include the indivisible-site version and the derivative of the optimal weight. The verifier repeats the reference optimizations and the explicit corner search. Use the §IU helper to update local receipts.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_chestnut*.py
python -um experiments.chestnut_check export
refresh_vectorai_receipt CHESTNUT-COUNTS
python -um experiments.chestnut_check verify
```

## KP. Let departing words send a last message at the next layer

[Study](POPLAR.md) · [Local identity](THEORY.md#906-one-final-message-at-the-boundary-of-a-layer) · [Reader](src/poplar_device.py)

Reuse both readers and the earlier ASPEN receipts from §KN. The frozen GPU inference is in the project MLX environment. The two groups each require 2,048 passage inputs across all 37 configurations. Existing controls must match exactly. Recreate signatures with the §IU helper before grading, then independently repeat the address, work and paired article checks.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_poplar.py
python -um experiments.poplar_read pilot
refresh_vectorai_receipt POPLAR-PILOT
python -um experiments.poplar_read tune
refresh_vectorai_receipt POPLAR-TUNE
python -um experiments.poplar_read check
refresh_vectorai_receipt POPLAR-CHECK
python -um experiments.poplar_grade export
refresh_vectorai_receipt POPLAR-SCORES
python -um experiments.poplar_grade verify
```

## KQ. Distill on feasible answer intervals with overlap credit

[Study](LAUREL.md) · [Unrestricted optimum](THEORY.md#908-learning-from-all-admissible-quotations) · [Objective](src/laurel_device.py)

Use the reader, forecasts and original training labels from PINE and the new cost ledger in §KP. Start from the previously adapted checkpoint for each run, using the same MLX version and a clean local training destination. Compare both pilots before fitting. The two fitting commands use an identical order and the same retained positions. Each writes one local model whose fingerprint enters a public log. Use the §IU helper on recomputation and keep weights and source material local. Verify training counts and both earlier controls before comparing scored answers.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_laurel.py
python -um experiments.laurel_fit further pilot
refresh_vectorai_receipt LAUREL-FURTHER-PILOT
python -um experiments.laurel_fit legal pilot
refresh_vectorai_receipt LAUREL-LEGAL-PILOT
python -um experiments.laurel_fit further fit
refresh_vectorai_receipt LAUREL-FURTHER-FIT
python -um experiments.laurel_fit legal fit
refresh_vectorai_receipt LAUREL-LEGAL-FIT
python -um experiments.laurel_read pilot
refresh_vectorai_receipt LAUREL-PILOT
python -um experiments.laurel_read tune
refresh_vectorai_receipt LAUREL-TUNE
python -um experiments.laurel_read check
refresh_vectorai_receipt LAUREL-CHECK
python -um experiments.laurel_grade export
refresh_vectorai_receipt LAUREL-SCORES
python -um experiments.laurel_grade verify
```

## KR. Recover arithmetic lost to rounding and padding

[Design](SEQUOIA.md) · [Proof](THEORY.md#910-paying-for-two-widths-at-a-time) · [Bounds and exchange](src/sequoia.py)

Reuse the MAPLE forecasts, PINE inputs and POPLAR arithmetic on both groups. No trained reader is executed here. The project environment needs NumPy and SciPy. Recompute the position fingerprints and schedules, check the POPLAR totals, then verify all three tables after using the §IU helper. The verification includes the tightest bounds at group size 32 with width alignment eight.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_sequoia.py
python -um experiments.sequoia_cost export
refresh_vectorai_receipt SEQUOIA-COUNTS
python -um experiments.sequoia_cost verify
```

## KS. Decide the rectangular half-work question by integer certificates

[Design](TEAK.md) · [Proof](THEORY.md#913-which-full-rectangles-can-serve-the-entire-set-of-requests) · [Verification](experiments/teak_check.py)

With the repository's published files and ordinary project environment, run `python -m experiments.teak_check public` first. The proof uses the public width triples, cuts and partitions. It does not import the optional solver. To search again, use the same local setup as §KR and install `highspy==1.16.1` under `tmp/teak_env`. Candidate partitions and multipliers can change with solver versions. Validate the new upper and lower bounds as integers and record fresh §IU receipts. The last command also reconstructs positions from the actual forecasts.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
uv pip install --no-deps --target tmp/teak_env highspy==1.16.1
PYTHONPATH=tmp/teak_env python -m pytest -q tests/test_teak*.py
PYTHONPATH=tmp/teak_env python -um experiments.teak_check export
refresh_vectorai_receipt TEAK-COUNTS
python -um experiments.teak_check public
python -um experiments.teak_check verify
```

## KT. Time compact rows and two different width orders

[Design](HEMLOCK.md) · [Row maps](src/hemlock.py) · [Device code](src/hemlock_device.py)

Reuse resident tokens, the input representations of the MAPLE selector, the MAPLE predictor and PINE adapted reader. Recompute all the forecasts on every timed attempt. Use the same MLX device on an otherwise idle machine. Use the §IU helper to record new receipts. Selection after the first group depends on actual timing, so the chosen configuration can change across machines. The grades verify the second group's address changes against POPLAR and all schedules against SEQUOIA.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_hemlock.py
python -um experiments.hemlock_run pilot
refresh_vectorai_receipt HEMLOCK-PILOT
python -um experiments.hemlock_run tune
refresh_vectorai_receipt HEMLOCK-TUNE
python -um experiments.hemlock_grade choose
refresh_vectorai_receipt HEMLOCK-CHOICE
python -um experiments.hemlock_run check
refresh_vectorai_receipt HEMLOCK-CHECK
python -um experiments.hemlock_grade export
refresh_vectorai_receipt HEMLOCK-SCORES
python -um experiments.hemlock_grade verify
```

## KU. Match token prefixes for the book retrieval comparison

[Study](WISTERIA.md) · [Results and sources](evidence/WISTERIA.md) · [Boundary condition](THEORY.md#916-when-a-literal-match-need-not-survive-scoring)

For the public check run `python -m experiments.wisteria_report verify`. To repeat the measurement first prepare the released GutenQA book inputs, rankings from `output/guten_ranks.npz`, references and the Qwen3 tokenizer in its existing folder. The code checks the tokenizer digest and recomputes all contexts. The first run exercises a sample.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_wisteria.py
python -um experiments.wisteria_read pilot
python -um experiments.wisteria_read capture
refresh_vectorai_receipt WISTERIA-READ
python -um experiments.wisteria_report export
refresh_vectorai_receipt WISTERIA-RESULTS
python -um experiments.wisteria_report verify
```

## KV. Change only the reference preprocessing

[Plan](LOTUS.md) · [Score changes](results/lotus_scores.csv) · [Explanation](evidence/WISTERIA.md)

After KU, keep its original 100 context fingerprints. Repack using cached encodings and alternate which side receives a period edit. The last line verifies the exported counts independently of private texts.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_lotus.py
python -um experiments.lotus_read
refresh_vectorai_receipt LOTUS-DATA
python -um experiments.lotus_report export
refresh_vectorai_receipt LOTUS-RESULTS
python -um experiments.lotus_report verify
```

## KW. Certify the minimum size of a visibility record

[Mathematical argument](JASMINE-MATH.md) · [Designs](JASMINE-CONTROL.md) · [Bounds and numerical experiments](evidence/JASMINE.md)

Run `python -S -m experiments.jasmine_public verify` first on the public artifacts. It uses standard-library integer calculations. Regenerating the designs uses mpmath and NumPy. The last two commands check readout in floating point. No source collection, weights or GPU are needed.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_jasmine.py
python -um experiments.jasmine_build
refresh_vectorai_receipt JASMINE-CERT
python -S -um experiments.jasmine_public export
refresh_vectorai_receipt JASMINE-RISK
python -S -um experiments.jasmine_public verify
python -um experiments.jasmine_numeric export
refresh_vectorai_receipt JASMINE-PRECISION
python -um experiments.jasmine_numeric verify
```

## KX. Account for the loss of whole paragraphs

[Study](DAHLIA.md) · [Scope](DAHLIA-SCOPE.md) · [Counting argument](THEORY.md#918-the-exact-price-of-retaining-earlier-evidence) · [Results](evidence/DAHLIA.md)

First reproduce the frozen RECIPROCAL test lists and CUBE admissions. The program checks the earlier source, ranking, archive and grade receipts. The public cases contain only numeric masks summarized as counts and costs plus admission status. The last command reconstructs all decisions from the private lists and compares them with the saved arrays and tables.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_dahlia.py
python -um experiments.dahlia_bound write
refresh_vectorai_receipt DAHLIA-COUNTS
python -um experiments.dahlia_bound verify
```

## KY. Differentiate relevance and solve three nested quotation budgets

[Measurement](AZALEA.md) · [Gate checks](AZALEA-CHECKS.md) · [Word estimates](AZALEA-WORDS.md) · [Span hypotheses](AZALEA-FIT.md) · [Nested optimizer](AZALEA-PATH.md) · [Decision](AZALEA-DECISION.md) · [Results](evidence/AZALEA.md)

The final command replays the comparisons and confidence limits using public numeric tables, the earlier GUTEN archives and receipts. For a full rebuild first reproduce GUTEN (including capture, forecasts and training targets) and BIND including the native capacity solver. Use the same frozen Ettin files. The added measurements use local CPU PyTorch with single-precision weights, plus LightGBM fitting. The public tables include timing and private file hashes. Use a fresh private `tmp/azalea` for a new run. On the original Apple host the OpenMP library was supplied by the packages installed in the virtual environment.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
# Original macOS environment when LightGBM cannot find libomp
export DYLD_FALLBACK_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/sklearn/.dylibs:$PWD/.venv/lib/python3.13/site-packages/torch/lib:/opt/homebrew/lib:/usr/local/lib:/usr/lib"
python -m pytest -q tests/test_azalea*.py
python -um experiments.azalea_probe
refresh_vectorai_receipt AZALEA-PROBE
python -um experiments.azalea_read train
refresh_vectorai_receipt AZALEA-TRAIN-CAPTURE
python -um experiments.azalea_read val
refresh_vectorai_receipt AZALEA-VAL-CAPTURE
python -um experiments.azalea_read test
refresh_vectorai_receipt AZALEA-TEST-CAPTURE
python -um experiments.azalea_scope
refresh_vectorai_receipt AZALEA-LIMITS
python -um experiments.azalea_words fit
refresh_vectorai_receipt AZALEA-RIDGE
python -um experiments.azalea_words train
refresh_vectorai_receipt AZALEA-TRAIN-WORDS
python -um experiments.azalea_words val
refresh_vectorai_receipt AZALEA-VAL-WORDS
python -um experiments.azalea_words test
refresh_vectorai_receipt AZALEA-TEST-WORDS
python -um experiments.azalea_fit
refresh_vectorai_receipt AZALEA-FITTED
python -um experiments.azalea_predict val
refresh_vectorai_receipt AZALEA-VAL-SPANS
python -um experiments.azalea_predict test
refresh_vectorai_receipt AZALEA-TEST-SPANS
python -um experiments.azalea_proof
refresh_vectorai_receipt AZALEA-EXACT
python -um experiments.azalea_display val
refresh_vectorai_receipt AZALEA-VAL-DISPLAYS
python -um experiments.azalea_grade val
refresh_vectorai_receipt AZALEA-SELECTED
python -um experiments.azalea_display test
refresh_vectorai_receipt AZALEA-TEST-DISPLAYS
python -um experiments.azalea_grade test
refresh_vectorai_receipt AZALEA-GRADED
python -um experiments.azalea_report export
refresh_vectorai_receipt AZALEA-RESULTS
python -um experiments.azalea_report verify
```

## KZ. Locate missed quotations and test negation protection

[Diagnostic plan](CAMELLIA.md) · [Exact repair cost](THEORY.md#921-when-can-a-fixed-quotation-be-repaired) · [Results](evidence/CAMELLIA.md)

The public command checks the scores against the committed AZALEA results and regenerates the paired contrasts and synthetic cases. The full audit requires the previous private views, scores and source data. The diagnostic opens Answer only after display selection and grading. No result here enters the reader.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_camellia.py
python -um experiments.camellia_check export
refresh_vectorai_receipt CAMELLIA-GRADES
python -um experiments.camellia_check public
python -um experiments.camellia_check verify
```

## LA. Recover the range of a comparison with coarsened locations

[Definition](ANEMONE.md) · [Arbitrary repetition](ANEMONE-REPEATS.md) · [Proof](THEORY.md#924-what-is-observed-by-interval-questions) · [Bounds](evidence/ANEMONE.md)

The check command needs no book inputs. Rerunning the stress tests changes time and traced allocation fields. For the book runs restore the earlier AZALEA views, the saved hit record and the inputs used by GUTEN. The only GARDENIA dependency is address construction. No neural answers from that study are loaded. The two book commands independently check each result against the literal text and recorded outcomes.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_anemone*.py
python -um experiments.anemone_check
refresh_vectorai_receipt ANEMONE-CHECKS
python -um experiments.anemone_book export
refresh_vectorai_receipt ANEMONE-OUTPUT
python -um experiments.anemone_book verify
```

## LB. Count the checks needed to certify the actual comparison

[Plan](ASTER.md) · [Certificate](THEORY.md#927-which-containment-probes-are-necessary) · [Observed costs](evidence/ASTER.md)

The small test checks every set of probes and of occurrences on up to four positions. For the primary result restore the files needed in LA, including its summaries. No other reference data enter the policies.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_aster.py
python -um experiments.aster_check
refresh_vectorai_receipt ASTER-CHECKS
python -um experiments.aster_book export
refresh_vectorai_receipt ASTER-OUTPUT
python -um experiments.aster_book verify
```

## LC. Does explaining the question locate a complete quotation?

[MAGNOLIA](evidence/MAGNOLIA.md) uses the AZALEA inventory, stored direct estimates and the original GUTEN indices and extractive marks. Install the same Torch, Transformers, Tokenizers and supervised fitting environment used above. Use a disposable replication tree for regeneration. Fetch only the pinned weights, then run offline. The two final verification commands in the report and audit modules also work from the numerical tables alone.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -um experiments.magnolia_inputs --fetch
refresh_vectorai_receipt MAGNOLIA-INPUTS
python -um experiments.magnolia_probe
refresh_vectorai_receipt MAGNOLIA-CHECKS
python -m pytest -q tests/test_magnolia*.py
python -um experiments.magnolia_read train
refresh_vectorai_receipt MAGNOLIA-TRAIN-CAPTURE
python -um experiments.magnolia_read val
refresh_vectorai_receipt MAGNOLIA-VAL-CAPTURE
python -um experiments.magnolia_read test
refresh_vectorai_receipt MAGNOLIA-TEST-CAPTURE
python -um experiments.magnolia_words fit
refresh_vectorai_receipt MAGNOLIA-RIDGE
python -um experiments.magnolia_words train
refresh_vectorai_receipt MAGNOLIA-TRAIN-WORDS
python -um experiments.magnolia_words val
refresh_vectorai_receipt MAGNOLIA-VAL-WORDS
python -um experiments.magnolia_words test
refresh_vectorai_receipt MAGNOLIA-TEST-WORDS
python -um experiments.magnolia_fit
refresh_vectorai_receipt MAGNOLIA-FITTED
python -um experiments.magnolia_predict val
refresh_vectorai_receipt MAGNOLIA-VAL-SPANS
python -um experiments.magnolia_display val
refresh_vectorai_receipt MAGNOLIA-VAL-DISPLAYS
python -um experiments.magnolia_grade val
refresh_vectorai_receipt MAGNOLIA-SELECTED
python -um experiments.magnolia_predict test
refresh_vectorai_receipt MAGNOLIA-TEST-SPANS
python -um experiments.magnolia_display test
refresh_vectorai_receipt MAGNOLIA-TEST-DISPLAYS
python -um experiments.magnolia_grade test
refresh_vectorai_receipt MAGNOLIA-GRADED
python -um experiments.magnolia_report export
refresh_vectorai_receipt MAGNOLIA-RESULTS
python -um experiments.magnolia_report verify
python -um experiments.magnolia_audit export
refresh_vectorai_receipt MAGNOLIA-AUDIT
python -um experiments.magnolia_audit verify
```

## LD. Can predictions reduce exact verification work?

[VIOLET](evidence/VIOLET.md) requires the ASTER and AZALEA records and local input and forecast files. Verification repeats the observations on the original books. Separate wall times are descriptive. No accelerator is needed.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_violet.py
python -um experiments.violet_check
refresh_vectorai_receipt VIOLET-EXACT
python -um experiments.violet_book export
refresh_vectorai_receipt VIOLET-OUTPUT
python -um experiments.violet_book verify
```

## LE. An answer-length field and the cost of predicting it

[LILY](evidence/LILY.md) starts with the self-contained numerical experiment. The two learning panels additionally require the original local CUBE, FINISH and JURY answer records and sealed grades. Regenerate those in the same tree. Raw generated answers including `results/finish_test_base_answers.csv` stay local. The last report verification uses anonymous per-book numbers. Keep the 19 exclusions independent and preserve the original book order in the diagnostic.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_lily*.py
python -um experiments.lily_numeric
refresh_vectorai_receipt LILY-NUMBERS
python -um experiments.lily_numeric --verify
python -um experiments.lily_prepare found
refresh_vectorai_receipt LILY-ARRAYS-FOUND
python -um experiments.lily_prepare given
refresh_vectorai_receipt LILY-ARRAYS-GIVEN
python -um experiments.lily_fit found
refresh_vectorai_receipt LILY-FOUND-FITTED
python -um experiments.lily_fit given
refresh_vectorai_receipt LILY-GIVEN-FITTED
python -um experiments.lily_choose
refresh_vectorai_receipt LILY-OBSERVED
python -um experiments.lily_grade
refresh_vectorai_receipt LILY-GRADED
python -um experiments.lily_report export
refresh_vectorai_receipt LILY-RESULTS
python -um experiments.lily_report verify
```

## LF. Do two complementary questions repair attribution of a negation?

[HYACINTH](evidence/HYACINTH.md) begins with the controlled FREESIA challenge. Use the same frozen small model from LC, initial FREESIA checks and CPU environment. The two generation runs write only under `tmp/` and numeric results. The final replay of the paired uncertainty uses only public anonymous group counts. The LILAC input verification fetches the three hash-pinned CondaQA splits when missing.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_freesia*.py tests/test_hyacinth*.py tests/test_lilac.py
python -um experiments.freesia_pairs export
refresh_vectorai_receipt FREESIA-PAIRS-OUTPUT
python -um experiments.freesia_pairs verify
python -um experiments.hyacinth_read
refresh_vectorai_receipt HYACINTH-OBSERVED
python -um experiments.hyacinth_grade export
refresh_vectorai_receipt HYACINTH-RESULTS
python -um experiments.hyacinth_grade verify
python -um experiments.hyacinth_grade replay
python -um experiments.lilac_inputs --fetch
refresh_vectorai_receipt LILAC-INPUTS
```

## LG. Checking multiple separated excerpts with a single observation

[CROCUS](evidence/CROCUS.md) requires the earlier VIOLET, ASTER and AZALEA results. The exact finite comparison works without original books. For the full run restore the book data and original estimated span records as for LD. The final public report uses only numeric summaries and the permutations archive.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_crocus*.py
python -um experiments.crocus_check
refresh_vectorai_receipt CROCUS-EXACT
python -um experiments.crocus_book export
refresh_vectorai_receipt CROCUS-OBSERVED
python -um experiments.crocus_book verify
python -um experiments.crocus_report export
refresh_vectorai_receipt CROCUS-RESULTS
python -um experiments.crocus_report verify
```

## LH. Intersections and disputed excerpts

[ZINNIA](evidence/ZINNIA.md) requires LG, a C++17 compiler and pybind11. The tests compile the planner in the local cache. Exact cases need no original text. The book stage also requires the same local records as LG. The final replay uses only committed numerical results.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_zinnia*.py
python -um experiments.zinnia_check export
refresh_vectorai_receipt ZINNIA-EXACT
python -um experiments.zinnia_book export
refresh_vectorai_receipt ZINNIA-OBSERVED
python -um experiments.zinnia_report export
refresh_vectorai_receipt ZINNIA-RESULTS
python -um experiments.zinnia_report verify
```

## LI. Full-context negation in independently written questions

[LILAC](evidence/LILAC.md) continues from LF. Use the same FLAN weights and CPU setting. Preserve the split order, group sizes and reference spelling. The last replay uses only the anonymous passage counts.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_lilac*.py
python -um experiments.lilac_read train
refresh_vectorai_receipt LILAC-TRAIN-BASE
python -um experiments.lilac_read dev
refresh_vectorai_receipt LILAC-DEV-BASE
python -um experiments.lilac_read test
refresh_vectorai_receipt LILAC-TEST-BASE
python -um experiments.lilac_grade export
refresh_vectorai_receipt LILAC-RESULTS
python -um experiments.lilac_grade verify
python -um experiments.lilac_grade replay
```

## LJ. Reconciling scores on overlapping quotations

[GARDENIA](evidence/GARDENIA.md) uses the frozen inputs from GUTEN and AZALEA, the 32M CPU relevance reader and the earlier MAGNOLIA comparisons. The full numerical checks need a C++17 compiler and pybind11. The paired score replay uses numeric summaries. Keep the validation decision before the final test and use the exact same measured active cells for every decision.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_gardenia*.py
python -um experiments.gardenia_check export
refresh_vectorai_receipt GARDENIA-CHECKS
python -um experiments.gardenia_check verify
python -um experiments.gardenia_flow
refresh_vectorai_receipt GARDENIA-NUMBERS
python -um experiments.gardenia_signed
refresh_vectorai_receipt GARDENIA-SIGNED-CHECKS
python -um experiments.gardenia_read train
refresh_vectorai_receipt GARDENIA-TRAIN-CAPTURE
python -um experiments.gardenia_read val
refresh_vectorai_receipt GARDENIA-VAL-CAPTURE
python -um experiments.gardenia_fit
refresh_vectorai_receipt GARDENIA-FITTED
python -um experiments.gardenia_predict val
refresh_vectorai_receipt GARDENIA-VAL-FORECASTS
python -um experiments.gardenia_display val
refresh_vectorai_receipt GARDENIA-VAL-DISPLAYS
python -um experiments.gardenia_grade val
refresh_vectorai_receipt GARDENIA-SELECTED
python -um experiments.gardenia_read test
refresh_vectorai_receipt GARDENIA-TEST-CAPTURE
python -um experiments.gardenia_predict test
refresh_vectorai_receipt GARDENIA-TEST-FORECASTS
python -um experiments.gardenia_display test
refresh_vectorai_receipt GARDENIA-TEST-DISPLAYS
python -um experiments.gardenia_grade test
refresh_vectorai_receipt GARDENIA-GRADED
python -um experiments.gardenia_report export
refresh_vectorai_receipt GARDENIA-RESULTS
python -um experiments.gardenia_report verify
```

## LK. Reuse identical causal histories and measure the hidden variation

[PETAL](evidence/PETAL.md) and [TULIP](TULIP.md) reuse the book capture and eight proposed locations from [AZALEA](AZALEA.md). Run those preparations first. Use the book environment for input construction and the earlier MLX environment with Python 3.11 for device checks. On a fresh checkout the pilot input step downloads the seven pinned model files to `tmp/tulip/model` and verifies each SHA-256 before use. The tokenizer is parsed without executing the downloaded chat template. Keep the token arrays and all model responses private. Table writers with exclusive publication need a clean reproduction directory. Use the repository root named `zoom` as the working directory for these commands. On other platforms expect changes in rotary and attention arithmetic. Check each failure before using any later capture.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_petal*.py tests/test_tulip*.py
/opt/homebrew/bin/python3.11 -um experiments.petal_rotation export
refresh_vectorai_receipt PETAL-ROTATION
/opt/homebrew/bin/python3.11 -um experiments.petal_rotation verify
python -um experiments.tulip_inputs pilot
refresh_vectorai_receipt TULIP-INPUTS-PILOT
python -um experiments.tulip_inputs train
refresh_vectorai_receipt TULIP-INPUTS-TRAIN
python -um experiments.tulip_inputs val
refresh_vectorai_receipt TULIP-INPUTS-VAL
python -um experiments.tulip_inputs test
refresh_vectorai_receipt TULIP-INPUTS-TEST
/opt/homebrew/bin/python3.11 -um experiments.tulip_pilot
refresh_vectorai_receipt TULIP-PILOT
/opt/homebrew/bin/python3.11 -um experiments.tulip_layout
refresh_vectorai_receipt TULIP-LAYOUT
/opt/homebrew/bin/python3.11 -um experiments.tulip_resolution
refresh_vectorai_receipt TULIP-RESOLUTION
/opt/homebrew/bin/python3.11 -um experiments.tulip_owner
refresh_vectorai_receipt TULIP-OWNER
```

## LL. Bound the number of paid corrections

[RUE](evidence/RUE.md) checks both complete measured services against the original replies. The reconstruction needs the three original queue directories with selection and answer receipts, the earlier single-index token coordinates, and the original source panels. It fits no model. For an aggregate replay with only the published counts and rate tables run just the replay command. The optimizer suggests prices. Every reported bound uses rational arithmetic on the rounded data.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_rue.py
python -um experiments.rue_read export
refresh_vectorai_receipt RUE-INPUTS
python -um experiments.rue_read verify
python -um experiments.rue_report export
refresh_vectorai_receipt RUE-RESULTS
python -um experiments.rue_report replay
python -um experiments.rue_report verify
```

## LM. Do changes in confidence select better evidence on papers?

[Design](ORCHID.md) · [Frozen choices](ORCHID-FIT.md) · [Evidence and limitations](evidence/ORCHID.md)

Start with the manuscript choices, training targets, grades and identifiers from HICKORY and the pinned language model from FOLIO. The input ledger, device layer, fitting stage, paths and grade each have separate receipts. Use the same Apple MLX environment as PETAL and the local analysis environment for the remaining commands. Substitute your equivalent Python 3.11 executable. The plots and public tables require no access to the private article prompts. The last replay uses the archived numerical observations and paired counts.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_orchid*.py
python -um experiments.orchid_inputs pilot
python -um experiments.orchid_inputs fit
refresh_vectorai_receipt ORCHID-INPUTS-FIT
python -um experiments.orchid_inputs dev
refresh_vectorai_receipt ORCHID-INPUTS-DEV
python -um experiments.orchid_inputs main
refresh_vectorai_receipt ORCHID-INPUTS-MAIN
python -um experiments.orchid_inputs transfer
refresh_vectorai_receipt ORCHID-INPUTS-TRANSFER
python -um experiments.orchid_inputs remaining
refresh_vectorai_receipt ORCHID-INPUTS-REMAINING
/opt/homebrew/bin/python3.11 -um experiments.orchid_check
refresh_vectorai_receipt ORCHID-FORWARD
/opt/homebrew/bin/python3.11 -um experiments.orchid_read fit
refresh_vectorai_receipt ORCHID-OBS-FIT
/opt/homebrew/bin/python3.11 -um experiments.orchid_read dev
refresh_vectorai_receipt ORCHID-OBS-DEV
/opt/homebrew/bin/python3.11 -um experiments.orchid_read main
refresh_vectorai_receipt ORCHID-OBS-MAIN
/opt/homebrew/bin/python3.11 -um experiments.orchid_read transfer
refresh_vectorai_receipt ORCHID-OBS-TRANSFER
/opt/homebrew/bin/python3.11 -um experiments.orchid_read remaining
refresh_vectorai_receipt ORCHID-OBS-REMAINING
python -um experiments.orchid_fit
refresh_vectorai_receipt ORCHID-FITTED
python -um experiments.orchid_select dev
refresh_vectorai_receipt ORCHID-SELECTED
python -um experiments.orchid_select dev --verify
python -um experiments.orchid_select main
refresh_vectorai_receipt ORCHID-PLANS-MAIN
python -um experiments.orchid_select main --verify
python -um experiments.orchid_select transfer
refresh_vectorai_receipt ORCHID-PLANS-TRANSFER
python -um experiments.orchid_select transfer --verify
python -um experiments.orchid_select remaining
refresh_vectorai_receipt ORCHID-PLANS-REMAINING
python -um experiments.orchid_select remaining --verify
python -um experiments.orchid_grade
refresh_vectorai_receipt ORCHID-GRADES
python -um experiments.orchid_grade --verify
python -um experiments.orchid_report
refresh_vectorai_receipt ORCHID-RESULTS
python -um experiments.orchid_report --verify
```

## LN. Do the actual answers improve with the source?

[Task](FREESIA.md) · [Reader settings](FREESIA-RECORD.md) · [Scoring](FREESIA-GRADE.md) · [Results](evidence/FREESIA.md)

Use the fixed FLAN-T5 small model and earlier AZALEA and MAGNOLIA displays from KY and LC. The two answer phases are substantial single-thread CPU calculations. The final replay requires only the public numerical grades and receipt files. Regeneration of answers requires the underlying source and private intermediate records. Keep the two displaced controls separate.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_freesia*.py
python -um experiments.freesia_probe
refresh_vectorai_receipt FREESIA-PROBE
python -um experiments.freesia_speed
refresh_vectorai_receipt FREESIA-SCHEDULE
python -um experiments.freesia_read legacy
refresh_vectorai_receipt FREESIA-LEGACY
python -um experiments.freesia_read combined
refresh_vectorai_receipt FREESIA-COMBINED
python -um experiments.freesia_grade export
refresh_vectorai_receipt FREESIA-GRADED
python -um experiments.freesia_grade verify
python -um experiments.freesia_report export
refresh_vectorai_receipt FREESIA-RESULTS
python -um experiments.freesia_report verify
```

## LO. What can a perfect selector do with the same replies?

[Proposed ceilings](PEONY.md) · [Path tests](evidence/PEONY.md)

Use the saved prompts, coordinates and realized replies in LN. The first calculation uses a dynamic program. The independent enumeration uses individual word sets instead of intervals and a different computation of the overlap. The summary replay only needs numerical results.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_peony.py
python -um experiments.peony_check export
refresh_vectorai_receipt PEONY-COUNTS
python -um experiments.peony_check verify
python -um experiments.peony_report export
refresh_vectorai_receipt PEONY-RESULTS
python -um experiments.peony_report replay
python -um experiments.peony_exhaust export
refresh_vectorai_receipt PEONY-EXHAUST
python -um experiments.peony_exhaust verify
```

## LP. Choose a path by comparing its actual replies

[Study](POPPY.md) · [Source perturbations](POPPY-FIELD.md) · [Selection](POPPY-FIT.md)

Use the book environment with the LN readers and the AZALEA and MAGNOLIA forecasts, LightGBM and its OpenMP runtime. Restore the earlier test generations. The 16 development books require new generations. All subsequent fits use only these 16 books and hold out four by identity at a time for development choices. The scoring script requires the placement receipt before reading the panel outcomes. Pay for every source localization model and every generated prompt in a new timing run. The report replay uses only committed numerical data. The live schedule wrote the test feature inventory during the development generation. This does not change the required dependencies.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_poppy*.py
python -um experiments.poppy_read
refresh_vectorai_receipt POPPY-VAL-READ
python -um experiments.poppy_inputs test
refresh_vectorai_receipt POPPY-TEST-FEATURES
python -um experiments.poppy_inputs val
refresh_vectorai_receipt POPPY-VAL-FEATURES
python -um experiments.poppy_targets val
refresh_vectorai_receipt POPPY-VAL-TARGETS
python -um experiments.poppy_fit
refresh_vectorai_receipt POPPY-FITTED
python -um experiments.poppy_select val export
refresh_vectorai_receipt POPPY-VAL-PLACEMENTS
python -um experiments.poppy_select val verify
python -um experiments.poppy_grade val export
refresh_vectorai_receipt POPPY-SELECTED
python -um experiments.poppy_grade val verify
python -um experiments.poppy_predict
refresh_vectorai_receipt POPPY-TEST-PREDICTIONS
python -um experiments.poppy_select test export
refresh_vectorai_receipt POPPY-COMMITTED
python -um experiments.poppy_select test verify
python -um experiments.poppy_targets test
refresh_vectorai_receipt POPPY-TEST-TARGETS
python -um experiments.poppy_grade test export
refresh_vectorai_receipt POPPY-GRADED
python -um experiments.poppy_grade test verify
python -um experiments.poppy_report export
refresh_vectorai_receipt POPPY-RESULTS
python -um experiments.poppy_report replay
```

## LQ. Certify a finite response vote and bound the price of a certificate

[Voter](VERBENA.md) · [Acquisition](VERBENA-ORDER.md) · [Price bounds](VERBENA-LIMIT.md) · [Simultaneous constraints](VERBENA-COVER.md) · [Assessment](VERBENA-GRADE.md)

Use the outputs of LP. The initial arithmetic check needs only the public sources, a C++17 compiler supporting signed 128-bit integers and pybind11. The controller does not see a hidden answer until its prompt is purchased. The independent enumeration of a complete vote, certificate price analysis and final grading each run after the observation decisions. Neither elapsed time for processing files nor the time of an offline decision sweep measures deployed generation time. The price and grade replay commands use only the committed numerical archives. The verify commands rebuild the corresponding aggregates from the local research records.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_verbena*.py
python -um experiments.verbena_exhaust export
refresh_vectorai_receipt VERBENA-EXHAUST
python -um experiments.verbena_exhaust verify
python -um experiments.verbena_read test export
refresh_vectorai_receipt VERBENA-TEST-READ
python -um experiments.verbena_read test verify
python -um experiments.verbena_read val export
refresh_vectorai_receipt VERBENA-VAL-READ
python -um experiments.verbena_read val verify
python -um experiments.verbena_limit test export
refresh_vectorai_receipt VERBENA-TEST-LIMIT
python -um experiments.verbena_limit test verify
python -um experiments.verbena_limit val export
refresh_vectorai_receipt VERBENA-VAL-LIMIT
python -um experiments.verbena_limit val verify
python -um experiments.verbena_cover test export
refresh_vectorai_receipt VERBENA-TEST-COVER
python -um experiments.verbena_cover test verify
python -um experiments.verbena_cover val export
refresh_vectorai_receipt VERBENA-VAL-COVER
python -um experiments.verbena_cover val verify
python -um experiments.verbena_cost export
refresh_vectorai_receipt VERBENA-PRICES
python -um experiments.verbena_cost verify
python -um experiments.verbena_cost replay
python -um experiments.verbena_grade export
refresh_vectorai_receipt VERBENA-GRADE
python -um experiments.verbena_grade verify
python -um experiments.verbena_grade replay
```

## LR. Can supervised changes repair human-written negations?

Use the frozen [CondaQA inputs](LILAC.md), local FLAN weights and numerical environment from [the first check](evidence/LILAC.md). Build the [three literal views](BLUEBELL.md), run the [tree and direction pilot](BLUEBELL-DEVICE.md) and score the distinct prompts. The two training losses, choices and comparisons use [CLOVER](CLOVER.md) and [the small-model menu](BLUEBELL-FIT.md). The paired evaluation is reproducible with just the released passage summaries by running the two replay commands. Rebuilding the private activations requires the model and original inputs. The separate [report](evidence/BLUEBELL.md) gives complete denominators.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_bluebell*.py tests/test_clover*.py
python -um experiments.bluebell_views
refresh_vectorai_receipt BLUEBELL-VIEWS
python -um experiments.bluebell_pilot
refresh_vectorai_receipt BLUEBELL-PILOT
python -um experiments.bluebell_read train
refresh_vectorai_receipt BLUEBELL-TRAIN-READ
python -um experiments.bluebell_read dev
refresh_vectorai_receipt BLUEBELL-DEV-READ
python -um experiments.bluebell_read test
refresh_vectorai_receipt BLUEBELL-TEST-READ
python -um experiments.clover_fit bluebell
refresh_vectorai_receipt CLOVER-BLUEBELL-FIT
python -um experiments.clover_predict bluebell dev
refresh_vectorai_receipt CLOVER-BLUEBELL-DEV-VOTES
python -um experiments.clover_grade bluebell dev export
refresh_vectorai_receipt CLOVER-BLUEBELL-CHOICE
python -um experiments.clover_grade bluebell dev replay
python -um experiments.clover_grade bluebell dev verify
python -um experiments.clover_predict bluebell test
refresh_vectorai_receipt CLOVER-BLUEBELL-TEST-VOTES
python -um experiments.clover_grade bluebell test export
refresh_vectorai_receipt CLOVER-BLUEBELL-COMPARISONS
python -um experiments.clover_grade bluebell test replay
python -um experiments.clover_grade bluebell test verify
```

## LS. Hold the reply lengths fixed while changing the chosen evidence

After §LP use [the length controls](THYME.md) on the same 220-policy menus. The [report](evidence/THYME.md) retains all 1,800 questions and distinguishes conditional randomization from a rule that uses only measured lengths. The last command checks the public book counts, reconstructs the earlier selected grades from POPPY and replays all paired comparisons without reader weights or the text archive.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_thyme.py
python -um experiments.thyme_check export
refresh_vectorai_receipt THYME-BOOKS
python -um experiments.thyme_check verify
python -um experiments.thyme_check report
refresh_vectorai_receipt THYME-RESULTS
python -um experiments.thyme_check replay
```

## LT. Measure information shared between alternative replies

Follow §LP for the two private inventories. The [construction](CRESS-SOURCE.md) checks the original localization rewards. The response block is recomputed separately before the [two fits](CRESS-FIT.md). The [mathematical check](CRESS-CHECK.md) uses only development books and the forecast difference obtained from the same observation. Build the [path oracle](native/cress.cpp) via the repository's usual pybind11 loader. The last command requires only the public development totals, tested code and numerical environment. [Interpretation and separate direct comparisons](evidence/CRESS-CHECK.md).

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_cress*.py
python -um experiments.cress_inputs val
refresh_vectorai_receipt CRESS-VAL-SOURCE
python -um experiments.cress_inputs test
refresh_vectorai_receipt CRESS-TEST-SOURCE
python -um experiments.cress_post val
refresh_vectorai_receipt CRESS-VAL-PAID
python -um experiments.cress_post test
refresh_vectorai_receipt CRESS-TEST-PAID
python -um experiments.cress_fit
refresh_vectorai_receipt CRESS-FITTED
python -um experiments.cress_check export
refresh_vectorai_receipt CRESS-CHECKS
python -um experiments.cress_check verify
python -um experiments.cress_error export
refresh_vectorai_receipt CRESS-ERROR
python -um experiments.cress_error replay
```

## LU. Charge all explored and final displays before opening their grades

[Order](CRESS-ORDER.md), [billing and masking](CRESS-FINISH.md) and [the registered comparison](CRESS-GRADE.md) use the fitted scores from §LT. In §LU no grades are needed. The trajectory verifier reruns every purchase and checks the private numerical records against their digests. The commitment verifier compares every all-prompt length assignment with the independent dynamic program and audits a further decision for each question by purchasing and enumerating that subset alone. In particular, if identical prompts occur across widths, only distinct inputs inside this request are charged.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_cress*.py
python -um experiments.cress_order val export
refresh_vectorai_receipt CRESS-VAL-ORDERS
python -um experiments.cress_order val verify
python -um experiments.cress_order test export
refresh_vectorai_receipt CRESS-TEST-ORDERS
python -um experiments.cress_order test verify
python -um experiments.cress_finish val export
refresh_vectorai_receipt CRESS-VAL-COMMITTED
python -um experiments.cress_finish val verify
python -um experiments.cress_finish test export
refresh_vectorai_receipt CRESS-TEST-COMMITTED
python -um experiments.cress_finish test verify
```

## LV. Compare observed quality with actual purchases and equal-cost mixtures

Complete §LU. The [prescribed rules](CRESS-GRADE.md) call for a sealed choice and sealed test placements before the test grade. Use [the price comparison](evidence/CRESS.md) for the scope of each denominator. On a public checkout the two grade replays, the matched replay and the final report replay use the released per-book numerical totals. The last replay builds the C++17 frontier routine via pybind11. The choice, three costs, hard subsets and comparison masks are reconstructed at each stage.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_cress*.py
python -um experiments.cress_grade val export
refresh_vectorai_receipt CRESS-VAL-GRADED
python -um experiments.cress_grade val choose
refresh_vectorai_receipt CRESS-SELECTED
python -um experiments.cress_grade val verify
python -um experiments.cress_grade val replay
python -um experiments.cress_grade test export
refresh_vectorai_receipt CRESS-TEST-GRADED
python -um experiments.cress_grade test verify
python -um experiments.cress_grade test replay
python -um experiments.cress_matched export
refresh_vectorai_receipt CRESS-MATCHED
python -um experiments.cress_matched verify
python -um experiments.cress_matched replay
python -um experiments.cress_report export
refresh_vectorai_receipt CRESS-RESULTS
python -um experiments.cress_report replay
```

## LW. Separate words already in the question from the answer

Follow §§LP, LS and LV to reconstruct the private placements. The [test](SALVIA.md) leaves the original scores in view. The extra independent check needs only the earlier question parquet, book IDs and the [released lexical totals](evidence/SALVIA.md). The three replay commands reconstruct the public comparisons with no private text or model.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_salvia*.py
python -um experiments.salvia_inputs export
refresh_vectorai_receipt SALVIA-BOOKS
python -um experiments.salvia_inputs verify
python -um experiments.salvia_inputs replay
python -um experiments.salvia_report export
refresh_vectorai_receipt SALVIA-RESULTS
python -um experiments.salvia_report replay
python -um experiments.salvia_copy export
refresh_vectorai_receipt SALVIA-COPY
python -um experiments.salvia_copy verify
python -um experiments.salvia_copy replay
```

## LX. Measure and use intermediate scores along growing excerpts

[TULIP](evidence/TULIP.md) follows §LK and the previous AZALEA and MAGNOLIA fits. Use the same MLX runtime for reading, then the numerical environment and LightGBM with the earlier OpenMP paths. Keep numerical data, text and trained models under `tmp/`. The test read acquires model responses without opening their target evidence. Freeze the choice on development before committing the test locations. For a public replay of the 60 book totals and all comparisons only the last command, the signed study files and earlier public numerical reports are required.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_tulip*.py
/opt/homebrew/bin/python3.11 -um experiments.tulip_read train
refresh_vectorai_receipt TULIP-READ-TRAIN
/opt/homebrew/bin/python3.11 -um experiments.tulip_read val
refresh_vectorai_receipt TULIP-READ-VAL
/opt/homebrew/bin/python3.11 -um experiments.tulip_read test
refresh_vectorai_receipt TULIP-READ-TEST
python -um experiments.tulip_signal train export
refresh_vectorai_receipt TULIP-SIGNAL-TRAIN
python -um experiments.tulip_signal train verify
python -um experiments.tulip_signal val export
refresh_vectorai_receipt TULIP-SIGNAL-VAL
python -um experiments.tulip_signal val verify
python -um experiments.tulip_signal test export
refresh_vectorai_receipt TULIP-SIGNAL-TEST
python -um experiments.tulip_signal test verify
python -um experiments.tulip_fit
refresh_vectorai_receipt TULIP-FITTED
python -um experiments.tulip_predict val
refresh_vectorai_receipt TULIP-VAL-SPANS
python -um experiments.tulip_display val
refresh_vectorai_receipt TULIP-VAL-DISPLAYS
python -um experiments.tulip_grade val
refresh_vectorai_receipt TULIP-SELECTED
python -um experiments.tulip_predict test
refresh_vectorai_receipt TULIP-TEST-SPANS
python -um experiments.tulip_display test
refresh_vectorai_receipt TULIP-TEST-DISPLAYS
python -um experiments.tulip_grade test
refresh_vectorai_receipt TULIP-GRADED
python -um experiments.tulip_report export
refresh_vectorai_receipt TULIP-RESULTS
python -um experiments.tulip_report replay
```

## LY. Recover one literal answer within an existing view

[DILL](evidence/DILL.md) uses the views and generated responses from POPPY, the earlier labels from FREESIA and SALVIA's archived scores. Keep the integer addresses and text private. The native search compiles locally as in earlier studies. Verify the choices before generating any comparisons. Only the two replay commands require no book capture.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_dill*.py
python -um experiments.dill_choose export
refresh_vectorai_receipt DILL-CHOICES
python -um experiments.dill_choose verify
python -um experiments.dill_grade export
refresh_vectorai_receipt DILL-BOOKS
python -um experiments.dill_grade replay
python -um experiments.dill_report export
refresh_vectorai_receipt DILL-RESULTS
python -um experiments.dill_report replay
```

## LZ. Learn conditional word counts and compare literal highlights

[MARIGOLD](evidence/MARIGOLD.md) uses TULIP, DILL, POPPY and their dependencies. Keep the 32 word locations per question and the private reader outputs. Use the same LightGBM library path as in the other fitted comparisons. Seal the models before choosing development views, the selected settings before choosing evaluation views, and both sets of positions before opening the respective grades. Refitting verifies the original model bytes. Replay the two grades and the final comparison from anonymized aggregates.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_marigold*.py
python -um experiments.marigold_fit export
refresh_vectorai_receipt MARIGOLD-FITTED
python -um experiments.marigold_choose val export
refresh_vectorai_receipt MARIGOLD-VAL-CHOICES
python -um experiments.marigold_grade val export
refresh_vectorai_receipt MARIGOLD-SELECTED
python -um experiments.marigold_grade val replay
python -um experiments.marigold_choose test export
refresh_vectorai_receipt MARIGOLD-TEST-CHOICES
python -um experiments.marigold_grade test export
refresh_vectorai_receipt MARIGOLD-GRADED
python -um experiments.marigold_grade test replay
python -um experiments.marigold_choose val verify
python -um experiments.marigold_choose test verify
python -um experiments.marigold_fit verify
python -um experiments.marigold_report export
refresh_vectorai_receipt MARIGOLD-RESULTS
python -um experiments.marigold_report replay
```

## MA. Hold out full articles and keep every human annotation

[CARAWAY](CARAWAY.md) uses the [pinned source manifest](experiments/caraway_sources.json) and the original NaturalQuestionsShort.jsonl.gz for the overlap check. The first export downloads about 2.12 GB one Parquet file at a time, verifies each SHA-256 and retains compressed sources, split assignments and separate answer files locally. Replay uses the original checksums. These commands produce an inventory and no retrieval grades.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_caraway*.py
python -um experiments.caraway_inputs export
refresh_vectorai_receipt CARAWAY-SOURCES
python -um experiments.caraway_inputs replay
```

## MB. Measure whether a literal answer is possible

[CILANTRO](evidence/CILANTRO.md) uses the complete private copies from GUTEN and requires MARIGOLD's public comparison tables. The command compiles the numerical extension locally. Verification recomputes all books. Replay checks only public book totals and the 10,000 paired draws.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_cilantro.py
python -um experiments.cilantro_check export
refresh_vectorai_receipt CILANTRO-COUNTS
python -um experiments.cilantro_check replay
python -um experiments.cilantro_check verify
```

## MC. Separate passage location from answering

[CARAWAY location](evidence/CARAWAY-LOCATE.md) follows MA. Keep the source, separate annotation files and split manifests private. Compute observations and source closures before grading. Ranking verification repeats all 15 fits and every score. The final development replay requires only the public totals. The neural pilot uses the reader checkpoint already used by the earlier service.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_caraway*.py
python -um experiments.caraway_features export
refresh_vectorai_receipt CARAWAY-OBSERVATIONS
python -um experiments.caraway_features verify
python -um experiments.caraway_rank fit export
refresh_vectorai_receipt CARAWAY-FITTED
python -um experiments.caraway_rank rank export
refresh_vectorai_receipt CARAWAY-RANKINGS
python -um experiments.caraway_rank fit verify
python -um experiments.caraway_rank rank verify
python -um experiments.caraway_scope export
refresh_vectorai_receipt CARAWAY-SCOPES
python -um experiments.caraway_scope verify
python -um experiments.caraway_read pilot export
refresh_vectorai_receipt CARAWAY-READ-PILOT
python -um experiments.caraway_read pilot verify
python -um experiments.caraway_locate dev export
refresh_vectorai_receipt CARAWAY-DEV-LOCATOR
python -um experiments.caraway_locate dev replay
python -um experiments.caraway_locate dev verify
```

## MD. Score exact short answers and their long sources

[CHERVIL](evidence/CHERVIL.md) uses the aligned training and selection inputs from MC. Use the same CPU build of PyTorch and tokenizer files. The first run populates an experimental cache of neural outputs. The check command verifies sealed cache contents and lengths. It does not time the live service. The other recomputations repeat fitting, scoring, deciding and grading. The public development replay needs only the repository.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_chervil*.py
python -um experiments.caraway_read train export
refresh_vectorai_receipt CARAWAY-READ-TRAIN
python -um experiments.caraway_read train verify
python -um experiments.chervil_fit export
refresh_vectorai_receipt CHERVIL-FITTED
python -um experiments.chervil_fit verify
python -um experiments.chervil_scores val export
refresh_vectorai_receipt CHERVIL-VAL-SCORES
python -um experiments.chervil_scores val verify
python -um experiments.chervil_decide val export
refresh_vectorai_receipt CHERVIL-VAL-CHOICES
python -um experiments.chervil_decide val verify
python -um experiments.chervil_grade val export
refresh_vectorai_receipt CHERVIL-SELECTED
python -um experiments.chervil_grade val replay
python -um experiments.chervil_grade val verify
```

## ME. Prepare additional source-span supervision

[CUMIN](CUMIN.md) uses MRQA and KILT training sources. The first input export downloads 130.6 MB if the two pinned files are absent. It reopens every CARAWAY source without its human annotations. Rebuilding repeats the complete screen, tokenization and training-title split. The six-batch CPU pilot starts independently of the optimizer and writes no weights.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_cumin*.py
python -um experiments.cumin_inputs export
refresh_vectorai_receipt CUMIN-INPUTS
python -um experiments.cumin_inputs verify
python -um experiments.cumin_train pilot
```

## MF. Compare complete short answers on nested full-page views

[FENNEL selection](evidence/FENNEL-SELECTION.md) uses the positions and scores from MD. The evaluation neural observations and predictions below precede the [full-page lock](CARAWAY-LOCK.md). Each remedy is tested on identical crops. The display solver compiles locally. Replay uses only anonymous development counts.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_fennel*.py
python -um experiments.caraway_read validation export
refresh_vectorai_receipt CARAWAY-READ-VALIDATION
python -um experiments.caraway_read validation verify
python -um experiments.chervil_scores eval export
refresh_vectorai_receipt CHERVIL-EVAL-SCORES
python -um experiments.chervil_scores eval verify
python -um experiments.chervil_decide eval export
refresh_vectorai_receipt CHERVIL-EVAL-CHOICES
python -um experiments.chervil_decide eval verify
python -um experiments.fennel_choose val export
refresh_vectorai_receipt FENNEL-VAL-CHOICES
python -um experiments.fennel_choose val verify
python -um experiments.fennel_grade val export
refresh_vectorai_receipt FENNEL-SELECTED
python -um experiments.fennel_grade val replay
python -um experiments.fennel_grade val verify
```

## MG. Grade full articles after freezing all predictions

The [full-page lock](CARAWAY-LOCK.md) covers the original rankers, full reader and displays at all widths. Run MF first. All 19 input receipts in the lock are verified separately. For public replay without the private source files use the `replay` commands on the supplied tables only. [Location and decisions](evidence/CARAWAY.md), [screens](evidence/FENNEL.md) and [geometric losses](evidence/ANISE-LIMITS.md) use the complete validation set.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -um experiments.fennel_cost export
refresh_vectorai_receipt FENNEL-COST
python -um experiments.fennel_cost verify
python -um experiments.fennel_choose eval export
refresh_vectorai_receipt FENNEL-EVAL-CHOICES
python -um experiments.fennel_choose eval verify
refresh_vectorai_receipt CARAWAY-EVAL-PREDICTIONS
python -m pytest -q tests/test_caraway*.py tests/test_chervil*.py tests/test_fennel*.py tests/test_anise*.py
python -um experiments.caraway_locate eval export
refresh_vectorai_receipt CARAWAY-EVAL-LOCATOR
python -um experiments.caraway_locate eval replay
python -um experiments.caraway_locate eval verify
python -um experiments.chervil_grade eval export
refresh_vectorai_receipt CHERVIL-GRADED
python -um experiments.chervil_grade eval replay
python -um experiments.chervil_grade eval verify
python -um experiments.fennel_grade eval export
refresh_vectorai_receipt FENNEL-GRADED
python -um experiments.fennel_grade eval replay
python -um experiments.fennel_grade eval verify
python -um experiments.anise_limits val export
refresh_vectorai_receipt ANISE-VAL-LIMIT
python -um experiments.anise_limits val replay
python -um experiments.anise_limits val verify
python -um experiments.anise_limits eval export
refresh_vectorai_receipt ANISE-EVAL-LIMIT
python -um experiments.anise_limits eval replay
python -um experiments.anise_limits eval verify
```

## MH. Plan three screen widths in any order

[ANISE selection](evidence/ANISE-SELECTION.md) uses the frozen FENNEL views, scores and direct decisions. The new native extension compiles against the same one-width solver. The source replay checks that every common independent and forward placement is identical. The public replay uses anonymous title counts and summaries.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_anise*.py
python -um experiments.anise_choose val export
refresh_vectorai_receipt ANISE-VAL-PATHS
python -um experiments.anise_choose val verify
python -um experiments.anise_grade val export
refresh_vectorai_receipt ANISE-SELECTED
python -um experiments.anise_grade val replay
python -um experiments.anise_grade val verify
```

## MI. Trace the gains and losses from planning all three widths

[ANISE evaluation](evidence/ANISE.md) repeats the matched test on all 7,830 public validation examples. Complete MG and MH. The replay uses frozen title totals. The verification repeats source coordinates and the entire grading comparison.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_anise*.py
python -um experiments.anise_choose eval export
refresh_vectorai_receipt ANISE-EVAL-PATHS
python -um experiments.anise_choose eval verify
python -um experiments.anise_grade eval export
refresh_vectorai_receipt ANISE-GRADED
python -um experiments.anise_grade eval replay
python -um experiments.anise_grade eval verify
```

## MJ. Transfer the article reader without target answers

[GINGER](GINGER.md) uses [the full English article](GINGER-SOURCE.md) and [the same shortlist](GINGER-READ.md). Complete ME, the original fit in MC–MD and the source audits in MA. The input command downloads the pinned 232,035,124-byte validation file if missing. The first export separates annotations from the reader inputs. Reserve that file for grading after both readers and all placements have been sealed. Preserve duplicate questions.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_ginger*.py
python -um experiments.ginger_inputs export
refresh_vectorai_receipt GINGER-INPUTS
python -um experiments.ginger_inputs verify
python -um experiments.ginger_read locations export
refresh_vectorai_receipt GINGER-LOCATIONS
python -um experiments.ginger_read locations verify
python -um experiments.ginger_read original export
refresh_vectorai_receipt GINGER-ORIGINAL-READS
python -um experiments.ginger_read original verify
```

## MK. Seal original transfer decisions

After MJ and MI, [use all 41 rules and 316 placements](GINGER-DECIDE.md). Preserve the distinction between [the answer and a placement's own pointer](GINGER-ASSOCIATION.md). These commands process the first reader only and require no target annotations.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_ginger*.py
python -um experiments.ginger_choose original scores export
refresh_vectorai_receipt GINGER-ORIGINAL-SCORES
python -um experiments.ginger_choose original scores verify
python -um experiments.ginger_choose original paths export
refresh_vectorai_receipt GINGER-ORIGINAL-PATHS
python -um experiments.ginger_choose original paths verify
```

## ML. Adapt one answer reader and pair the supplied-paragraph checks

[CUMIN](evidence/CUMIN.md) starts after ME. Training checks the frozen base model hashes, runs one full CPU pass, and writes an update to the private working directory. Budget roughly an hour on this machine. A separate process restores the trained parameters and compares initial and final predictions. Timings vary with load. The paired replay needs the anonymous title counts and public receipts. Full verification rebuilds the intermediate comparisons.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_cumin*.py
python -um experiments.cumin_train fit
refresh_vectorai_receipt CUMIN-TRAINED
python -um experiments.cumin_train verify
python -um experiments.cumin_pair groups
refresh_vectorai_receipt CUMIN-TITLES
python -um experiments.cumin_pair confirm
python -um experiments.cumin_pair export
refresh_vectorai_receipt CUMIN-PAIRED
python -um experiments.cumin_pair replay
python -um experiments.cumin_pair verify
```

## MM. Bound what symmetric expansion can recover

[SORREL](evidence/SORREL-LIMITS.md) uses the original reader after MG. Repeat every protected cost and the disjoint-set checks. Keep wide, narrow and whole-sentence guards separate. These counts require reference answers.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_sorrel_limits.py
python -um experiments.sorrel_limits original val export
refresh_vectorai_receipt SORREL-ORIGINAL-VAL-LIMIT
python -um experiments.sorrel_limits original val replay
python -um experiments.sorrel_limits original val verify
python -um experiments.sorrel_limits original eval export
refresh_vectorai_receipt SORREL-ORIGINAL-EVAL-LIMIT
python -um experiments.sorrel_limits original eval replay
python -um experiments.sorrel_limits original eval verify
```

## MN. Repair containment probabilities and audit ranking changes

[The original comparison](evidence/SORREL-ORDER.md) uses MC–MG and the pre-existing neural observations. The independent computation checks an order bound on every example and a bisection solution on every crop.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_sorrel_order.py
python -um experiments.sorrel_order original val export
refresh_vectorai_receipt SORREL-ORIGINAL-VAL-ORDER
python -um experiments.sorrel_order original val replay
python -um experiments.sorrel_order original val verify
python -um experiments.sorrel_order original eval export
refresh_vectorai_receipt SORREL-ORIGINAL-EVAL-ORDER
python -um experiments.sorrel_order original eval replay
python -um experiments.sorrel_order original eval verify
```

## MO. Reproduce interval coarsening on all original articles

[TARRAGON](evidence/TARRAGON-RESOLUTION.md) uses MC–MG and MN. Build with the native compiler and Python environment specified above. Each request reconstructs the physical interval population and solves at the five prescribed stopping rules. The replay compares all numerical outputs via per-panel hashes.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_tarragon*.py
python -um experiments.tarragon_resolution original val export
refresh_vectorai_receipt TARRAGON-ORIGINAL-VAL-RESOLUTION
python -um experiments.tarragon_resolution original val verify
python -um experiments.tarragon_resolution original eval export
refresh_vectorai_receipt TARRAGON-ORIGINAL-EVAL-RESOLUTION
python -um experiments.tarragon_resolution original eval verify
```

## MP. Test supervised reading with distractors on selection

[BORAGE selection](evidence/BORAGE-SELECTION.md) follows ML, MI and the original full-page observations. Use the same candidate parent and crop for both readers. The recorded neural digest is specific to the stated runtime. These are selection scores.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_borage*.py tests/test_cumin*.py
python -um experiments.cumin_read train export
refresh_vectorai_receipt CUMIN-READ-TRAIN
python -um experiments.cumin_read train verify
python -um experiments.borage_fit export
refresh_vectorai_receipt BORAGE-FITTED
python -um experiments.borage_fit verify
python -um experiments.borage_score val scores export
refresh_vectorai_receipt BORAGE-VAL-SCORES
python -um experiments.borage_score val scores verify
python -um experiments.borage_score val choices export
refresh_vectorai_receipt BORAGE-VAL-CHOICES
python -um experiments.borage_score val choices verify
python -um experiments.borage_grade val qa export
refresh_vectorai_receipt BORAGE-VAL-QA
python -um experiments.borage_grade val qa replay
python -um experiments.borage_grade val qa verify
python -um experiments.borage_score val views export
refresh_vectorai_receipt BORAGE-VAL-VIEWS
python -um experiments.borage_score val views verify
python -um experiments.borage_grade val display export
refresh_vectorai_receipt BORAGE-VAL-DISPLAY
python -um experiments.borage_grade val display replay
python -um experiments.borage_grade val display verify
python -um experiments.borage_pair val export
refresh_vectorai_receipt BORAGE-VAL-PAIRED
python -um experiments.borage_pair val replay
python -um experiments.borage_pair val verify
```

## MQ. Choose one solving rule per reader without transfer labels

[TARRAGON selection](evidence/TARRAGON-SELECTION.md) follows MP and MM through MO. Include all the additional adapted controls and apply the same source constraints. The last three commands export, replay and independently check the paired comparison.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_sorrel*.py tests/test_tarragon*.py
python -um experiments.sorrel_limits trained val export
refresh_vectorai_receipt SORREL-TRAINED-VAL-LIMIT
python -um experiments.sorrel_limits trained val replay
python -um experiments.sorrel_limits trained val verify
python -um experiments.sorrel_order trained val export
refresh_vectorai_receipt SORREL-TRAINED-VAL-ORDER
python -um experiments.sorrel_order trained val replay
python -um experiments.sorrel_order trained val verify
python -um experiments.tarragon_resolution trained val export
refresh_vectorai_receipt TARRAGON-TRAINED-VAL-RESOLUTION
python -um experiments.tarragon_resolution trained val verify
python -um experiments.tarragon_controls val export
refresh_vectorai_receipt TARRAGON-CONTROL-VAL
python -um experiments.tarragon_controls val verify
python -um experiments.tarragon_place original val export
refresh_vectorai_receipt TARRAGON-ORIGINAL-VAL-PATHS
python -um experiments.tarragon_place original val verify
python -um experiments.tarragon_place trained val export
refresh_vectorai_receipt TARRAGON-TRAINED-VAL-PATHS
python -um experiments.tarragon_place trained val verify
python -um experiments.tarragon_grade val export
refresh_vectorai_receipt TARRAGON-VAL-GRADED
python -um experiments.tarragon_grade val replay
python -um experiments.tarragon_grade val verify
```

## MR. Lock 1,040 English views per question

After MK and MQ, preserve both [the original transfer study](GINGER-LOCK.md) and [the additional interval choices](TARRAGON-TRANSFER.md). Complete and verify the English predictions before any access to transfer grades. The lock binds earlier receipts to both sets of predictions.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_ginger*.py tests/test_tarragon*.py
python -um experiments.ginger_read trained export
refresh_vectorai_receipt GINGER-TRAINED-READS
python -um experiments.ginger_read trained verify
python -um experiments.ginger_choose trained scores export
refresh_vectorai_receipt GINGER-TRAINED-SCORES
python -um experiments.ginger_choose trained scores verify
python -um experiments.ginger_choose trained paths export
refresh_vectorai_receipt GINGER-TRAINED-PATHS
python -um experiments.ginger_choose trained paths verify
python -um experiments.tarragon_transfer original export
refresh_vectorai_receipt TARRAGON-ORIGINAL-ENGLISH
python -um experiments.tarragon_transfer original verify
python -um experiments.tarragon_transfer trained export
refresh_vectorai_receipt TARRAGON-TRAINED-ENGLISH
python -um experiments.tarragon_transfer trained verify
```

```sh
refresh_vectorai_receipt GINGER-EVAL-PREDICTIONS
shasum -c GINGER-EVAL-PREDICTIONS.sha256
```

## MS. Test both English comparisons at the frozen thresholds

[GINGER](evidence/GINGER.md) and [TARRAGON English](evidence/TARRAGON-ENGLISH.md) follow MR. Use all 1,031 requests. The anonymous aggregates support replay. Full verification additionally requires the original inputs and intermediate numerical records.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
shasum -c GINGER-EVAL-PREDICTIONS.sha256
python -m pytest -q tests/test_ginger*.py tests/test_tarragon*.py
python -um experiments.ginger_grade export
refresh_vectorai_receipt GINGER-GRADED
python -um experiments.ginger_grade replay
python -um experiments.ginger_grade verify
python -um experiments.tarragon_grade english export
refresh_vectorai_receipt TARRAGON-ENGLISH-GRADED
python -um experiments.tarragon_grade english replay
python -um experiments.tarragon_grade english verify
```

## MT. Test whether a larger reader responds to human edits

[DAISY](evidence/DAISY.md) uses the same exposures as LR and the existing Qwen3 4B four-bit model. Initialize the frozen model environment as in the earlier gathered-path runs. The separate Python 3.11 executable uses MLX 0.27.1. The input and fitted rule commands use the project environment. Readouts are resumable only with matching signatures. Allow several hours for the three source passes.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_daisy*.py tests/test_clover*.py
python -um experiments.daisy_inputs
refresh_vectorai_receipt DAISY-INPUTS
/opt/homebrew/bin/python3.11 -um experiments.daisy_pilot
refresh_vectorai_receipt DAISY-PILOT
/opt/homebrew/bin/python3.11 -um experiments.daisy_read train
refresh_vectorai_receipt DAISY-TRAIN-READ
/opt/homebrew/bin/python3.11 -um experiments.daisy_read dev
refresh_vectorai_receipt DAISY-DEV-READ
/opt/homebrew/bin/python3.11 -um experiments.daisy_read test
refresh_vectorai_receipt DAISY-TEST-READ
python -um experiments.clover_fit daisy
refresh_vectorai_receipt CLOVER-DAISY-FIT
python -um experiments.clover_predict daisy dev
refresh_vectorai_receipt CLOVER-DAISY-DEV-VOTES
python -um experiments.clover_grade daisy dev export
refresh_vectorai_receipt CLOVER-DAISY-CHOICE
python -um experiments.clover_grade daisy dev replay
python -um experiments.clover_grade daisy dev verify
python -um experiments.clover_predict daisy test
refresh_vectorai_receipt CLOVER-DAISY-TEST-VOTES
python -um experiments.clover_grade daisy test export
refresh_vectorai_receipt CLOVER-DAISY-COMPARISONS
python -um experiments.clover_grade daisy test replay
python -um experiments.clover_grade daisy test verify
```

## MU. Assess trained reading on every Natural Questions page

After MP, use the same trained reader on all 7,830 evaluation pages. Verify the recurrent source coordinates before comparing the two independent readers in [BORAGE](evidence/BORAGE.md). Account for the refitted thresholds and retain wrong, refused and multi-part cases.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_borage*.py tests/test_cumin*.py
python -um experiments.cumin_read validation export
refresh_vectorai_receipt CUMIN-READ-VALIDATION
python -um experiments.cumin_read validation verify
python -um experiments.borage_score eval scores export
refresh_vectorai_receipt BORAGE-EVAL-SCORES
python -um experiments.borage_score eval scores verify
python -um experiments.borage_score eval choices export
refresh_vectorai_receipt BORAGE-EVAL-CHOICES
python -um experiments.borage_score eval choices verify
python -um experiments.borage_score eval views export
refresh_vectorai_receipt BORAGE-EVAL-VIEWS
python -um experiments.borage_score eval views verify
python -um experiments.borage_grade eval qa export
refresh_vectorai_receipt BORAGE-EVAL-QA
python -um experiments.borage_grade eval qa replay
python -um experiments.borage_grade eval qa verify
python -um experiments.borage_grade eval display export
refresh_vectorai_receipt BORAGE-EVAL-DISPLAY
python -um experiments.borage_grade eval display replay
python -um experiments.borage_grade eval display verify
python -um experiments.borage_pair eval export
refresh_vectorai_receipt BORAGE-EVAL-PAIRED
python -um experiments.borage_pair eval replay
python -um experiments.borage_pair eval verify
```

## MV. Vary source resolution at fixed display sizes

Use the original and adapted reader receipts in MO, MQ and MU. Keep the two readers separate during inference. First verify the trained consistency corrections and numerical solver, then compute the extended controls and [full 1,040-policy check](evidence/TARRAGON.md).

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_sorrel*.py tests/test_tarragon*.py
python -um experiments.sorrel_limits trained eval export
refresh_vectorai_receipt SORREL-TRAINED-EVAL-LIMIT
python -um experiments.sorrel_limits trained eval replay
python -um experiments.sorrel_limits trained eval verify
python -um experiments.sorrel_order trained eval export
refresh_vectorai_receipt SORREL-TRAINED-EVAL-ORDER
python -um experiments.sorrel_order trained eval replay
python -um experiments.sorrel_order trained eval verify
python -um experiments.tarragon_resolution trained eval export
refresh_vectorai_receipt TARRAGON-TRAINED-EVAL-RESOLUTION
python -um experiments.tarragon_resolution trained eval verify
python -um experiments.tarragon_controls eval export
refresh_vectorai_receipt TARRAGON-CONTROL-EVAL
python -um experiments.tarragon_controls eval verify
python -um experiments.tarragon_place original eval export
refresh_vectorai_receipt TARRAGON-ORIGINAL-EVAL-PATHS
python -um experiments.tarragon_place original eval verify
python -um experiments.tarragon_place trained eval export
refresh_vectorai_receipt TARRAGON-TRAINED-EVAL-PATHS
python -um experiments.tarragon_place trained eval verify
python -um experiments.tarragon_grade eval export
refresh_vectorai_receipt TARRAGON-EVAL-GRADED
python -um experiments.tarragon_grade eval replay
python -um experiments.tarragon_grade eval verify
```

## MW. Keep every complete public passage

Use the earlier matched screens at each width, first for fitting on 887 questions and then on all 7,830. The [SAFFRON](evidence/SAFFRON.md) grade independently checks visibility obligations, earlier reader counts and what would be possible if a label-aware analyst could select the answer from the same finite menu.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_saffron*.py
python -um experiments.saffron_fit export
refresh_vectorai_receipt SAFFRON-FITTED
python -um experiments.saffron_fit replay
python -um experiments.saffron_fit verify
python -um experiments.saffron_choices val export
refresh_vectorai_receipt SAFFRON-VAL-CHOICES
python -um experiments.saffron_choices val verify
python -um experiments.saffron_choices eval export
refresh_vectorai_receipt SAFFRON-EVAL-CHOICES
python -um experiments.saffron_choices eval verify
python -um experiments.saffron_grade val export
refresh_vectorai_receipt SAFFRON-VAL-GRADED
python -um experiments.saffron_grade val replay
python -um experiments.saffron_grade val verify
python -um experiments.saffron_grade eval export
refresh_vectorai_receipt SAFFRON-EVAL-GRADED
python -um experiments.saffron_grade eval replay
python -um experiments.saffron_grade eval verify
```

## MX. Compare a compact joint reader with matched neural controls

Run [SUMAC](evidence/SUMAC.md) in the main environment with Python 3.13 and MLX 0.32.5. Use the existing ninth-layer retrieval vectors and training targets from ROWAN plus the earlier HEMLOCK addresses. Fit only under a fresh output directory with no prior checkpoints. The selected model, direct comparison and one-update control each get their own optimization. Keep grading separate. The replay verifies the trial tables from anonymous totals alone. The verification step repeats every underlying comparison.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_sumac*.py
python -um experiments.sumac_train solve pilot
refresh_vectorai_receipt SUMAC-PILOT-SOLVE-TRAINED
python -um experiments.sumac_train solve check_pilot
python -um experiments.sumac_train step pilot
refresh_vectorai_receipt SUMAC-PILOT-STEP-TRAINED
python -um experiments.sumac_train step check_pilot
python -um experiments.sumac_train direct pilot
refresh_vectorai_receipt SUMAC-PILOT-DIRECT-TRAINED
python -um experiments.sumac_train direct check_pilot
python -um experiments.sumac_train solve fit
refresh_vectorai_receipt SUMAC-SOLVE-TRAINED
python -um experiments.sumac_train solve verify
python -um experiments.sumac_train step fit
refresh_vectorai_receipt SUMAC-STEP-TRAINED
python -um experiments.sumac_train step verify
python -um experiments.sumac_train direct fit
refresh_vectorai_receipt SUMAC-DIRECT-TRAINED
python -um experiments.sumac_train direct verify
python -um experiments.sumac_pairs export
refresh_vectorai_receipt SUMAC-PAIRS
python -um experiments.sumac_pairs verify
python -um experiments.sumac_grade export
refresh_vectorai_receipt SUMAC-GRADED
python -um experiments.sumac_grade replay
python -um experiments.sumac_grade verify
```

## MY. Bound semantic zoom over any legal set of words

Reproduce all title rows in MW before combining them with the [BASIL](evidence/BASIL.md) diagnostic. The small synthetic examples enumerate all word subsets to check the minimal-cover search. The primary estimates are answer-key ceilings with obligations carried through all levels.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_basil*.py
python -um experiments.basil_grade val export
refresh_vectorai_receipt BASIL-VAL-GRADED
python -um experiments.basil_grade val replay
python -um experiments.basil_grade val verify
python -um experiments.basil_grade eval export
refresh_vectorai_receipt BASIL-EVAL-GRADED
python -um experiments.basil_grade eval replay
python -um experiments.basil_grade eval verify
```

## MZ. Exact placement for a fixed prediction order

[PEPPER](evidence/PEPPER.md) needs the trained TARRAGON path inputs, SAFFRON commitments and BASIL upper bounds. Keep the 887-row choice before the 7,830-row test. Replay uses saved aggregates. Verification rebuilds the choices and grades from private inputs.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_pepper*.py
python -um experiments.pepper_place val pilot
python -um experiments.pepper_place val export
refresh_vectorai_receipt PEPPER-VAL-VIEWS
python -um experiments.pepper_place val verify
python -um experiments.pepper_grade val export
refresh_vectorai_receipt PEPPER-VAL-GRADED
python -um experiments.pepper_grade val replay
python -um experiments.pepper_grade val verify
python -um experiments.pepper_place eval export
refresh_vectorai_receipt PEPPER-EVAL-VIEWS
python -um experiments.pepper_place eval verify
python -um experiments.pepper_grade eval export
refresh_vectorai_receipt PEPPER-EVAL-GRADED
python -um experiments.pepper_grade eval replay
python -um experiments.pepper_grade eval verify
```

## NA. Construct a source-isolated hard-negative fitting panel

[ALMOND](evidence/ALMOND-INPUTS.md) uses earlier CARAWAY and CUMIN inputs and all 16 pinned training files. Cache one download at a time. Export resumes from a verified contiguous prefix. To check a reconstruction independently after the listed steps, run `python -um experiments.almond_inputs rebuild`. This downloads each file again. The pilot checks the CPU reference, a scalar gradient implementation and exact repeated updates on MLX.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_almond*.py
python -um experiments.almond_exclude export
refresh_vectorai_receipt ALMOND-EXCLUDED
python -um experiments.almond_exclude verify
python -um experiments.almond_inputs pilot
python -um experiments.almond_inputs export
refresh_vectorai_receipt ALMOND-INPUTS
python -um experiments.almond_inputs verify
python -um experiments.almond_pilot export
refresh_vectorai_receipt ALMOND-PILOT
python -um experiments.almond_pilot verify
```

## NB. Test a stop before the first full read after open retrieval

[MANGO](evidence/MANGO.md) reuses the unmarked YEW forecasts, all three SUMAC models, full PEAR receipt comparisons and 11 paid response prices. Seal the work and all rankings on both queues before scoring. The replay action rebuilds summaries, fixed mixtures and paired intervals from the released article counts.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_mango*.py
python -um experiments.mango_capture pilot export
refresh_vectorai_receipt MANGO-PILOT-VIEWS
python -um experiments.mango_capture pilot verify
python -um experiments.mango_capture tune export
refresh_vectorai_receipt MANGO-TUNE-VIEWS
python -um experiments.mango_capture tune verify
python -um experiments.mango_capture check export
refresh_vectorai_receipt MANGO-CHECK-VIEWS
python -um experiments.mango_capture check verify
python -um experiments.mango_work pilot export
refresh_vectorai_receipt MANGO-PILOT-BUDGETS
python -um experiments.mango_work pilot verify
python -um experiments.mango_work tune export
refresh_vectorai_receipt MANGO-TUNE-BUDGETS
python -um experiments.mango_work tune verify
python -um experiments.mango_work check export
refresh_vectorai_receipt MANGO-CHECK-BUDGETS
python -um experiments.mango_work check verify
python -um experiments.mango_grade tune export
refresh_vectorai_receipt MANGO-TUNE-GRADED
python -um experiments.mango_grade tune replay
python -um experiments.mango_grade tune verify
python -um experiments.mango_grade check export
refresh_vectorai_receipt MANGO-CHECK-GRADED
python -um experiments.mango_grade check replay
python -um experiments.mango_grade check verify
```

## NC. Reconstruct the original inputs and every competing placement

[Read contract](ALMOND-READ.md) · [Earlier training panel](evidence/ALMOND-INPUTS.md). Use the CARAWAY and CUMIN reading archives and all original and adapted decisions through PEPPER. Rebuild the neural inputs from unmarked pages, then independently reconstruct the earlier measurements, including all 930 direct displays. The tables contain hashes of private intermediate files. The history program sees labels only for grading the earlier methods. The training program cannot open those intermediate files through its data loader.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_almond*.py
python -um experiments.almond_pieces export
refresh_vectorai_receipt ALMOND-PIECES
python -um experiments.almond_pieces verify
python -um experiments.almond_history val export
refresh_vectorai_receipt ALMOND-VAL-PRIOR
python -um experiments.almond_history val replay
python -um experiments.almond_history val verify
python -um experiments.almond_history eval export
refresh_vectorai_receipt ALMOND-EVAL-PRIOR
python -um experiments.almond_history eval replay
python -um experiments.almond_history eval verify
```

## ND. Fit a negation reader under three matched losses

[MYRTLE](MYRTLE.md) uses the CondaQA inventories and exact displayed text from BLUEBELL, plus the same underlying multilingual reader as the earlier frozen comparison. Use a separate working copy. See the [original pilot failure](MYRTLE-STABILITY.md), [deterministic gradient correction](MYRTLE-PULLBACK.md) and [input audit](MYRTLE-COUNTS.md). The first pilot in this list writes a new record if absent. The second compares the same twelve steps. Only the corrected pilot belongs to this run. Keep the earlier failed receipt separate. Fit and reload each selected epoch before opening the new [test decisions](MYRTLE-CHECK.md). The GPU path requires MLX and a compatible Metal device.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_myrtle*.py
python -um experiments.myrtle_inputs export
refresh_vectorai_receipt MYRTLE-INPUTS
python -um experiments.myrtle_inputs verify
python -um experiments.myrtle_buckets
refresh_vectorai_receipt MYRTLE-BUCKETS
python -um experiments.myrtle_pilot
python -um experiments.myrtle_pilot
refresh_vectorai_receipt MYRTLE-PILOT
python -um experiments.myrtle_train fit ordinary
refresh_vectorai_receipt MYRTLE-ORDINARY-TRAINED
python -um experiments.myrtle_train verify ordinary
python -um experiments.myrtle_train fit joint
refresh_vectorai_receipt MYRTLE-JOINT-TRAINED
python -um experiments.myrtle_train verify joint
python -um experiments.myrtle_train fit shuffle
refresh_vectorai_receipt MYRTLE-SHUFFLE-TRAINED
python -um experiments.myrtle_train verify shuffle
```

## NE. Give the fixed controls all earlier source orderings

[QUINCE](evidence/QUINCE.md) uses both YEW development queues, MANGO forecasts and previous NEARBY, GATHER and RESCUE models. Keep the two stages in order. Public replay requires the earlier MANGO article counts and the QUINCE dictionaries. Regenerating the orders or verifying the scores requires the private unmarked inputs and reader weights. The [CSV correction](QUINCE-METRICS.md) leaves the first tuning dictionary unchanged.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_quince*.py
python -um experiments.quince_capture pilot export
refresh_vectorai_receipt QUINCE-PILOT-ORDERS
python -um experiments.quince_capture pilot verify
python -um experiments.quince_capture tune export
refresh_vectorai_receipt QUINCE-TUNE-ORDERS
python -um experiments.quince_capture tune verify
python -um experiments.quince_capture check export
refresh_vectorai_receipt QUINCE-CHECK-ORDERS
python -um experiments.quince_capture check verify
python -um experiments.quince_fixed tune export
refresh_vectorai_receipt QUINCE-TUNE-FIXED
python -um experiments.quince_fixed tune replay
python -um experiments.quince_fixed tune verify
python -um experiments.quince_fixed check export
refresh_vectorai_receipt QUINCE-CHECK-FIXED
python -um experiments.quince_fixed check replay
python -um experiments.quince_fixed check verify
```

## NF. Charge a variable-length search against a shared budget

[PAPAYA](evidence/PAPAYA.md) needs the QUINCE controls, original PEAR traces and the tuning score distribution used in RESCUE. Use the same private caches only for generation or verification. The two public grade replays use anonymous article sums. Keep the two queues in order. The [probability repair](PAPAYA-PRECISION.md) precedes any new calibration or evaluation.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_papaya*.py
python -um experiments.papaya_path pilot export
refresh_vectorai_receipt PAPAYA-PILOT-PATHS
python -um experiments.papaya_path pilot verify
python -um experiments.papaya_path tune export
refresh_vectorai_receipt PAPAYA-TUNE-PATHS
python -um experiments.papaya_path tune verify
python -um experiments.papaya_path check export
refresh_vectorai_receipt PAPAYA-CHECK-PATHS
python -um experiments.papaya_path check verify
python -um experiments.papaya_order pilot export
refresh_vectorai_receipt PAPAYA-PILOT-ORDERS
python -um experiments.papaya_order pilot verify
python -um experiments.papaya_order tune export
refresh_vectorai_receipt PAPAYA-TUNE-ORDERS
python -um experiments.papaya_order tune verify
python -um experiments.papaya_order check export
refresh_vectorai_receipt PAPAYA-CHECK-ORDERS
python -um experiments.papaya_order check verify
python -um experiments.papaya_grade tune export
refresh_vectorai_receipt PAPAYA-TUNE-GRADED
python -um experiments.papaya_grade tune replay
python -um experiments.papaya_grade tune verify
python -um experiments.papaya_grade check export
refresh_vectorai_receipt PAPAYA-CHECK-GRADED
python -um experiments.papaya_grade check replay
python -um experiments.papaya_grade check verify
```

## NG. Reallocate on every paired sample

Run [GUAVA](GUAVA.md) after NF. Preserve all eight candidate paths and the 43 earlier policies. The driver checks the original decisions, reproduces every point comparison, recomputes 10,000 queue allocations per policy and verifies sampled sequences against explicit copies.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_guava*.py
python -um experiments.guava tune export
refresh_vectorai_receipt GUAVA-TUNE-GRADED
python -um experiments.guava tune verify
python -um experiments.guava check export
refresh_vectorai_receipt GUAVA-CHECK-GRADED
python -um experiments.guava check verify
```

## NH. Reconsider the next purchase after every paid reply

Run [LYCHEE](LYCHEE.md) after NG. Keep the two queues in order. The first-queue catalogue supplies the locked selection. The second queue never grades the remaining alternatives.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_lychee*.py
python -um experiments.lychee_bids pilot export
refresh_vectorai_receipt LYCHEE-PILOT-BIDS
python -um experiments.lychee_bids pilot verify
python -um experiments.lychee_bids tune export
refresh_vectorai_receipt LYCHEE-TUNE-BIDS
python -um experiments.lychee_bids tune verify
python -um experiments.lychee_bids check export
refresh_vectorai_receipt LYCHEE-CHECK-BIDS
python -um experiments.lychee_bids check verify
python -um experiments.lychee_grade tune export
refresh_vectorai_receipt LYCHEE-TUNE-GRADED
python -um experiments.lychee_grade tune verify
python -um experiments.lychee_grade check export
refresh_vectorai_receipt LYCHEE-CHECK-GRADED
python -um experiments.lychee_grade check verify
```

## NI. Bound which errors can be fixed after the last purchase

Run [FIG](FIG.md) after NH. Keep the purchased cells fixed. Gold labels enter only the diagnostic and witness checks.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_fig.py
python -um experiments.fig export
refresh_vectorai_receipt FIG-REPORT
python -um experiments.fig verify
```

## NJ. Measure correct responses to negation at every width

After ND, rebuild every selected reader from its verified checkpoint and grade the unchanged [test plan](MYRTLE-CHECK.md). The [comparison](evidence/MYRTLE.md) uses aggregate earlier BLUEBELL and DAISY results. Exact repeats require the original batch geometry. The separate right-padding test deliberately changes that geometry.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_myrtle*.py
python -um experiments.myrtle_read frozen export
refresh_vectorai_receipt MYRTLE-FROZEN-VIEWS
python -um experiments.myrtle_read frozen verify
python -um experiments.myrtle_read ordinary export
refresh_vectorai_receipt MYRTLE-ORDINARY-VIEWS
python -um experiments.myrtle_read ordinary verify
python -um experiments.myrtle_read joint export
refresh_vectorai_receipt MYRTLE-JOINT-VIEWS
python -um experiments.myrtle_read joint verify
python -um experiments.myrtle_read shuffle export
refresh_vectorai_receipt MYRTLE-SHUFFLE-VIEWS
python -um experiments.myrtle_read shuffle verify
python -um experiments.myrtle_grade export
refresh_vectorai_receipt MYRTLE-GRADED
python -um experiments.myrtle_grade replay
python -um experiments.myrtle_grade verify
```

## NK. Construct every unmarked quote branch and check isolation

[HAZEL](HAZEL.md) uses all 100 earlier book records and MAGNOLIA nominations, plus the same Qwen3 4B reader as DAISY. Keep MLX 0.27.1 in the reader environment. The [pilot](HAZEL-PILOT.md) writes new CSV files in a clean replication. Its timing will vary. Reconstruct prompts and book boundaries before taking the measurements in [the full schedule](HAZEL-READ.md).

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_hazel*.py
python -um experiments.hazel_inputs pilot export
refresh_vectorai_receipt HAZEL-PILOT-INPUTS
python -um experiments.hazel_inputs pilot verify
python -um experiments.hazel_inputs train export
refresh_vectorai_receipt HAZEL-TRAIN-INPUTS
python -um experiments.hazel_inputs train verify
python -um experiments.hazel_inputs val export
refresh_vectorai_receipt HAZEL-VAL-INPUTS
python -um experiments.hazel_inputs val verify
python -um experiments.hazel_inputs test export
refresh_vectorai_receipt HAZEL-TEST-INPUTS
python -um experiments.hazel_inputs test verify
/opt/homebrew/bin/python3.11 -um experiments.hazel_pilot
refresh_vectorai_receipt HAZEL-PILOT
```

## NL. Decide what to return after the final purchase

[MINT](MINT.md) uses the complete candidate and reader traces from MANGO to LYCHEE. Load the original paid endpoint data and build the native kernel with the earlier native extension environment. Commit the 2,400 [rules](MINT-RULES.md) for all paths and both queues before selecting on the first. The article summaries expand duplicate decisions for fixed competitors and preserve all charged reads. Recheck the second queue using only the locked choices.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_mint*.py
python -um experiments.mint_inputs pilot export
refresh_vectorai_receipt MINT-PILOT-INPUTS
python -um experiments.mint_inputs pilot verify
python -um experiments.mint_inputs tune export
refresh_vectorai_receipt MINT-TUNE-INPUTS
python -um experiments.mint_inputs tune verify
python -um experiments.mint_inputs check export
refresh_vectorai_receipt MINT-CHECK-INPUTS
python -um experiments.mint_inputs check verify
python -um experiments.mint_rules pilot export
refresh_vectorai_receipt MINT-PILOT-RULES
python -um experiments.mint_rules pilot verify
python -um experiments.mint_rules tune export
refresh_vectorai_receipt MINT-TUNE-RULES
python -um experiments.mint_rules tune verify
python -um experiments.mint_rules check export
refresh_vectorai_receipt MINT-CHECK-RULES
python -um experiments.mint_rules check verify
python -um experiments.mint_grade tune export
refresh_vectorai_receipt MINT-TUNE-GRADED
python -um experiments.mint_grade tune verify
python -um experiments.mint_grade check export
refresh_vectorai_receipt MINT-CHECK-GRADED
python -um experiments.mint_grade check verify
```

## NM. Compare three normalizations on the same fit requests

Start after NA and NC. Keep the 10,946 eligible training requests and 1,448 checks. [ALMOND](ALMOND-FIT.md) uses the same model at initialization, seed, examples and order for all three choices. Each training job writes only its best selected model. The next invocation reloads it and regenerates the logits on the held diagnostic.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_almond*.py
python -um experiments.almond_train local export
refresh_vectorai_receipt ALMOND-LOCAL-FIT
python -um experiments.almond_train local verify
python -um experiments.almond_train shared export
refresh_vectorai_receipt ALMOND-SHARED-FIT
python -um experiments.almond_train shared verify
python -um experiments.almond_train address export
refresh_vectorai_receipt ALMOND-ADDRESS-FIT
python -um experiments.almond_train address verify
```

## NN. Test insurance for lower-ranked evidence

[APRICOT](APRICOT.md) uses NL, preserving all its fixed options for repricing. Recompute the bids with the hidden posterior values replaced and the subsequent order changed. Select at 47 calls per 64 requests using the first queue alone. See the [rules](APRICOT-RULES.md) and [two separate outcomes](evidence/APRICOT.md).

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_apricot*.py
python -um experiments.apricot_bids pilot export
refresh_vectorai_receipt APRICOT-PILOT-OFFERS
python -um experiments.apricot_bids pilot verify
python -um experiments.apricot_bids tune export
refresh_vectorai_receipt APRICOT-TUNE-OFFERS
python -um experiments.apricot_bids tune verify
python -um experiments.apricot_bids check export
refresh_vectorai_receipt APRICOT-CHECK-OFFERS
python -um experiments.apricot_bids check verify
python -um experiments.apricot_grade tune export
refresh_vectorai_receipt APRICOT-TUNE-GRADED
python -um experiments.apricot_grade tune verify
python -um experiments.apricot_grade check export
refresh_vectorai_receipt APRICOT-CHECK-GRADED
python -um experiments.apricot_grade check verify
```

## NO. Can reward for getting every edit right improve semantic zoom?

[LAVENDER](evidence/LAVENDER.md) uses the frozen DAISY and MYRTLE measurements. Reproduce the [signal selection](LAVENDER-FIT.md), all cross-fitted and full fits, the [optimization check](LAVENDER-STABILITY.md) and the paired comparisons in that order. Use the same LightGBM environment as MYRTLE.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_lavender*.py
python -um experiments.lavender_inputs dev export
refresh_vectorai_receipt LAVENDER-DEV-SCORES
python -um experiments.lavender_inputs dev verify
python -um experiments.lavender_inputs test export
refresh_vectorai_receipt LAVENDER-TEST-SCORES
python -um experiments.lavender_inputs test verify
python -um experiments.lavender_fit dev export
refresh_vectorai_receipt LAVENDER-DEV-VOTES
python -um experiments.lavender_fit dev verify
python -um experiments.lavender_fit test export
refresh_vectorai_receipt LAVENDER-TEST-VOTES
python -um experiments.lavender_fit test verify
python -um experiments.lavender_stability export
refresh_vectorai_receipt LAVENDER-STABILITY
python -um experiments.lavender_stability verify
python -um experiments.lavender_grade export
refresh_vectorai_receipt LAVENDER-GRADED
python -um experiments.lavender_grade replay
python -um experiments.lavender_grade verify
```

## NP. Can similar answers safely skip a first read?

[NECTARINE](evidence/NECTARINE.md) uses MANGO and QUINCE measurements, the LYCHEE offers and all MINT decisions. The [counterexample](NECTARINE-COUNTS.md) precedes signal computation. Fit on the first queue before opening the second queue for grading.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_nectarine*.py
python -um experiments.nectarine_signals pilot export
refresh_vectorai_receipt NECTARINE-PILOT-SIGNALS
python -um experiments.nectarine_signals pilot verify
python -um experiments.nectarine_signals tune export
refresh_vectorai_receipt NECTARINE-TUNE-SIGNALS
python -um experiments.nectarine_signals tune verify
python -um experiments.nectarine_signals check export
refresh_vectorai_receipt NECTARINE-CHECK-SIGNALS
python -um experiments.nectarine_signals check verify
python -um experiments.nectarine_grade tune export
refresh_vectorai_receipt NECTARINE-TUNE-GRADED
python -um experiments.nectarine_grade tune verify
python -um experiments.nectarine_grade check export
refresh_vectorai_receipt NECTARINE-CHECK-GRADED
python -um experiments.nectarine_grade check verify
```

## NQ. How informative are the first six copied tokens?

[HAZEL-FIRST](evidence/HAZEL-FIRST.md) uses the first four completed fitting records from the [reading plan](HAZEL-READ.md) and stored fitting labels. Recreate those measurements by running the train capture below after the earlier pilot, retaining the inputs and fixed shape. These tests read no validation or evaluation labels.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
/opt/homebrew/bin/python3.11 -um experiments.hazel_read train export
python -m pytest -q tests/test_hazel*.py
python -um experiments.hazel_first export
refresh_vectorai_receipt HAZEL-FIRST-COUNTS
python -um experiments.hazel_first verify
```

## NR. Verify the coverage score on the fitting books

[SYCAMORE](evidence/SYCAMORE-CHECK.md) uses the training inputs from NK and the original GUTEN geometry. It requires no new GPU replies. The rare-event check tests the optimum independently of the sweep.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_sycamore.py
python -um experiments.sycamore_check export
refresh_vectorai_receipt SYCAMORE-PROBE
python -um experiments.sycamore_check verify
```

## NS. Check the book reader on four fitting books

[SYCAMORE pilot](evidence/SYCAMORE-PILOT.md) requires the exposures from NQ and the older raw16 TULIP profile. The historical comparison also needs the earlier reports through MARIGOLD. The four fitting books are never counted as new evidence.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_sycamore*.py
python -um experiments.sycamore_fit pilot first fit
refresh_vectorai_receipt SYCAMORE-PILOT-FIRST
python -um experiments.sycamore_fit pilot first repeat
python -um experiments.sycamore_fit pilot prefix fit
refresh_vectorai_receipt SYCAMORE-PILOT-PREFIX
python -um experiments.sycamore_fit pilot prefix repeat
python -um experiments.sycamore_fit pilot copy fit
refresh_vectorai_receipt SYCAMORE-PILOT-COPY
python -um experiments.sycamore_fit pilot copy repeat
python -um experiments.sycamore_predict pilot export
refresh_vectorai_receipt SYCAMORE-PILOT-VIEWS
python -um experiments.sycamore_predict pilot verify
python -um experiments.sycamore_grade pilot export
refresh_vectorai_receipt SYCAMORE-PILOT-GRADED
python -um experiments.sycamore_grade pilot verify
python -um experiments.sycamore_report audit
python -um experiments.sycamore_report pilot
refresh_vectorai_receipt SYCAMORE-PILOT-SUMMARY
python -um experiments.sycamore_report pilot_check
```

## NT. Which limits survive when fewer words are visible?

[THISTLE](evidence/THISTLE.md) uses the frozen BLUEBELL views. The public replay regenerates both the exposure and edit comparisons from passage arrays without fitting a reader. Export and verify also need the original inputs and LAVENDER measurements. In the ceiling table −1 marks an unavailable observer check on training or development. Test has both observers.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_thistle.py
python -um experiments.thistle export
refresh_vectorai_receipt THISTLE-TABLES
python -um experiments.thistle replay
python -um experiments.thistle verify
```

## NU. Transfer context across a gap in the reader

[LINDEN](LINDEN.md) uses the [two acquisition points](LINDEN-FIT.md), [training and inference arithmetic](LINDEN-REPLAY.md) and the existing PINE, ROWAN and MAPLE training data. Requires the MLX environment. Reopen the selected checkpoint to check the held diagnostic as well as predictions. Training time includes concurrent work.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_linden*.py
python -um experiments.linden_pilot export
refresh_vectorai_receipt LINDEN-PILOT
python -um experiments.linden_pilot verify
python -um experiments.linden_fit flux export
refresh_vectorai_receipt LINDEN-FLUX-FIT
python -um experiments.linden_fit flux verify
```

## NV. Learn a sentence selection rule from related edits

[CATNIP](evidence/CATNIP.md) takes the same inputs as THISTLE. Fitting uses single-thread LightGBM and scikit-learn as in the main environment. The two `replay` commands recompute the comparisons from anonymous counts without the training data. The `verify` commands additionally reopen all source views and check every literal position.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_catnip*.py
python -um experiments.catnip_features export
refresh_vectorai_receipt CATNIP-FEATURES
python -um experiments.catnip_features verify
python -um experiments.catnip_fit export
refresh_vectorai_receipt CATNIP-FITTED
python -um experiments.catnip_fit verify
python -um experiments.catnip_views dev export
refresh_vectorai_receipt CATNIP-DEV-VIEWS
python -um experiments.catnip_views dev verify
python -um experiments.catnip_grade dev export
refresh_vectorai_receipt CATNIP-DEV-GRADED
python -um experiments.catnip_grade dev replay
python -um experiments.catnip_grade dev verify
python -um experiments.catnip_views test export
refresh_vectorai_receipt CATNIP-TEST-VIEWS
python -um experiments.catnip_views test verify
python -um experiments.catnip_grade test export
refresh_vectorai_receipt CATNIP-TEST-GRADED
python -um experiments.catnip_grade test replay
python -um experiments.catnip_grade test verify
```

## NW. Recompute the full-page reader and its matched direct alternatives

[ALMOND](evidence/ALMOND.md) has a public comparison that requires only the released counts. The command `python -um experiments.almond_public verify` reconstructs both historical prefixes and checks the 968 paired rows without a source page, private prediction or neural runtime. The longer reconstruction below also requires the earlier captures in NC, the trained variants in NM and the private inputs reconstructed by the preceding experiments. Both `almond_history` and `almond_pair` use those reconstructions, including for their own intermediate replay commands. Keep one numerical thread throughout and the earlier MLX and LightGBM environments.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_almond*.py
python -um experiments.almond_read origin train export
refresh_vectorai_receipt ALMOND-ORIGIN-READ-TRAIN
python -um experiments.almond_read origin train verify
python -um experiments.almond_read origin validation export
refresh_vectorai_receipt ALMOND-ORIGIN-READ-VALIDATION
python -um experiments.almond_read origin validation verify
python -um experiments.almond_read local train export
refresh_vectorai_receipt ALMOND-LOCAL-READ-TRAIN
python -um experiments.almond_read local train verify
python -um experiments.almond_read local validation export
refresh_vectorai_receipt ALMOND-LOCAL-READ-VALIDATION
python -um experiments.almond_read local validation verify
python -um experiments.almond_read shared train export
refresh_vectorai_receipt ALMOND-SHARED-READ-TRAIN
python -um experiments.almond_read shared train verify
python -um experiments.almond_read shared validation export
refresh_vectorai_receipt ALMOND-SHARED-READ-VALIDATION
python -um experiments.almond_read shared validation verify
python -um experiments.almond_read address train export
refresh_vectorai_receipt ALMOND-ADDRESS-READ-TRAIN
python -um experiments.almond_read address train verify
python -um experiments.almond_read address validation export
refresh_vectorai_receipt ALMOND-ADDRESS-READ-VALIDATION
python -um experiments.almond_read address validation verify
python -um experiments.almond_decide origin fit export
refresh_vectorai_receipt ALMOND-ORIGIN-FITTED
python -um experiments.almond_decide origin fit verify
python -um experiments.almond_decide origin val_scores export
refresh_vectorai_receipt ALMOND-ORIGIN-VAL-SCORES
python -um experiments.almond_decide origin val_scores verify
python -um experiments.almond_decide origin val_choices export
refresh_vectorai_receipt ALMOND-ORIGIN-VAL-CHOICES
python -um experiments.almond_decide origin val_choices verify
python -um experiments.almond_grade origin val_qa export
refresh_vectorai_receipt ALMOND-ORIGIN-VAL-QA
python -um experiments.almond_grade origin val_qa replay
python -um experiments.almond_grade origin val_qa verify
python -um experiments.almond_decide origin val_views export
refresh_vectorai_receipt ALMOND-ORIGIN-VAL-VIEWS
python -um experiments.almond_decide origin val_views verify
python -um experiments.almond_grade origin val_display export
refresh_vectorai_receipt ALMOND-ORIGIN-VAL-DISPLAY
python -um experiments.almond_grade origin val_display replay
python -um experiments.almond_grade origin val_display verify
python -um experiments.almond_decide origin eval_scores export
refresh_vectorai_receipt ALMOND-ORIGIN-EVAL-SCORES
python -um experiments.almond_decide origin eval_scores verify
python -um experiments.almond_decide origin eval_choices export
refresh_vectorai_receipt ALMOND-ORIGIN-EVAL-CHOICES
python -um experiments.almond_decide origin eval_choices verify
python -um experiments.almond_decide origin eval_views export
refresh_vectorai_receipt ALMOND-ORIGIN-EVAL-VIEWS
python -um experiments.almond_decide origin eval_views verify
python -um experiments.almond_decide local fit export
refresh_vectorai_receipt ALMOND-LOCAL-FITTED
python -um experiments.almond_decide local fit verify
python -um experiments.almond_decide local val_scores export
refresh_vectorai_receipt ALMOND-LOCAL-VAL-SCORES
python -um experiments.almond_decide local val_scores verify
python -um experiments.almond_decide local val_choices export
refresh_vectorai_receipt ALMOND-LOCAL-VAL-CHOICES
python -um experiments.almond_decide local val_choices verify
python -um experiments.almond_grade local val_qa export
refresh_vectorai_receipt ALMOND-LOCAL-VAL-QA
python -um experiments.almond_grade local val_qa replay
python -um experiments.almond_grade local val_qa verify
python -um experiments.almond_decide local val_views export
refresh_vectorai_receipt ALMOND-LOCAL-VAL-VIEWS
python -um experiments.almond_decide local val_views verify
python -um experiments.almond_grade local val_display export
refresh_vectorai_receipt ALMOND-LOCAL-VAL-DISPLAY
python -um experiments.almond_grade local val_display replay
python -um experiments.almond_grade local val_display verify
python -um experiments.almond_decide local eval_scores export
refresh_vectorai_receipt ALMOND-LOCAL-EVAL-SCORES
python -um experiments.almond_decide local eval_scores verify
python -um experiments.almond_decide local eval_choices export
refresh_vectorai_receipt ALMOND-LOCAL-EVAL-CHOICES
python -um experiments.almond_decide local eval_choices verify
python -um experiments.almond_decide local eval_views export
refresh_vectorai_receipt ALMOND-LOCAL-EVAL-VIEWS
python -um experiments.almond_decide local eval_views verify
python -um experiments.almond_decide shared fit export
refresh_vectorai_receipt ALMOND-SHARED-FITTED
python -um experiments.almond_decide shared fit verify
python -um experiments.almond_decide shared val_scores export
refresh_vectorai_receipt ALMOND-SHARED-VAL-SCORES
python -um experiments.almond_decide shared val_scores verify
python -um experiments.almond_decide shared val_choices export
refresh_vectorai_receipt ALMOND-SHARED-VAL-CHOICES
python -um experiments.almond_decide shared val_choices verify
python -um experiments.almond_grade shared val_qa export
refresh_vectorai_receipt ALMOND-SHARED-VAL-QA
python -um experiments.almond_grade shared val_qa replay
python -um experiments.almond_grade shared val_qa verify
python -um experiments.almond_decide shared val_views export
refresh_vectorai_receipt ALMOND-SHARED-VAL-VIEWS
python -um experiments.almond_decide shared val_views verify
python -um experiments.almond_grade shared val_display export
refresh_vectorai_receipt ALMOND-SHARED-VAL-DISPLAY
python -um experiments.almond_grade shared val_display replay
python -um experiments.almond_grade shared val_display verify
python -um experiments.almond_decide shared eval_scores export
refresh_vectorai_receipt ALMOND-SHARED-EVAL-SCORES
python -um experiments.almond_decide shared eval_scores verify
python -um experiments.almond_decide shared eval_choices export
refresh_vectorai_receipt ALMOND-SHARED-EVAL-CHOICES
python -um experiments.almond_decide shared eval_choices verify
python -um experiments.almond_decide shared eval_views export
refresh_vectorai_receipt ALMOND-SHARED-EVAL-VIEWS
python -um experiments.almond_decide shared eval_views verify
python -um experiments.almond_decide address fit export
refresh_vectorai_receipt ALMOND-ADDRESS-FITTED
python -um experiments.almond_decide address fit verify
python -um experiments.almond_decide address val_scores export
refresh_vectorai_receipt ALMOND-ADDRESS-VAL-SCORES
python -um experiments.almond_decide address val_scores verify
python -um experiments.almond_decide address val_choices export
refresh_vectorai_receipt ALMOND-ADDRESS-VAL-CHOICES
python -um experiments.almond_decide address val_choices verify
python -um experiments.almond_grade address val_qa export
refresh_vectorai_receipt ALMOND-ADDRESS-VAL-QA
python -um experiments.almond_grade address val_qa replay
python -um experiments.almond_grade address val_qa verify
python -um experiments.almond_decide address val_views export
refresh_vectorai_receipt ALMOND-ADDRESS-VAL-VIEWS
python -um experiments.almond_decide address val_views verify
python -um experiments.almond_grade address val_display export
refresh_vectorai_receipt ALMOND-ADDRESS-VAL-DISPLAY
python -um experiments.almond_grade address val_display replay
python -um experiments.almond_grade address val_display verify
python -um experiments.almond_decide address eval_scores export
refresh_vectorai_receipt ALMOND-ADDRESS-EVAL-SCORES
python -um experiments.almond_decide address eval_scores verify
python -um experiments.almond_decide address eval_choices export
refresh_vectorai_receipt ALMOND-ADDRESS-EVAL-CHOICES
python -um experiments.almond_decide address eval_choices verify
python -um experiments.almond_decide address eval_views export
refresh_vectorai_receipt ALMOND-ADDRESS-EVAL-VIEWS
python -um experiments.almond_decide address eval_views verify
python -um experiments.almond_grade origin eval_qa export
refresh_vectorai_receipt ALMOND-ORIGIN-EVAL-QA
python -um experiments.almond_grade origin eval_qa replay
python -um experiments.almond_grade origin eval_qa verify
python -um experiments.almond_grade origin eval_display export
refresh_vectorai_receipt ALMOND-ORIGIN-EVAL-DISPLAY
python -um experiments.almond_grade origin eval_display replay
python -um experiments.almond_grade origin eval_display verify
python -um experiments.almond_grade local eval_qa export
refresh_vectorai_receipt ALMOND-LOCAL-EVAL-QA
python -um experiments.almond_grade local eval_qa replay
python -um experiments.almond_grade local eval_qa verify
python -um experiments.almond_grade local eval_display export
refresh_vectorai_receipt ALMOND-LOCAL-EVAL-DISPLAY
python -um experiments.almond_grade local eval_display replay
python -um experiments.almond_grade local eval_display verify
python -um experiments.almond_grade shared eval_qa export
refresh_vectorai_receipt ALMOND-SHARED-EVAL-QA
python -um experiments.almond_grade shared eval_qa replay
python -um experiments.almond_grade shared eval_qa verify
python -um experiments.almond_grade shared eval_display export
refresh_vectorai_receipt ALMOND-SHARED-EVAL-DISPLAY
python -um experiments.almond_grade shared eval_display replay
python -um experiments.almond_grade shared eval_display verify
python -um experiments.almond_grade address eval_qa export
refresh_vectorai_receipt ALMOND-ADDRESS-EVAL-QA
python -um experiments.almond_grade address eval_qa replay
python -um experiments.almond_grade address eval_qa verify
python -um experiments.almond_grade address eval_display export
refresh_vectorai_receipt ALMOND-ADDRESS-EVAL-DISPLAY
python -um experiments.almond_grade address eval_display replay
python -um experiments.almond_grade address eval_display verify
python -um experiments.almond_pair val export
refresh_vectorai_receipt ALMOND-VAL-JOINT
python -um experiments.almond_pair val replay
python -um experiments.almond_pair val verify
python -um experiments.almond_pair eval export
refresh_vectorai_receipt ALMOND-EVAL-JOINT
python -um experiments.almond_pair eval replay
python -um experiments.almond_pair eval verify
python -um experiments.almond_public export
refresh_vectorai_receipt ALMOND-PUBLIC
python -um experiments.almond_public verify
```

## NX. Test the price of accepting the compact answer

[Plan](PANSY.md) · [Calibration](PANSY-FIT.md) · [Budget](PANSY-RULES.md). Use the same one-thread environment with LightGBM as in the earlier compact reader runs. Requires the MANGO, MINT, LYCHEE and NECTARINE inputs. Keep the two queues separate. Finish both opening files before grading. The second queue must only use the first queue’s selected indices.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_pansy*.py
python -um experiments.pansy_inputs tune export
refresh_vectorai_receipt PANSY-TUNE-INPUT
python -um experiments.pansy_inputs tune verify
python -um experiments.pansy_inputs check export
refresh_vectorai_receipt PANSY-CHECK-INPUT
python -um experiments.pansy_inputs check verify
python -um experiments.pansy_fit tune export
refresh_vectorai_receipt PANSY-TUNE-PREDICTION
python -um experiments.pansy_fit tune verify
python -um experiments.pansy_fit check export
refresh_vectorai_receipt PANSY-CHECK-PREDICTION
python -um experiments.pansy_fit check verify
python -um experiments.pansy_opening tune export
refresh_vectorai_receipt PANSY-TUNE-OPENING
python -um experiments.pansy_opening tune verify
python -um experiments.pansy_opening check export
refresh_vectorai_receipt PANSY-CHECK-OPENING
python -um experiments.pansy_opening check verify
python -um experiments.pansy_grade tune export
refresh_vectorai_receipt PANSY-TUNE-GRADED
python -um experiments.pansy_grade tune verify
python -um experiments.pansy_grade check export
refresh_vectorai_receipt PANSY-CHECK-GRADED
python -um experiments.pansy_grade check verify
```

## NY. Reprice the fixed mixture in each article draw

[Plan](SUNDEW.md) · [Results and conditions](evidence/SUNDEW.md) · [Theory, §996](THEORY.md#996-the-cost-of-the-best-competitor-can-change-at-the-same-time-as-our-quality). The public replay commands below can run alone on the numerical archives. The export and verification steps require PANSY inputs and the earlier fixed-policy ledgers. Every draw solves both cost problems and three reverse problems and checks all resulting inequalities.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_sundew*.py
python -um experiments.sundew_price check export
refresh_vectorai_receipt SUNDEW-CHECK-PRICES
python -um experiments.sundew_price tune export
refresh_vectorai_receipt SUNDEW-TUNE-PRICES
python -um experiments.sundew_price check replay
python -um experiments.sundew_price tune replay
python -um experiments.sundew_price check verify
python -um experiments.sundew_price tune verify
python -um experiments.sundew_grade check export
refresh_vectorai_receipt SUNDEW-CHECK-GRADED
python -um experiments.sundew_grade check verify
python -um experiments.sundew_grade check replay
python -um experiments.sundew_grade tune export
refresh_vectorai_receipt SUNDEW-TUNE-GRADED
python -um experiments.sundew_grade tune verify
python -um experiments.sundew_grade tune replay
```

## NZ. Connect four changed displays to frozen reader inputs

[JONQUIL](JONQUIL.md) uses exactly the development selections in CATNIP and validates every old token sequence against MYRTLE. This step only constructs the new inputs.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_jonquil.py
python -um experiments.jonquil_inputs dev export
refresh_vectorai_receipt JONQUIL-DEV-INPUTS
python -um experiments.jonquil_inputs dev verify
python -um experiments.jonquil_inputs test export
refresh_vectorai_receipt JONQUIL-TEST-INPUTS
python -um experiments.jonquil_inputs test verify
```

## OA. Predict the opening from one compact answer

Use the same private queues as [MANGO](evidence/MANGO.md), [PANSY](evidence/PANSY.md) and [SUNDEW](evidence/SUNDEW.md). Rebuild both forecasts before grading either. The [counting note](CHERRY-CHECK.md) explains the distinction between indexed and active lengths. [Outcomes](evidence/CHERRY.md).

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_cherry*.py
python -um experiments.cherry_fit tune export
refresh_vectorai_receipt CHERRY-TUNE-PREDICTED
python -um experiments.cherry_fit tune verify
python -um experiments.cherry_fit check export
refresh_vectorai_receipt CHERRY-CHECK-PREDICTED
python -um experiments.cherry_fit check verify
python -um experiments.cherry_grade tune export
refresh_vectorai_receipt CHERRY-TUNE-GRADED
python -um experiments.cherry_grade tune verify
python -um experiments.cherry_grade check export
refresh_vectorai_receipt CHERRY-CHECK-GRADED
python -um experiments.cherry_grade check verify
```

## OB. Issue only certain purchases

Replay [AMARANTH](evidence/AMARANTH.md) from the frozen [CHERRY](evidence/CHERRY.md) forecasts, the saved responses of the original full reader and the [LYCHEE](evidence/LYCHEE.md) continuation prices. The prices and full traces are used by the verifier. The online scheduler sees only the opening and calls it purchases.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_amaranth.py
python -um experiments.amaranth tune export
refresh_vectorai_receipt AMARANTH-TUNE-ROUNDS
python -um experiments.amaranth tune verify
python -um experiments.amaranth check export
refresh_vectorai_receipt AMARANTH-CHECK-ROUNDS
python -um experiments.amaranth check verify
```

## OC. Separate answer space and layout constraints

[GINKGO](evidence/GINKGO.md) uses the frozen six-reader outputs. For a public replay of the statistical tables, run only the two `ginkgo_grade` replay commands. The independent reassembly and verification steps use the prior private captures. The two local ledgers are grading inputs and must remain isolated from future inference.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_ginkgo*.py
python -um experiments.ginkgo_ledger val export
refresh_vectorai_receipt GINKGO-VAL-LEDGER
python -um experiments.ginkgo_ledger val replay
python -um experiments.ginkgo_ledger val verify
python -um experiments.ginkgo_ledger eval export
refresh_vectorai_receipt GINKGO-EVAL-LEDGER
python -um experiments.ginkgo_ledger eval replay
python -um experiments.ginkgo_ledger eval verify
python -um experiments.ginkgo_caps val export
refresh_vectorai_receipt GINKGO-VAL-CAPS
python -um experiments.ginkgo_caps val replay
python -um experiments.ginkgo_caps val verify
python -um experiments.ginkgo_caps eval export
refresh_vectorai_receipt GINKGO-EVAL-CAPS
python -um experiments.ginkgo_caps eval replay
python -um experiments.ginkgo_caps eval verify
python -um experiments.ginkgo_grade val export
refresh_vectorai_receipt GINKGO-VAL-GRADED
python -um experiments.ginkgo_grade val verify
python -um experiments.ginkgo_grade val replay
python -um experiments.ginkgo_grade eval export
refresh_vectorai_receipt GINKGO-EVAL-GRADED
python -um experiments.ginkgo_grade eval verify
python -um experiments.ginkgo_grade eval replay
```

## OD. Count exact answer sets

[Support and overlap](MULBERRY.md) · [Results and controls](evidence/MULBERRY.md). Reconstruct the CARAWAY reader records and the GINKGO checks above for the full rerun. The two replay commands alone verify all comparisons from the public anonymous title files and checksums. No references are read during counting.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_mulberry*.py
python -um experiments.mulberry_count val export
refresh_vectorai_receipt MULBERRY-VAL-COUNTS
python -um experiments.mulberry_count val verify
python -um experiments.mulberry_count eval export
refresh_vectorai_receipt MULBERRY-EVAL-COUNTS
python -um experiments.mulberry_count eval verify
python -um experiments.mulberry_grade val export
refresh_vectorai_receipt MULBERRY-VAL-GRADED
python -um experiments.mulberry_grade val verify
python -um experiments.mulberry_grade val replay
python -um experiments.mulberry_grade eval export
refresh_vectorai_receipt MULBERRY-EVAL-GRADED
python -um experiments.mulberry_grade eval verify
python -um experiments.mulberry_grade eval replay
```

## OE. Fit an equation for complete answers

[Training](LUPINE-FIT.md), [decisions](LUPINE-ANSWER.md), [stopping check](LUPINE-CHECK.md), [evidence](evidence/LUPINE.md). Restore all ALMOND and MULBERRY source receipts first for private reconstruction. The new small weights and anonymous tables are public. Use the two `lupine_grade` replay calls to reconstruct all score comparisons without private files. Recomputing a learned optimum across hardware may change floating-point rounding.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_lupine*.py
python -um experiments.lupine_fit pilot export
refresh_vectorai_receipt LUPINE-PILOT
python -um experiments.lupine_fit pilot verify
python -um experiments.lupine_fit fit export
refresh_vectorai_receipt LUPINE-FITTED
python -um experiments.lupine_fit fit verify
python -um experiments.lupine_read val export
refresh_vectorai_receipt LUPINE-VAL-READ
python -um experiments.lupine_read val verify
python -um experiments.lupine_read eval export
refresh_vectorai_receipt LUPINE-EVAL-READ
python -um experiments.lupine_read eval verify
python -um experiments.lupine_check fit export
refresh_vectorai_receipt LUPINE-REFINED
python -um experiments.lupine_check fit verify
python -um experiments.lupine_check val export
refresh_vectorai_receipt LUPINE-VAL-REFINED
python -um experiments.lupine_check val verify
python -um experiments.lupine_check val replay
python -um experiments.lupine_check eval export
refresh_vectorai_receipt LUPINE-EVAL-REFINED
python -um experiments.lupine_check eval verify
python -um experiments.lupine_check eval replay
python -um experiments.lupine_previous val export
refresh_vectorai_receipt LUPINE-VAL-PRIOR
python -um experiments.lupine_previous val verify
python -um experiments.lupine_previous eval export
refresh_vectorai_receipt LUPINE-EVAL-PRIOR
python -um experiments.lupine_previous eval verify
python -um experiments.lupine_grade val export
refresh_vectorai_receipt LUPINE-VAL-GRADED
python -um experiments.lupine_grade val verify
python -um experiments.lupine_grade val replay
python -um experiments.lupine_grade eval export
refresh_vectorai_receipt LUPINE-EVAL-GRADED
python -um experiments.lupine_grade eval verify
python -um experiments.lupine_grade eval replay
```

## OF. Separate number from location

[Conditions](CHICORY.md) · [Results](evidence/CHICORY.md). The reference join uses the previous unmarked inputs and both sealed sets of answer receipts. The two replay calls rebuild all summaries and intervals from anonymous title counts.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_chicory.py
python -um experiments.chicory val export
refresh_vectorai_receipt CHICORY-VAL-GRADED
python -um experiments.chicory val verify
python -um experiments.chicory val replay
python -um experiments.chicory eval export
refresh_vectorai_receipt CHICORY-EVAL-GRADED
python -um experiments.chicory eval verify
python -um experiments.chicory eval replay
```

## OG. Do the skipped words help a smaller reader?

[LINDEN](evidence/LINDEN.md) continues the training and numerical probes in NU. Hold fixed the selected readers and every article comparison. The final work audit is exploratory. It distinguishes a masked answer from a skipped computation.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_linden*.py
python -um experiments.linden_fit none export
refresh_vectorai_receipt LINDEN-NONE-FIT
python -um experiments.linden_fit none verify
python -um experiments.linden_fit average export
refresh_vectorai_receipt LINDEN-AVERAGE-FIT
python -um experiments.linden_fit average verify
python -um experiments.linden_fit nearest export
refresh_vectorai_receipt LINDEN-NEAREST-FIT
python -um experiments.linden_fit nearest verify
python -um experiments.linden_fit self export
refresh_vectorai_receipt LINDEN-SELF-FIT
python -um experiments.linden_fit self verify
python -um experiments.linden_read tune export
refresh_vectorai_receipt LINDEN-TUNE-READ
python -um experiments.linden_read tune verify
python -um experiments.linden_read check export
refresh_vectorai_receipt LINDEN-CHECK-READ
python -um experiments.linden_read check verify
python -um experiments.linden_grade export
refresh_vectorai_receipt LINDEN-SCORES
python -um experiments.linden_grade verify
python -um experiments.linden_work export
refresh_vectorai_receipt LINDEN-WORK
python -um experiments.linden_work verify
```

## OH. Can a reader learn exterior and interior boundaries?

[OREGANO pilot](evidence/OREGANO-PILOT.md) uses exactly the earlier ALMOND training selection. Verify the schedules, independent loss calculations, repeated device updates and exact application solver before any full-panel scoring.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_oregano*.py
python -um experiments.oregano_inputs export
refresh_vectorai_receipt OREGANO-INPUTS
python -um experiments.oregano_inputs verify
python -um experiments.oregano_pilot export
refresh_vectorai_receipt OREGANO-PILOT
python -um experiments.oregano_pilot verify
```

## OI. Do visible distinctions help a reader act on negation?

[JONQUIL](evidence/JONQUIL.md) continues from the CATNIP and MYRTLE inputs. Check the word and token identities, repeated predictions, earlier logits, all 700 passage totals and all 829 alternative decisions, with resampled re-selection.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_jonquil*.py
python -um experiments.jonquil_read dev ordinary export
refresh_vectorai_receipt JONQUIL-DEV-ORDINARY-LOGITS
python -um experiments.jonquil_read dev ordinary verify
python -um experiments.jonquil_read dev joint export
refresh_vectorai_receipt JONQUIL-DEV-JOINT-LOGITS
python -um experiments.jonquil_read dev joint verify
python -um experiments.jonquil_read test ordinary export
refresh_vectorai_receipt JONQUIL-TEST-ORDINARY-LOGITS
python -um experiments.jonquil_read test ordinary verify
python -um experiments.jonquil_read test joint export
refresh_vectorai_receipt JONQUIL-TEST-JOINT-LOGITS
python -um experiments.jonquil_read test joint verify
python -um experiments.jonquil_grade dev export
refresh_vectorai_receipt JONQUIL-DEV-GRADED
python -um experiments.jonquil_grade dev verify
python -um experiments.jonquil_grade dev replay
python -um experiments.jonquil_grade test export
refresh_vectorai_receipt JONQUIL-TEST-GRADED
python -um experiments.jonquil_grade test verify
python -um experiments.jonquil_grade test replay
```

## OJ. Can a shared preference fix a missed reversal?

Reproduce [EDELWEISS](EDELWEISS.md), the [schedule audit](EDELWEISS-PAD.md) and [interpretation](evidence/EDELWEISS.md). Use the same single-threaded linear algebra and LAVENDER coefficients as before. The two replay commands alone need only the tracked anonymous counts and comparison tables. The full exports require the earlier private evaluations. No new scores are chosen by this oracle.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_edelweiss*.py
python -um experiments.edelweiss dev export
refresh_vectorai_receipt EDELWEISS-DEV-GRADED
python -um experiments.edelweiss dev verify
python -um experiments.edelweiss dev replay
python -um experiments.edelweiss test export
refresh_vectorai_receipt EDELWEISS-TEST-GRADED
python -um experiments.edelweiss test verify
python -um experiments.edelweiss test replay
python -um experiments.edelweiss_pad export
refresh_vectorai_receipt EDELWEISS-PAD-CHECK
python -um experiments.edelweiss_pad verify
```

## OK. Can conditional training fix the answer threshold?

[HIBISCUS](evidence/HIBISCUS.md) uses [the original batch schedule](HIBISCUS.md). The replay command reads only the sealed reports. Full reproduction requires the LAVENDER development and evaluation feature files, EDELWEISS (§OJ) and the historical controls. Development choices are fixed before exporting test predictions.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_hibiscus*.py
python -um experiments.hibiscus_fit archive dev export
refresh_vectorai_receipt HIBISCUS-ARCHIVE-DEV-VOTES
python -um experiments.hibiscus_fit archive dev verify
python -um experiments.hibiscus_fit archive test export
refresh_vectorai_receipt HIBISCUS-ARCHIVE-TEST-VOTES
python -um experiments.hibiscus_fit archive test verify
python -um experiments.hibiscus_grade archive export
refresh_vectorai_receipt HIBISCUS-ARCHIVE-GRADED
python -um experiments.hibiscus_grade archive verify
python -um experiments.hibiscus_grade archive replay
```

## OL. Freeze the quotation display on the validation novels

Run NQ first, including its initial HAZEL training export. [SYCAMORE selection](evidence/SYCAMORE-CHOICE.md) requires the earlier HAZEL and TULIP inputs. The validation grading reads committed displays. Lock the choice before opening any new evaluation grade.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
refresh_vectorai_receipt HAZEL-TRAIN-READ
python -m pytest -q tests/test_hazel*.py tests/test_sycamore*.py
/opt/homebrew/bin/python3.11 -um experiments.hazel_read train verify
refresh_vectorai_receipt HAZEL-TRAIN-CONTROL
/opt/homebrew/bin/python3.11 -um experiments.hazel_read val export
refresh_vectorai_receipt HAZEL-VAL-READ
/opt/homebrew/bin/python3.11 -um experiments.hazel_read val verify
refresh_vectorai_receipt HAZEL-VAL-CONTROL
python -um experiments.sycamore_fit train first fit
refresh_vectorai_receipt SYCAMORE-TRAIN-FIRST
python -um experiments.sycamore_fit train first reopen
python -um experiments.sycamore_fit train prefix fit
refresh_vectorai_receipt SYCAMORE-TRAIN-PREFIX
python -um experiments.sycamore_fit train prefix reopen
python -um experiments.sycamore_fit train copy fit
refresh_vectorai_receipt SYCAMORE-TRAIN-COPY
python -um experiments.sycamore_fit train copy reopen
python -um experiments.sycamore_predict val export
refresh_vectorai_receipt SYCAMORE-VAL-VIEWS
python -um experiments.sycamore_predict val verify
python -um experiments.sycamore_grade val export
refresh_vectorai_receipt SYCAMORE-VAL-GRADED
python -c 'from src.velocity_store import check_seals; check_seals("SYCAMORE-VAL-GRADED")'
refresh_vectorai_receipt SYCAMORE-SELECTED
python -um experiments.sycamore_grade val verify
```

## OM. Is the history helping, or did the fit change?

[BALSAM](evidence/BALSAM.md) takes the original HIBISCUS scores from OK. Select using the old development votes before examining test comparisons. The replay command reads only the tracked anonymous counts and decisions.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_balsam*.py
python -um experiments.balsam_fit pick
refresh_vectorai_receipt BALSAM-SELECTED
python -um experiments.balsam_fit export
refresh_vectorai_receipt BALSAM-OBSERVED
python -um experiments.balsam_fit verify
python -um experiments.balsam_grade export
refresh_vectorai_receipt BALSAM-GRADED
python -um experiments.balsam_grade verify
python -um experiments.balsam_grade replay
```

## ON. Can a common threshold restore unknown answers?

[CALENDULA](evidence/CALENDULA.md) uses the frozen HIBISCUS data from OK and the history choice from OM. Only the two training partitions may set an offset. Keep all test predictions sealed before applying the oracle sweep. Replay uses only the anonymous archive and earlier public tables.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_calendula*.py
python -um experiments.calendula_fit fit
refresh_vectorai_receipt CALENDULA-SELECTED
python -um experiments.calendula_fit repeat
python -um experiments.calendula_fit export
refresh_vectorai_receipt CALENDULA-PREDICTIONS
python -um experiments.calendula_fit verify
python -um experiments.calendula_grade export
refresh_vectorai_receipt CALENDULA-GRADED
python -um experiments.calendula_grade verify
python -um experiments.calendula_grade replay
```

## OO. Decide whether to withhold a particular binary offer

[BEGONIA](evidence/BEGONIA.md) requires the sealed DAISY and BLUEBELL prompt scores, the LILAC inputs and the HIBISCUS and CALENDULA fits. Keep the same LightGBM library and single numerical thread for the supervised fit. The public replay uses only anonymous counts and metadata. One table label distinguishes the selected single direct control from the entire direct menu. All scores and decisions are identical before and after that label clarification.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_begonia*.py
python -um experiments.begonia_source export
refresh_vectorai_receipt BEGONIA-INPUTS
python -um experiments.begonia_source verify
python -um experiments.begonia_train fit
refresh_vectorai_receipt BEGONIA-TRAINED
python -um experiments.begonia_train repeat
python -um experiments.begonia_decide choose
refresh_vectorai_receipt BEGONIA-SELECTED
python -um experiments.begonia_decide repeat
python -um experiments.begonia_decide export
refresh_vectorai_receipt BEGONIA-PREDICTIONS
python -um experiments.begonia_decide verify
python -um experiments.begonia_grade export
refresh_vectorai_receipt BEGONIA-GRADED
python -um experiments.begonia_grade verify
python -um experiments.begonia_grade replay
```

## OP. Train the two complete-answer readers

[OREGANO](evidence/OREGANO-FIT.md) follows the earlier training-only pilot. Keep the same inputs and initial checkpoint. The two fits independently verify their chosen weights and all diagnostic logits, and the second one checks that the inputs, initial model and update schedule match. Training times are descriptive.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_oregano*.py
python -um experiments.oregano_train structured export
refresh_vectorai_receipt OREGANO-STRUCTURED-FIT
python -um experiments.oregano_train structured verify
python -um experiments.oregano_train direct export
refresh_vectorai_receipt OREGANO-DIRECT-FIT
python -um experiments.oregano_train direct verify
```

## OQ. Verify the localized comparison before training

[LOBELIA](evidence/LOBELIA-PILOT.md) requires the existing BLUEBELL views, LILAC release and relative-position buckets from the earlier NLI setup. Input export verifies or fetches a pinned English checkpoint. The CPU reference uses PyTorch and Transformers. The six updates use MLX. Keep the device and versions fixed for the exact hashes.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_lobelia*.py
python -um experiments.lobelia_inputs export
refresh_vectorai_receipt LOBELIA-INPUTS
python -um experiments.lobelia_inputs verify
python -um experiments.lobelia_reference export
refresh_vectorai_receipt LOBELIA-REFERENCE
python -um experiments.lobelia_reference verify
python -um experiments.lobelia_pilot export
refresh_vectorai_receipt LOBELIA-PILOT
python -um experiments.lobelia_pilot verify
```

## OR. Which extra purchases reproduce every resampled queue?

[Proof](THEORY.md#1012-which-replies-must-an-audit-acquire) · [Plan](PECAN.md) · [Results](evidence/PECAN.md). Use the two earlier full queues as independent checkers. This measures the cost of collecting evaluation replies.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_pecan.py
python -um experiments.pecan_check tune export
refresh_vectorai_receipt PECAN-TUNE-CHECK
python -um experiments.pecan_check tune verify
python -um experiments.pecan_check check export
refresh_vectorai_receipt PECAN-CHECK-CHECK
python -um experiments.pecan_check check verify
```

## OS. Remove shape dependence and repeat the conditional loss comparison

[Input stability](evidence/EDELWEISS-DEVICE.md) · [Refit](evidence/HIBISCUS-CANONICAL.md). Use the two trained readers and device from the earlier study. The input export includes an independently reordered second pass through every row. Retain the archived scores for the original comparison.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_edelweiss*.py tests/test_hibiscus*.py
python -um experiments.edelweiss_device dev ordinary export
refresh_vectorai_receipt EDELWEISS-DEV-ORDINARY-EXACT
python -um experiments.edelweiss_device dev joint export
refresh_vectorai_receipt EDELWEISS-DEV-JOINT-EXACT
python -um experiments.edelweiss_device test ordinary export
refresh_vectorai_receipt EDELWEISS-TEST-ORDINARY-EXACT
python -um experiments.edelweiss_device test joint export
refresh_vectorai_receipt EDELWEISS-TEST-JOINT-EXACT
python -um experiments.edelweiss_effect dev export
refresh_vectorai_receipt EDELWEISS-DEV-EFFECT
python -um experiments.edelweiss_effect dev verify
python -um experiments.edelweiss_effect dev replay
python -um experiments.edelweiss_effect test export
refresh_vectorai_receipt EDELWEISS-TEST-EFFECT
python -um experiments.edelweiss_effect test verify
python -um experiments.edelweiss_effect test replay
python -um experiments.hibiscus_fit canonical dev export
refresh_vectorai_receipt HIBISCUS-CANONICAL-DEV-VOTES
python -um experiments.hibiscus_fit canonical dev verify
python -um experiments.hibiscus_fit canonical test export
refresh_vectorai_receipt HIBISCUS-CANONICAL-TEST-VOTES
python -um experiments.hibiscus_fit canonical test verify
python -um experiments.hibiscus_grade canonical export
refresh_vectorai_receipt HIBISCUS-CANONICAL-GRADED
python -um experiments.hibiscus_grade canonical verify
python -um experiments.hibiscus_grade canonical replay
```

## OT. Rebuild and serve the 17-question pilot from raw text

[Inputs and reader](CASHEW.md) · [Pilot](evidence/CASHEW-PILOT.md) · [Full queue plan](CASHEW-CHECK.md). The first-queue fit and the historical comparison are separate processes. The pilot reloads generic models and reconstructs the collection on every run. Compare the closed trace and counts. Timings can vary.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_cashew*.py
python -um experiments.cashew_inputs export
refresh_vectorai_receipt CASHEW-ASSETS
python -um experiments.cashew_inputs verify
python -um experiments.cashew_pilot export
refresh_vectorai_receipt CASHEW-PILOT
python -um experiments.cashew_pilot verify
python -um experiments.cashew_drift export
refresh_vectorai_receipt CASHEW-PILOT-DRIFT
python -um experiments.cashew_drift verify
```

## OU. Identify and independently implement the fixed-depth competitors

[Scope](MACADAMIA.md) · [Direct comparison](evidence/MACADAMIA.md) · [Proof](THEORY.md#1013-when-a-fixed-control-can-skip-the-compact-reader). Recompute the fixed archive before using these services as timing controls.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_macadamia*.py
python -um experiments.macadamia_check tune export
refresh_vectorai_receipt MACADAMIA-TUNE-REPLAY
python -um experiments.macadamia_check tune verify
python -um experiments.macadamia_check check export
refresh_vectorai_receipt MACADAMIA-CHECK-REPLAY
python -um experiments.macadamia_check check verify
```

## OV. Apply both list readers and test all frozen decisions

Use [the two original checkpoints](evidence/OREGANO-FIT.md), [the same unmarked inputs](OREGANO-READ.md) and [the ranking rules](OREGANO-ANSWER.md). Read all predictions and fix the pre-abstention decisions before opening [the evaluation](evidence/OREGANO-ANSWER.md). Recompute all strength comparisons including the earlier answers.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_oregano*.py
python -um experiments.oregano_read structured train export
refresh_vectorai_receipt OREGANO-STRUCTURED-READ-TRAIN
python -um experiments.oregano_read structured train verify
python -um experiments.oregano_read structured validation export
refresh_vectorai_receipt OREGANO-STRUCTURED-READ-VALIDATION
python -um experiments.oregano_read structured validation verify
python -um experiments.oregano_read direct train export
refresh_vectorai_receipt OREGANO-DIRECT-READ-TRAIN
python -um experiments.oregano_read direct train verify
python -um experiments.oregano_read direct validation export
refresh_vectorai_receipt OREGANO-DIRECT-READ-VALIDATION
python -um experiments.oregano_read direct validation verify
python -um experiments.oregano_decide val export
refresh_vectorai_receipt OREGANO-VAL-CHOICES
python -um experiments.oregano_decide val verify
python -um experiments.oregano_decide eval export
refresh_vectorai_receipt OREGANO-EVAL-CHOICES
python -um experiments.oregano_decide eval verify
python -um experiments.oregano_grade val export
refresh_vectorai_receipt OREGANO-VAL-GRADED
python -um experiments.oregano_grade val verify
python -um experiments.oregano_grade val replay
python -um experiments.oregano_grade eval export
refresh_vectorai_receipt OREGANO-EVAL-GRADED
python -um experiments.oregano_grade eval verify
python -um experiments.oregano_grade eval replay
```

## OW. Verify the live one-location reader and reallocate every article draw

Use [the 2,048-request deployment](CASHEW-CHECK.md), the [support proof](evidence/PECAN.md) and [the paired comparison](evidence/CASHEW.md). Alternate each allowance with shuffled opening priorities. Shut each service before extending it solely for statistics. Grade only after all traces are closed. The separate extension clocks are required for reproduction.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_cashew*.py tests/test_pecan*.py
python -um experiments.cashew_check 1535_0 export
refresh_vectorai_receipt CASHEW-CHECK-1535-0
python -um experiments.cashew_check 1535_1 export
refresh_vectorai_receipt CASHEW-CHECK-1535-1
python -um experiments.cashew_check 1472_0 export
refresh_vectorai_receipt CASHEW-CHECK-1472-0
python -um experiments.cashew_check 1472_1 export
refresh_vectorai_receipt CASHEW-CHECK-1472-1
python -um experiments.cashew_check 1504_0 export
refresh_vectorai_receipt CASHEW-CHECK-1504-0
python -um experiments.cashew_check 1504_1 export
refresh_vectorai_receipt CASHEW-CHECK-1504-1
python -um experiments.cashew_check 1775_0 export
refresh_vectorai_receipt CASHEW-CHECK-1775-0
python -um experiments.cashew_check 1775_1 export
refresh_vectorai_receipt CASHEW-CHECK-1775-1
python -um experiments.cashew_check 1535_0 verify
python -um experiments.pecan_groups export
refresh_vectorai_receipt PECAN-GROUPS
python -um experiments.pecan_groups verify
python -um experiments.pecan_live 1535_0 export
refresh_vectorai_receipt PECAN-LIVE-1535-0
python -um experiments.pecan_live 1535_1 export
refresh_vectorai_receipt PECAN-LIVE-1535-1
python -um experiments.pecan_live 1472_0 export
refresh_vectorai_receipt PECAN-LIVE-1472-0
python -um experiments.pecan_live 1472_1 export
refresh_vectorai_receipt PECAN-LIVE-1472-1
python -um experiments.pecan_live 1504_0 export
refresh_vectorai_receipt PECAN-LIVE-1504-0
python -um experiments.pecan_live 1504_1 export
refresh_vectorai_receipt PECAN-LIVE-1504-1
python -um experiments.pecan_live 1775_0 export
refresh_vectorai_receipt PECAN-LIVE-1775-0
python -um experiments.pecan_live 1775_1 export
refresh_vectorai_receipt PECAN-LIVE-1775-1
python -um experiments.pecan_live 1535_0 verify
python -um experiments.pecan_live 1535_0 replay
python -um experiments.pecan_live 1535_1 replay
python -um experiments.pecan_live 1472_0 replay
python -um experiments.pecan_live 1472_1 replay
python -um experiments.pecan_live 1504_0 replay
python -um experiments.pecan_live 1504_1 replay
python -um experiments.pecan_live 1775_0 replay
python -um experiments.pecan_live 1775_1 replay
python -um experiments.cashew_grade export
refresh_vectorai_receipt CASHEW-GRADED
python -um experiments.cashew_grade verify
python -um experiments.cashew_grade replay
```

## OX. Find every attainable answer under a change in count preference

Keep [the sealed predictions](evidence/OREGANO-ANSWER.md) unchanged. Reproduce the zero-shift answer and all count maxima before grading. Lock the choices on the 887 selection questions. [Apply the offsets](evidence/JUTE.md) and verify the alternative upper bounds.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_jute*.py
python -um experiments.jute_collect val export
refresh_vectorai_receipt JUTE-VAL-COUNTS
python -um experiments.jute_collect val verify
python -um experiments.jute_collect eval export
refresh_vectorai_receipt JUTE-EVAL-COUNTS
python -um experiments.jute_collect eval verify
python -um experiments.jute_grade val export
refresh_vectorai_receipt JUTE-VAL-GRADED
python -um experiments.jute_grade val verify
python -um experiments.jute_grade val replay
python -um experiments.jute_grade eval export
refresh_vectorai_receipt JUTE-EVAL-GRADED
python -um experiments.jute_grade eval verify
python -um experiments.jute_grade eval replay
```

## OY. Reconstruct the strong controls without using archived answers

Use [the 17-question pilot](evidence/MACADAMIA-PILOT.md). The compared service must close every reply before using the archive to count differences.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1;export DYLD_FALLBACK_LIBRARY_PATH=$PWD/.venv/lib/python3.13/site-packages/sklearn/.dylibs:$PWD/.venv/lib/python3.13/site-packages/torch/lib:/opt/homebrew/lib:/usr/local/lib:/usr/lib;
python -m pytest -q tests/test_macadamia*.py
python -um experiments.macadamia_pilot export
refresh_vectorai_receipt MACADAMIA-PILOT
python -um experiments.macadamia_pilot verify
python -um experiments.macadamia_delta export
refresh_vectorai_receipt MACADAMIA-DELTA
python -um experiments.macadamia_delta verify
```

## OZ. Which exact source locations are available?

[KAPOK](KAPOK-BANK.md) uses the frozen unmarked crops from both OREGANO fits and all four ALMOND readers. Run after [JUTE](evidence/JUTE.md). Keep the exclusion inventory and role records. Rebuild and compare every private record before reference-only grading. The three replay invocations require the published title totals, digests and earlier title panels. [Results and conditions](evidence/KAPOK-BANK.md).

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_kapok*.py
python -um experiments.kapok_collect fit export
refresh_vectorai_receipt KAPOK-FIT-BANK
python -um experiments.kapok_collect fit verify
python -um experiments.kapok_collect val export
refresh_vectorai_receipt KAPOK-VAL-BANK
python -um experiments.kapok_collect val verify
python -um experiments.kapok_collect eval export
refresh_vectorai_receipt KAPOK-EVAL-BANK
python -um experiments.kapok_collect eval verify
python -um experiments.kapok_grade fit export
refresh_vectorai_receipt KAPOK-FIT-GRADED
python -um experiments.kapok_grade fit verify
python -um experiments.kapok_grade fit replay
python -um experiments.kapok_grade val export
refresh_vectorai_receipt KAPOK-VAL-GRADED
python -um experiments.kapok_grade val verify
python -um experiments.kapok_grade val replay
python -um experiments.kapok_grade eval export
refresh_vectorai_receipt KAPOK-EVAL-GRADED
python -um experiments.kapok_grade eval verify
python -um experiments.kapok_grade eval replay
```

## PA. What does spatial resolution recover?

Run after [the address study](evidence/KAPOK-BANK.md). The [field response](KAPOK-RESPONSE.md) compiles [the numerical sweep](native/kapok.cpp) locally. The first run uses no annotations. The [exploratory grid comparison](KAPOK-GRID.md) joins the fixed choices to references. Keep the 11 resolutions and all 7,830 evaluation pages. [Evidence](evidence/KAPOK-GRID.md).

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_kapok{,_grade,_response,_grid}.py
python -um experiments.kapok_resolution export
refresh_vectorai_receipt KAPOK-RESOLUTION
python -um experiments.kapok_resolution verify
python -um experiments.kapok_grid export
refresh_vectorai_receipt KAPOK-GRID
python -um experiments.kapok_grid verify
python -um experiments.kapok_grid replay
```

## PB. Did the predicted whole-answer probability improve a legal nested display?

After [the answer choices](evidence/OREGANO-ANSWER.md), preserve both list readers and the earlier display observations. Use all 752 new choices on every page and the full historical direct set for the literal metric. [Study](OREGANO-ZOOM.md) and [results](evidence/OREGANO-ZOOM.md).

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_oregano*.py
python -um experiments.oregano_views val export
refresh_vectorai_receipt OREGANO-VAL-DISPLAYS
python -um experiments.oregano_views val verify
python -um experiments.oregano_views eval export
refresh_vectorai_receipt OREGANO-EVAL-DISPLAYS
python -um experiments.oregano_views eval verify
python -um experiments.oregano_zoom val export
refresh_vectorai_receipt OREGANO-VAL-ZOOM
python -um experiments.oregano_zoom val verify
python -um experiments.oregano_zoom val replay
python -um experiments.oregano_zoom eval export
refresh_vectorai_receipt OREGANO-EVAL-ZOOM
python -um experiments.oregano_zoom eval verify
python -um experiments.oregano_zoom eval replay
```

## PC. What inputs were shared by the new rankers?

Run after [the whole bank](evidence/KAPOK-BANK.md) and [the resolution study](evidence/KAPOK-GRID.md). Keep the [unmarked feature blocks](evidence/KAPOK-INPUTS.md) local. Run with the environment's LightGBM runtime loaded. The pilot uses synthetic labels on the first fitting block. [Fitting protocol](KAPOK-LEARN.md).

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export DYLD_FALLBACK_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/sklearn/.dylibs:$PWD/.venv/lib/python3.13/site-packages/torch/lib:/opt/homebrew/lib:/usr/local/lib:/usr/lib"
python -m pytest -q tests/test_kapok*.py
python -um experiments.kapok_inputs fit export
refresh_vectorai_receipt KAPOK-FIT-FEATURES
python -um experiments.kapok_inputs fit verify
python -um experiments.kapok_inputs fit check
python -um experiments.kapok_inputs val export
refresh_vectorai_receipt KAPOK-VAL-FEATURES
python -um experiments.kapok_inputs val verify
python -um experiments.kapok_inputs val check
python -um experiments.kapok_train pilot
```

## PD. Can learning from every display improve the address?

[Decision rules](KAPOK-DECIDE.md) · [Evidence](evidence/KAPOK-PREDICTION.md). Continue from PC with LightGBM 4.7.0. The optional Apple loader line reflects the local libraries. Keep all private blocks. Both model fits must match before selection. Rebuild both prediction sets before consulting any votes on them.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export DYLD_FALLBACK_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/sklearn/.dylibs:$PWD/.venv/lib/python3.13/site-packages/torch/lib:/opt/homebrew/lib:/usr/local/lib:/usr/lib"
python -m pytest -q tests/test_kapok*.py
python -um experiments.kapok_train fit
refresh_vectorai_receipt KAPOK-MODELS
python -um experiments.kapok_train again
python -um experiments.kapok_train load
python -um experiments.kapok_apply val export
refresh_vectorai_receipt KAPOK-VAL-DECISIONS
python -um experiments.kapok_apply val verify
python -um experiments.kapok_apply val reopen
python -um experiments.kapok_apply eval export
refresh_vectorai_receipt KAPOK-EVAL-DECISIONS
python -um experiments.kapok_apply eval verify
python -um experiments.kapok_apply eval reopen
python -um experiments.kapok_select export
refresh_vectorai_receipt KAPOK-SELECTED
python -um experiments.kapok_select verify
python -um experiments.kapok_grade_predictions val export
refresh_vectorai_receipt KAPOK-VAL-PANEL
python -um experiments.kapok_grade_predictions val verify
python -um experiments.kapok_grade_predictions val replay
python -um experiments.kapok_grade_predictions eval export
refresh_vectorai_receipt KAPOK-EVAL-PANEL
python -um experiments.kapok_grade_predictions eval verify
python -um experiments.kapok_grade_predictions eval replay
```

## PE. How much can a perfect layout optimizer still change?

[Proof](THEORY.md#1017-a-certificate-for-multi-part-answers-at-three-resolutions) · [Pilot](evidence/MORINGA-PILOT.md). Use the prior unmarked fitting features and KAPOK model from PD. The native extension uses the earlier ANISE and FENNEL code. Verify all integer rewards and histories on the replay.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export DYLD_FALLBACK_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/sklearn/.dylibs:$PWD/.venv/lib/python3.13/site-packages/torch/lib:/opt/homebrew/lib:/usr/local/lib:/usr/lib"
python -m pytest -q tests/test_moringa*.py
python -um experiments.moringa_pilot export
refresh_vectorai_receipt MORINGA-PILOT
python -um experiments.moringa_pilot verify
```

## PF. Which answers did the flattened page make impossible?

[Definitions](NUTMEG.md) · [Proof](THEORY.md#1018-combining-two-different-sentence-protections) · [Results](evidence/NUTMEG.md). Restore the earlier GINKGO reference checks and KAPOK proposal banks. Seal all the unmarked cuts before grading. The last command for each panel needs its grouped totals and the prior aggregate bounds.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_nutmeg*.py
python -um experiments.nutmeg_blocks val export
refresh_vectorai_receipt NUTMEG-VAL-BLOCKS
python -um experiments.nutmeg_blocks val verify
python -um experiments.nutmeg_blocks eval export
refresh_vectorai_receipt NUTMEG-EVAL-BLOCKS
python -um experiments.nutmeg_blocks eval verify
python -um experiments.nutmeg_grade val export
refresh_vectorai_receipt NUTMEG-VAL-GRADED
python -um experiments.nutmeg_grade val verify
python -um experiments.nutmeg_grade val replay
python -um experiments.nutmeg_grade eval export
refresh_vectorai_receipt NUTMEG-EVAL-GRADED
python -um experiments.nutmeg_grade eval verify
python -um experiments.nutmeg_grade eval replay
```

## PG. Load the solvers and their controls together

[Compatibility note and preserved hashes](evidence/NATIVE-COMPATIBILITY.md). Use a fresh process for each import order. The second test command uses the optional Apple Python 3.12 environment and wheel from FANS. In other environments that particular test is skipped.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 RAYON_NUM_THREADS=1
shasum -a256 -c {FANS,GLIMPSE-READER,LATCH,RECIPROCAL-SAMPLE,RIVER-SERVICE,KAPOK-RESPONSE,MORINGA-CORE,NATIVE-COEXISTENCE}.sha256
python -m pytest -q -rs tests/test_{native_coexistence,fans,fans_cpu,rates_native,wordfield,river,river_service,spruce,spruce_service,latch,reciprocal,water,water_live,glimpse,glimpse_live,moringa,kapok_response,mulberry}.py
tmp/band-env/bin/python -m pytest -q -rs tests/test_fans_cpu.py
```

## PH. Can the same verifier account for three kinds of service?

[Accounting](evidence/MACADAMIA-FIXTURES.md) · [Clocks](MACADAMIA-TIME.md) · [Grading](MACADAMIA-TIME-GRADE.md). Reopen the private pilot receipts from QUEUE-LIVE, CASHEW and MACADAMIA in a CPU process. Preserve the earlier files. These commands do not execute or time any new reader.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_macadamia*.py
python -um experiments.macadamia_time_audit fixtures export
refresh_vectorai_receipt MACADAMIA-TIME-FIXTURES-AUDIT
python -um experiments.macadamia_time_audit fixtures verify
```

## PI. Do the reader's own contextual summaries come from the right words?

[Corpus and numerical checks](evidence/TAMARIND-READ.md) · [Study](TAMARIND.md) · [Projection proof](THEORY.md#1020-an-exact-training-flow-that-reverses-the-order-of-reuse). Use the original local APERTURE unmarked arrays, SQuAD data, MiniLM reader, PyTorch and Transformers. The checked-in files contain summaries and digests only. Start from a clean private `tmp/tamarind` folder for a new capture.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export DYLD_FALLBACK_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/sklearn/.dylibs:$PWD/.venv/lib/python3.13/site-packages/torch/lib:/opt/homebrew/lib:/usr/local/lib:/usr/lib"
python -m pytest -q tests/test_tamarind*.py
python -um experiments.tamarind_inputs export
refresh_vectorai_receipt TAMARIND-INPUTS
python -um experiments.tamarind_inputs verify
python -um experiments.tamarind_read pilot
refresh_vectorai_receipt TAMARIND-PILOT
python -um experiments.tamarind_read repeat
python -um experiments.tamarind_read export
refresh_vectorai_receipt TAMARIND-RECORD
python -um experiments.tamarind_read verify
refresh_vectorai_receipt TAMARIND-AUDIT
python -um experiments.tamarind_read reopen
```

## PJ. How does a tighter layout certificate affect a real quotation?

[Measured layouts](evidence/MORINGA-ZOOM.md) · [Plan](MORINGA-LAYOUT.md) · [Grading](MORINGA-ZOOM.md). Complete KAPOK and OREGANO before the new placements. Rebuild and reopen the two ungraded sets before grading. Public replay needs the earlier article summaries and the new grouped results only.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export DYLD_FALLBACK_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/sklearn/.dylibs:$PWD/.venv/lib/python3.13/site-packages/torch/lib:/opt/homebrew/lib:/usr/local/lib:/usr/lib"
python -m pytest -q tests/test_moringa*.py
python -um experiments.moringa_views val export
refresh_vectorai_receipt MORINGA-VAL-VIEWS
python -um experiments.moringa_views val verify
python -um experiments.moringa_views val reopen
python -um experiments.moringa_views eval export
refresh_vectorai_receipt MORINGA-EVAL-VIEWS
python -um experiments.moringa_views eval verify
python -um experiments.moringa_views eval reopen
python -um experiments.moringa_zoom val export
refresh_vectorai_receipt MORINGA-VAL-ZOOM
python -um experiments.moringa_zoom val verify
python -um experiments.moringa_zoom val replay
python -um experiments.moringa_zoom eval export
refresh_vectorai_receipt MORINGA-EVAL-ZOOM
python -um experiments.moringa_zoom eval verify
python -um experiments.moringa_zoom eval replay
```

## PK. Can the frozen answer states replace the first retrieval pass?

[Search results](evidence/TAMARIND.md) · [Training and tests](TAMARIND-SEARCH.md). Requires the preceding reader record, the original training BGE vectors and ranked controls, and the original CASHEW question panel. The held rankings are computed twice. Run grading only after verification.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export DYLD_FALLBACK_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/sklearn/.dylibs:$PWD/.venv/lib/python3.13/site-packages/torch/lib:/opt/homebrew/lib:/usr/local/lib:/usr/lib"
python -m pytest -q tests/test_tamarind*.py
python -um experiments.tamarind_fit export
refresh_vectorai_receipt TAMARIND-FIT
python -um experiments.tamarind_fit verify
python -um experiments.tamarind_rank tune export
refresh_vectorai_receipt TAMARIND-TUNE-RANK
python -um experiments.tamarind_rank tune verify
python -um experiments.tamarind_rank tune reopen
python -um experiments.tamarind_grade tune export
refresh_vectorai_receipt TAMARIND-TUNE-GRADE
python -um experiments.tamarind_grade tune verify
python -um experiments.tamarind_rank check export
refresh_vectorai_receipt TAMARIND-CHECK-RANK
python -um experiments.tamarind_rank check verify
python -um experiments.tamarind_rank check reopen
python -um experiments.tamarind_grade check export
refresh_vectorai_receipt TAMARIND-CHECK-GRADE
python -um experiments.tamarind_grade check verify
```

## PL. Can changing just the purchase allowance rescue the twofold result?

[Results](evidence/BAOBAB.md) · [Prefix and replication proof](THEORY.md#1021-testing-every-budget-without-assuming-that-more-reading-helps). Historical replay on both complete queues with the original CHERRY bids and SUNDEW prices. Export and verify require the original private archives. The standalone replay commands use saved numerical tables and no raw text.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export DYLD_FALLBACK_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/sklearn/.dylibs:$PWD/.venv/lib/python3.13/site-packages/torch/lib:/opt/homebrew/lib:/usr/local/lib:/usr/lib"
python -m pytest -q tests/test_baobab.py
python -um experiments.baobab tune export
refresh_vectorai_receipt BAOBAB-TUNE
python -um experiments.baobab tune verify
python -um experiments.baobab tune replay
python -um experiments.baobab check export
refresh_vectorai_receipt BAOBAB-CHECK
python -um experiments.baobab check verify
python -um experiments.baobab check replay
```

## PM. Does protecting whole document blocks keep the same words?

[Plans](NUTMEG-PLACE.md), [historical comparisons](NUTMEG-REFERENCE.md) and [results](evidence/NUTMEG-ZOOM.md). The views use the original unmarked Natural Questions page cache and prior readers. Use the two final zoom replay commands alone with the public archives to repeat the paired comparisons. Only the local reference reconstruction requires the earlier private grades.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export DYLD_FALLBACK_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/sklearn/.dylibs:$PWD/.venv/lib/python3.13/site-packages/torch/lib:/opt/homebrew/lib:/usr/local/lib:/usr/lib"
python -m pytest -q tests/test_nutmeg*.py
python -um experiments.nutmeg_views val export
refresh_vectorai_receipt NUTMEG-VAL-VIEWS
python -um experiments.nutmeg_views val verify
python -um experiments.nutmeg_views val reopen
python -um experiments.nutmeg_views eval export
refresh_vectorai_receipt NUTMEG-EVAL-VIEWS
python -um experiments.nutmeg_views eval verify
python -um experiments.nutmeg_views eval reopen
python -um experiments.nutmeg_reference val export
refresh_vectorai_receipt NUTMEG-VAL-REFERENCE
python -um experiments.nutmeg_reference val verify
python -um experiments.nutmeg_reference val replay
python -um experiments.nutmeg_reference eval export
refresh_vectorai_receipt NUTMEG-EVAL-REFERENCE
python -um experiments.nutmeg_reference eval verify
python -um experiments.nutmeg_reference eval replay
python -um experiments.nutmeg_zoom val export
refresh_vectorai_receipt NUTMEG-VAL-ZOOM
python -um experiments.nutmeg_zoom val verify
python -um experiments.nutmeg_zoom val replay
python -um experiments.nutmeg_zoom eval export
refresh_vectorai_receipt NUTMEG-EVAL-ZOOM
python -um experiments.nutmeg_zoom eval verify
python -um experiments.nutmeg_zoom eval replay
```

## PN. What prevents perfect evidence retrieval on the released books?

[Attribution](YARROW.md) and [results](evidence/YARROW.md). Start from the original GutenQA split, released source files and frozen ranks. The final replay uses the public counts only and checks the earlier book summaries. For a fresh export move the four generated result files to a separate archive first.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_yarrow.py
python -um experiments.yarrow export
refresh_vectorai_receipt YARROW-RESULTS
python -um experiments.yarrow verify
python -um experiments.yarrow replay
```

## PO. Where do misses arise on the actual protected book views?

[Definitions](YARROW-VIEWS.md) and [loss decomposition](evidence/YARROW-VIEWS.md). Use the private books and sealed MARIGOLD proposals to regenerate the counts. To check the statistics alone run the two replay commands on the public counts. Both check every original MARIGOLD book total.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export DYLD_FALLBACK_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/sklearn/.dylibs:$PWD/.venv/lib/python3.13/site-packages/torch/lib:/opt/homebrew/lib:/usr/local/lib:/usr/lib"
python -m pytest -q tests/test_yarrow*.py
python -um experiments.yarrow_views val export
refresh_vectorai_receipt YARROW-VAL-VIEWS
python -um experiments.yarrow_views val verify
python -um experiments.yarrow_views val replay
python -um experiments.yarrow_views test export
refresh_vectorai_receipt YARROW-TEST-VIEWS
python -um experiments.yarrow_views test verify
python -um experiments.yarrow_views test replay
```

## PP. Can every retrieved word contribute to the estimate?

[Inputs and supervision](evidence/MIMOSA-INPUTS.md). Use the same frozen GutenQA rankings, raw books, tokenizer and MiniLM weights. Only the fitting books supply labels. All derived source tokens, targets and weights remain private. Export to an empty MIMOSA cache, or use the verification commands on an existing one.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export DYLD_FALLBACK_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/sklearn/.dylibs:$PWD/.venv/lib/python3.13/site-packages/torch/lib:/opt/homebrew/lib:/usr/local/lib:/usr/lib"
python -m pytest -q tests/test_mimosa*.py
python -um experiments.mimosa_inputs export
refresh_vectorai_receipt MIMOSA-INPUTS
python -um experiments.mimosa_inputs verify
python -um experiments.mimosa_inputs replay
python -um experiments.mimosa_teach export
refresh_vectorai_receipt MIMOSA-TEACHING
python -um experiments.mimosa_teach verify
python -um experiments.mimosa_reader probe export
refresh_vectorai_receipt MIMOSA-PROBE-READER
python -um experiments.mimosa_reader probe verify
```

## PQ. Does training on the changed words help on development?

[Losses and selection](LOBELIA-FIT.md), [development results](evidence/LOBELIA-FIT.md). Use the pinned English model and the training and development examples in the original LOBELIA preparation. Timings are device dependent. Verify each first and selected checkpoint before any final inference.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export DYLD_FALLBACK_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/sklearn/.dylibs:$PWD/.venv/lib/python3.13/site-packages/torch/lib:/opt/homebrew/lib:/usr/local/lib:/usr/lib"
python -m pytest -q tests/test_lobelia*.py
python -um experiments.lobelia_train fit ordinary
refresh_vectorai_receipt LOBELIA-ORDINARY-FIT
python -um experiments.lobelia_train verify ordinary
python -um experiments.lobelia_train fit grouped
refresh_vectorai_receipt LOBELIA-GROUPED-FIT
python -um experiments.lobelia_train verify grouped
python -um experiments.lobelia_train fit exchange
refresh_vectorai_receipt LOBELIA-EXCHANGE-FIT
python -um experiments.lobelia_train verify exchange
python -um experiments.lobelia_train fit localized
refresh_vectorai_receipt LOBELIA-LOCALIZED-FIT
python -um experiments.lobelia_train verify localized
python -um experiments.lobelia_train fit moved
refresh_vectorai_receipt LOBELIA-MOVED-FIT
python -um experiments.lobelia_train verify moved
```

## PR. Learning which source decisions remain after word search

[Design](TAMARIND-RESIDUAL.md) and [outcome](evidence/TAMARIND-RESIDUAL.md). Reuse the four fitting groups, the two article panels and all earlier TAMARIND ranks. The two replay commands use only the public article tables and summaries. The full refit and rank commands require the local input and model records. Use the same single-threaded linear algebra and check the ranking order before grading.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export DYLD_FALLBACK_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/sklearn/.dylibs:$PWD/.venv/lib/python3.13/site-packages/torch/lib:/opt/homebrew/lib:/usr/local/lib:/usr/lib"

python -m pytest -q tests/test_tamarind*.py
python -um experiments.tamarind_compete export
refresh_vectorai_receipt TAMARIND-COMPETE
python -um experiments.tamarind_compete verify
python -um experiments.tamarind_routes tune export
refresh_vectorai_receipt TAMARIND-TUNE-ROUTES
python -um experiments.tamarind_routes tune verify
python -um experiments.tamarind_competition tune export
refresh_vectorai_receipt TAMARIND-TUNE-COMPETITION
python -um experiments.tamarind_competition tune verify
python -um experiments.tamarind_competition tune replay
python -um experiments.tamarind_routes check export
refresh_vectorai_receipt TAMARIND-CHECK-ROUTES
python -um experiments.tamarind_routes check verify
python -um experiments.tamarind_competition check export
refresh_vectorai_receipt TAMARIND-CHECK-COMPETITION
python -um experiments.tamarind_competition check verify
python -um experiments.tamarind_competition check replay
```

## PS. Exact interval scoring and the book-exclusion fits

[Measurements](evidence/MIMOSA-INPUTS.md) and [proof](THEORY.md#1026-which-interior-evidence-can-an-endpoint-model-reproduce). Continue from PP. The native scorer requires a C++17 compiler and pybind11. The two separation certificates use only exact integer and rational operations.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export DYLD_FALLBACK_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/sklearn/.dylibs:$PWD/.venv/lib/python3.13/site-packages/torch/lib:/opt/homebrew/lib:/usr/local/lib:/usr/lib"

python -m pytest -q tests/test_mimosa*.py
python -um experiments.mimosa_reader moments export
refresh_vectorai_receipt MIMOSA-MOMENTS-READER
python -um experiments.mimosa_reader moments verify
python -um experiments.mimosa_reader compress export
refresh_vectorai_receipt MIMOSA-COMPRESS-READER
python -um experiments.mimosa_reader compress verify
```

## PT. Train and replicate all interval readers

[Fitting design](MIMOSA-FIT.md), [training measurements](evidence/MIMOSA-FIT.md) and [display criterion](MIMOSA-VIEWS.md). Continue from PS. Reopen all 24 projections, using only training labels. Preserve both sets of scaling parameters and all three snapshots per model. The same initialization and order are used in each process.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export DYLD_FALLBACK_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/sklearn/.dylibs:$PWD/.venv/lib/python3.13/site-packages/torch/lib:/opt/homebrew/lib:/usr/local/lib:/usr/lib"

python -m pytest -q tests/test_mimosa*.py
python -um experiments.mimosa_reader train export
refresh_vectorai_receipt MIMOSA-TRAIN-READER
python -um experiments.mimosa_reader train verify
python -um experiments.mimosa_fit raw export
refresh_vectorai_receipt MIMOSA-FIT-RAW
python -um experiments.mimosa_fit raw verify
python -um experiments.mimosa_fit aligned export
refresh_vectorai_receipt MIMOSA-FIT-ALIGNED
python -um experiments.mimosa_fit aligned verify
```

## PU. Choose the interval models on 16 books

[MIMOSA development](evidence/MIMOSA-CHOICE.md). Use the same frozen word reader and inputs as in PT. Regenerate all 54 response sets before opening the original labels. Freeze one choice per model.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export DYLD_FALLBACK_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/sklearn/.dylibs:$PWD/.venv/lib/python3.13/site-packages/torch/lib:/opt/homebrew/lib:/usr/local/lib:/usr/lib"

python -m pytest -q tests/test_mimosa*.py
python -um experiments.mimosa_reader val export
refresh_vectorai_receipt MIMOSA-VAL-READER
python -um experiments.mimosa_reader val verify
python -um experiments.mimosa_forecast val export
refresh_vectorai_receipt MIMOSA-VAL-FORECAST
python -um experiments.mimosa_forecast val verify
python -um experiments.mimosa_choice val export
refresh_vectorai_receipt MIMOSA-VAL-CHOICE
python -um experiments.mimosa_choice val verify
python -um experiments.mimosa_choice val replay
```

## PV. Test five ways of learning from scope edits

[LOBELIA results](evidence/LOBELIA.md) require the earlier trained adapters, BEGONIA, CALENDULA and both HIBISCUS records. Read each request independently. Recheck every input with different batch slots. Replay from aggregate data alone with the last command.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export DYLD_FALLBACK_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/sklearn/.dylibs:$PWD/.venv/lib/python3.13/site-packages/torch/lib:/opt/homebrew/lib:/usr/local/lib:/usr/lib"

python -m pytest -q tests/test_lobelia*.py
python -um experiments.lobelia_read ordinary export
refresh_vectorai_receipt LOBELIA-ORDINARY-READ
python -um experiments.lobelia_read grouped export
refresh_vectorai_receipt LOBELIA-GROUPED-READ
python -um experiments.lobelia_read exchange export
refresh_vectorai_receipt LOBELIA-EXCHANGE-READ
python -um experiments.lobelia_read localized export
refresh_vectorai_receipt LOBELIA-LOCALIZED-READ
python -um experiments.lobelia_read moved export
refresh_vectorai_receipt LOBELIA-MOVED-READ
python -um experiments.lobelia_grade export
refresh_vectorai_receipt LOBELIA-GRADED
python -um experiments.lobelia_grade verify
python -um experiments.lobelia_grade replay
```

## PW. Choose the short and long displays before comparing books

[MIMOSA views](evidence/MIMOSA-VIEWS.md). Use PU as input. Preserve the probabilities of discarded and unrepresentable intervals in the accounting.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export DYLD_FALLBACK_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/sklearn/.dylibs:$PWD/.venv/lib/python3.13/site-packages/torch/lib:/opt/homebrew/lib:/usr/local/lib:/usr/lib"

python -m pytest -q tests/test_mimosa*.py
python -um experiments.mimosa_views val export
refresh_vectorai_receipt MIMOSA-VAL-VIEWS
python -um experiments.mimosa_views val verify
python -um experiments.mimosa_grade val export
refresh_vectorai_receipt MIMOSA-VAL-GRADED
python -um experiments.mimosa_grade val verify
python -um experiments.mimosa_grade val replay
python -um experiments.mimosa_report val export
refresh_vectorai_receipt MIMOSA-VAL-REPORT
python -um experiments.mimosa_report val replay
```

## PX. Restore a message from a skipped passage word

[HORNBEAM numerical checks](evidence/HORNBEAM-PILOT.md) use the fitted PINE reader, previous POPLAR decisions and article labels only at the eventual grading step. Run these checks on MLX before the larger captures.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export DYLD_FALLBACK_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/sklearn/.dylibs:$PWD/.venv/lib/python3.13/site-packages/torch/lib:/opt/homebrew/lib:/usr/local/lib:/usr/lib"

python -m pytest -q tests/test_hornbeam*.py
python -um experiments.hornbeam_probe export
refresh_vectorai_receipt HORNBEAM-PROBE
python -um experiments.hornbeam_probe verify
python -um experiments.hornbeam_read pilot export
refresh_vectorai_receipt HORNBEAM-PILOT
python -um experiments.hornbeam_read pilot verify
```

## PY. Check which reading histories a direct model can reconstruct

[PALMETTO measurements](evidence/PALMETTO-INPUTS.md) require the canonical observations and the five completed English readers. Compare all seven feature sets before calibration.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export DYLD_FALLBACK_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/sklearn/.dylibs:$PWD/.venv/lib/python3.13/site-packages/torch/lib:/opt/homebrew/lib:/usr/local/lib:/usr/lib"

python -m pytest -q tests/test_palmetto*.py
python -um experiments.palmetto_inputs export
refresh_vectorai_receipt PALMETTO-INPUTS
python -um experiments.palmetto_inputs verify
```

## PZ. Check the candidate ceiling on sixty comparison books

Use the same [locked settings](MIMOSA-CHOICE.md) chosen on development books. Repeat the projected token features, evaluate every interval, then open the marks for [list and confidence comparisons](evidence/MIMOSA-FORECAST.md). The last command requires only the public score arrays.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export DYLD_FALLBACK_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/sklearn/.dylibs:$PWD/.venv/lib/python3.13/site-packages/torch/lib:/opt/homebrew/lib:/usr/local/lib:/usr/lib"

python -m pytest -q tests/test_mimosa*.py
python -um experiments.mimosa_reader test export
refresh_vectorai_receipt MIMOSA-TEST-READER
python -um experiments.mimosa_reader test verify
python -um experiments.mimosa_forecast test export
refresh_vectorai_receipt MIMOSA-TEST-FORECAST
python -um experiments.mimosa_forecast test verify
python -um experiments.mimosa_choice test export
refresh_vectorai_receipt MIMOSA-TEST-CHOICE
python -um experiments.mimosa_choice test verify
python -um experiments.mimosa_choice test replay
```

## QA. Do changes in the order of evidence improve negation?

Run after PY and PV. Use the existing eleven observations per view. Refit the 218 controls and interventions on passage folds, seal the selection, then refit and grade. [Results and costs](evidence/PALMETTO.md) include all alternatives and all 7,240 items.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export DYLD_FALLBACK_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/sklearn/.dylibs:$PWD/.venv/lib/python3.13/site-packages/torch/lib:/opt/homebrew/lib:/usr/local/lib:/usr/lib"

python -m pytest -q tests/test_palmetto*.py
python -um experiments.palmetto_fit dev export
refresh_vectorai_receipt PALMETTO-DEV-VOTES
python -um experiments.palmetto_fit dev verify
python -um experiments.palmetto_fit choose export
refresh_vectorai_receipt PALMETTO-CHOSEN
python -um experiments.palmetto_fit choose verify
python -um experiments.palmetto_fit test export
refresh_vectorai_receipt PALMETTO-TEST-VOTES
python -um experiments.palmetto_fit test verify
python -um experiments.palmetto_grade export
refresh_vectorai_receipt PALMETTO-GRADED
python -um experiments.palmetto_grade verify
python -um experiments.palmetto_grade replay
```

## QB. Evaluate one interpolated message at five possible depths

Run after PX with the same adapted weights. Each sweep has 70 choices. Rerun both panels, choose on the first, then compare on the second. [Results with preparation](evidence/HORNBEAM.md) keep both arithmetic conventions. The grading replays require no GPU.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export DYLD_FALLBACK_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/sklearn/.dylibs:$PWD/.venv/lib/python3.13/site-packages/torch/lib:/opt/homebrew/lib:/usr/local/lib:/usr/lib"

python -m pytest -q tests/test_hornbeam*.py
python -um experiments.hornbeam_read tune export
refresh_vectorai_receipt HORNBEAM-TUNE
python -um experiments.hornbeam_read tune verify
python -um experiments.hornbeam_read check export
refresh_vectorai_receipt HORNBEAM-CHECK
python -um experiments.hornbeam_read check verify
python -um experiments.hornbeam_grade tune export
refresh_vectorai_receipt HORNBEAM-TUNE-SCORES
python -um experiments.hornbeam_grade tune verify
python -um experiments.hornbeam_grade tune replay
python -um experiments.hornbeam_grade check export
refresh_vectorai_receipt HORNBEAM-CHECK-SCORES
python -um experiments.hornbeam_grade check verify
python -um experiments.hornbeam_grade check replay
python -um experiments.hornbeam_pair export
refresh_vectorai_receipt HORNBEAM-REPORT
python -um experiments.hornbeam_pair verify
```

## QC. Enumerate only the sentences in the present display

Run after PV. Build the [input census](evidence/LANTANA-INPUTS.md) and regenerate the price of each menu from the exact per-request lengths. The model weights are required for checking the tokenizer inventory. No reader inference occurs here.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_lantana*.py
python -um experiments.lantana_inputs export
refresh_vectorai_receipt LANTANA-INPUTS
python -um experiments.lantana_inputs verify
python -um experiments.lantana_cost export
refresh_vectorai_receipt LANTANA-COST
python -um experiments.lantana_cost verify
```

## QD. Enumerate compatible quotation outcomes on development books

Build the native index on first use and regenerate the [display census](evidence/ACACIA-INPUTS.md). The first two development books were used to inspect shapes. No marked targets are loaded.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export DYLD_FALLBACK_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/sklearn/.dylibs:$PWD/.venv/lib/python3.13/site-packages/torch/lib:/opt/homebrew/lib:/usr/local/lib:/usr/lib"

python -m pytest -q tests/test_acacia.py
python -um experiments.acacia_inputs val export
refresh_vectorai_receipt ACACIA-VAL-INPUTS
python -um experiments.acacia_inputs val verify
```

## QE. Rebuild all 31 services twice on the pilot requests

[Rehearsal](evidence/MACADAMIA-REHEARSAL.md). Run with the assets and code from the earlier fixture audit. Rebuilds may write private receipts. The audit verifies the two orders separately. The timing here is deliberately excluded from speed claims.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export DYLD_FALLBACK_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/sklearn/.dylibs:$PWD/.venv/lib/python3.13/site-packages/torch/lib:/opt/homebrew/lib:/usr/local/lib:/usr/lib"

python -m pytest -q tests/test_macadamia*.py
python -um experiments.macadamia_time pilot
refresh_vectorai_receipt MACADAMIA-TIME-PILOT
python -um experiments.macadamia_time_audit pilot export
refresh_vectorai_receipt MACADAMIA-TIME-PILOT-AUDIT
python -um experiments.macadamia_time_audit pilot verify
```

## QF. How reliably can we predict the probability of a visible quotation?

[Held-book forecast](evidence/ACACIA-FORECAST.md) after QD. Generate the 181 inputs with no access to the target. During fitting, verify both physical containment and membership in the precomputed family of possible outcomes for each of the 480 development questions. Reproduce the probabilities and the choice among all twelve forecasts.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export DYLD_FALLBACK_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/sklearn/.dylibs:$PWD/.venv/lib/python3.13/site-packages/torch/lib:/opt/homebrew/lib:/usr/local/lib:/usr/lib"
python -m pytest -q tests/test_acacia*.py
python -um experiments.acacia_features export
refresh_vectorai_receipt ACACIA-VAL-FEATURES
python -um experiments.acacia_features verify
python -um experiments.acacia_fit val export
refresh_vectorai_receipt ACACIA-VAL-FIT
python -um experiments.acacia_fit val verify
```

## QG. How much does a guaranteed probability improvement help the final quotation?

[Development decisions and bounds](evidence/ACACIA-DECISION.md) after QF. Freeze all placements and their alternatives before opening the outcomes. Check exact source addresses, lower certificates and feasible oracle coverage. The final two commands replay 10,000 paired book draws using the numeric grades.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export DYLD_FALLBACK_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/sklearn/.dylibs:$PWD/.venv/lib/python3.13/site-packages/torch/lib:/opt/homebrew/lib:/usr/local/lib:/usr/lib"
python -m pytest -q tests/test_acacia*.py
python -um experiments.acacia_decision val export
refresh_vectorai_receipt ACACIA-VAL-PLACED
python -um experiments.acacia_decision val verify
python -um experiments.acacia_grade val export
refresh_vectorai_receipt ACACIA-VAL-GRADED
python -um experiments.acacia_grade val verify
python -um experiments.acacia_report val export
refresh_vectorai_receipt ACACIA-VAL-REPORT
python -um experiments.acacia_report val verify
```

## QH. How far does increasing resolution help the whole-sentence reader?

[60-book display counts](evidence/MIMOSA-BOOKS.md) after PZ. Construct, verify and grade the frozen views for 480 policies. Keep every empty answer, guard failure and previously lost position. The full paired comparison waits for the remaining direct competitors.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export DYLD_FALLBACK_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/sklearn/.dylibs:$PWD/.venv/lib/python3.13/site-packages/torch/lib:/opt/homebrew/lib:/usr/local/lib:/usr/lib"
python -m pytest -q tests/test_mimosa*.py
python -um experiments.mimosa_views test export
refresh_vectorai_receipt MIMOSA-TEST-VIEWS
python -um experiments.mimosa_views test verify
python -um experiments.mimosa_grade test export
refresh_vectorai_receipt MIMOSA-TEST-GRADED
python -um experiments.mimosa_grade test verify
python -um experiments.mimosa_grade test replay
```

## QI. Can a new path preserve every previously possible literal hit?

[Proof and development result](evidence/DOGWOOD.md) after QG. Rebuild the choices without marks, repeat them, then verify every opportunity set and outcome before replaying the comparisons. The final table uses all 480 questions.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_dogwood*.py
python -um experiments.dogwood val placed export
refresh_vectorai_receipt DOGWOOD-VAL-PLACED
python -um experiments.dogwood val placed verify
python -um experiments.dogwood val graded export
refresh_vectorai_receipt DOGWOOD-VAL-GRADED
python -um experiments.dogwood val graded verify
python -um experiments.dogwood_report val export
refresh_vectorai_receipt DOGWOOD-VAL-REPORT
python -um experiments.dogwood_report val verify
```

## QJ. What would a perfect selector have to change in the earlier draft?

[Whole-source limits](evidence/IRONWOOD.md) after QI. Reconstruct actual source words for every feasible price optimum. Compare to exhaustive enumeration in small examples and to the direct choices with all 10,000 paired book draws.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_ironwood*.py
python -um experiments.ironwood val export
refresh_vectorai_receipt IRONWOOD-VAL-PRICES
python -um experiments.ironwood val verify
python -um experiments.ironwood_report val export
refresh_vectorai_receipt IRONWOOD-VAL-REPORT
python -um experiments.ironwood_report val verify
```

## QK. Can duplicate source text lift the literal protection ceiling?

[Complete-book duplicate search](evidence/BANYAN.md) after QJ. Confirm every physical witness, test the remaining disjunctions of source positions to completion, compare exact display contents and replay the numeric results.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_banyan*.py
python -um experiments.banyan val export
refresh_vectorai_receipt BANYAN-VAL-PRICES
python -um experiments.banyan val verify
python -um experiments.banyan_report val export
refresh_vectorai_receipt BANYAN-VAL-REPORT
python -um experiments.banyan_report val verify
```

## QL. How many document prefixes are actually shared?

[Cost census](evidence/HEATHER-INPUTS.md) using the existing GUTEN ranked locations and checked Qwen tokenizer. The census does not require the device weights or any target marks.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_heather*.py
python -um experiments.heather_inputs export
refresh_vectorai_receipt HEATHER-INPUTS
python -um experiments.heather_inputs verify
```

## QM. Which reader is fastest when every service starts from the book?

[Outer and internal clocks](evidence/MACADAMIA-TIME.md) · [Plan](MACADAMIA-TIME.md) · [Grading](MACADAMIA-TIME-GRADE.md). Complete and verify the separate 17-question rehearsal first. Use a fresh private output directory for the two ordered runs. Keep other research compute idle until timing closes. Run the independent receipt audit before opening grades. The last replay needs the sealed article scores and CASHEW draws, with no accelerator work.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export DYLD_FALLBACK_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/sklearn/.dylibs:$PWD/.venv/lib/python3.13/site-packages/torch/lib:/opt/homebrew/lib:/usr/local/lib:/usr/lib"

python -m pytest -q tests/test_macadamia_time*.py
python -um experiments.macadamia_time check
refresh_vectorai_receipt MACADAMIA-TIME-CHECK
python -um experiments.macadamia_time_audit check export
refresh_vectorai_receipt MACADAMIA-TIME-CHECK-AUDIT
python -um experiments.macadamia_time_audit check verify
python -um experiments.macadamia_time_grade export
refresh_vectorai_receipt MACADAMIA-TIME-GRADED
python -um experiments.macadamia_time_grade verify
python -um experiments.macadamia_time_grade replay
```

## QN. Does the cheapest qualifying reader change with the quality rule?

[Decision](evidence/CAPER.md) · [Prespecified follow-up](CAPER.md). Use the same public article scores and frozen clocks as QM. The two ordinary gates do not exclude an observation for missing a late group. Check the original four-measure totals before storing any additional comparisons.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export DYLD_FALLBACK_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/sklearn/.dylibs:$PWD/.venv/lib/python3.13/site-packages/torch/lib:/opt/homebrew/lib:/usr/local/lib:/usr/lib"

python -m pytest -q tests/test_caper.py
python -um experiments.caper export
refresh_vectorai_receipt CAPER-RESULTS
python -um experiments.caper verify
```

## QO. Can attention in a document be measured twice with different suffixes?

[Pilot](evidence/HEATHER-PILOT.md) · [Storage law](HEATHER-READ.md) · [Bound](THEORY.md#1045-which-attention-choices-cannot-change-when-the-record-is-rounded). Use the same frozen model and separate CPU and MLX environments as HAZEL. Compute the unmarked fitting prompts at depth five. Repeat the numerical controls before constructing the three independent unmarked input tapes. The inputs are private and are compared by exact hash.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_heather*.py
python -um experiments.heather_pack pilot 5 export
refresh_vectorai_receipt HEATHER-PILOT-PACK
python -um experiments.heather_pack pilot 5 verify
/opt/homebrew/bin/python3.11 -um experiments.heather_pilot export
refresh_vectorai_receipt HEATHER-PILOT-RESULT
/opt/homebrew/bin/python3.11 -um experiments.heather_pilot verify
python -um experiments.heather_pack train 5 export
refresh_vectorai_receipt HEATHER-TRAIN-PACK
python -um experiments.heather_pack train 5 verify
python -um experiments.heather_pack val 5 export
refresh_vectorai_receipt HEATHER-VAL-PACK
python -um experiments.heather_pack val 5 verify
python -um experiments.heather_pack test 5 export
refresh_vectorai_receipt HEATHER-TEST-PACK
python -um experiments.heather_pack test 5 verify
```

## QP. How much of a sentence interaction survives the cheaper reading?

[Measured development outcomes](evidence/LANTANA-CHOICE.md) · [Frozen comparison](LANTANA-GRADE.md). Read every reachable subset for development only. The verification pass regenerates the logits. Preserve the two iteration-limit outcomes. All later comparison scores must use the policies fixed here.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export DYLD_FALLBACK_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/sklearn/.dylibs:$PWD/.venv/lib/python3.13/site-packages/torch/lib:/opt/homebrew/lib:/usr/local/lib:/usr/lib"

python -m pytest -q tests/test_lantana*.py
python -um experiments.lantana_read dev export
refresh_vectorai_receipt LANTANA-DEV-READ
python -um experiments.lantana_read dev verify
python -um experiments.lantana_field dev export
refresh_vectorai_receipt LANTANA-DEV-FIELD
python -um experiments.lantana_field dev verify
python -um experiments.lantana_fit dev export
refresh_vectorai_receipt LANTANA-DEV-VOTES
python -um experiments.lantana_fit dev verify
python -um experiments.lantana_fit choose export
refresh_vectorai_receipt LANTANA-CHOSEN
python -um experiments.lantana_fit choose verify
```

## QQ. Which displays share the same worst and best legal quotation assignments?

[Both finite enumerations](evidence/HOLLY.md) run on CPU with integer masses and no book data. The second reads the first table, checks every denominator and counts remaining slack.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_holly*.py
python -um experiments.holly_check export
refresh_vectorai_receipt HOLLY-EXHAUSTIVE
python -um experiments.holly_check verify
python -um experiments.holly_upper export
refresh_vectorai_receipt HOLLY-UPPER-EXHAUSTIVE
python -um experiments.holly_upper verify
```

## QR. Which part of reading the quotation opening helped on the 60 books?

[Opening measurements and final displays](evidence/SYCAMORE.md) require the sealed prompts and fitted models for a new read. The final reporting commands use the saved aggregate books. Keep the 128-expansion limit, including the unresolved objective.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export DYLD_FALLBACK_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/sklearn/.dylibs:$PWD/.venv/lib/python3.13/site-packages/torch/lib:/opt/homebrew/lib:/usr/local/lib:/usr/lib"

python -m pytest -q tests/test_sycamore*.py tests/test_hazel*.py
/opt/homebrew/bin/python3.11 -um experiments.hazel_read test export
refresh_vectorai_receipt HAZEL-TEST-READ
/opt/homebrew/bin/python3.11 -um experiments.hazel_read test verify
refresh_vectorai_receipt HAZEL-TEST-CONTROL
python -um experiments.sycamore_predict test export
refresh_vectorai_receipt SYCAMORE-TEST-VIEWS
python -um experiments.sycamore_predict test verify
python -um experiments.sycamore_grade test export
refresh_vectorai_receipt SYCAMORE-TEST-GRADED
python -um experiments.sycamore_grade test verify
python -um experiments.sycamore_report export
refresh_vectorai_receipt SYCAMORE-RESULTS
python -um experiments.sycamore_report verify
```

## QS. Does using every span beat the readers with deeper openings?

[Resolution and paired results](evidence/MIMOSA-PAIRED.md) include all earlier readings and the opening study above. Run after the MIMOSA placements and the SYCAMORE evaluation grades. These reporting commands need no new GPU reading.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export DYLD_FALLBACK_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/sklearn/.dylibs:$PWD/.venv/lib/python3.13/site-packages/torch/lib:/opt/homebrew/lib:/usr/local/lib:/usr/lib"

python -m pytest -q tests/test_mimosa*.py
python -um experiments.mimosa_report test export
refresh_vectorai_receipt MIMOSA-TEST-REPORT
python -um experiments.mimosa_report test replay
```

## QT. Does adaptive refinement return the same nested path as exhaustive enumeration?

[Integer verification](evidence/HOLLY-PATH.md) compiles the small C++17 menu solver and compares it with exhaustive Python placement. All costs in the table are measurements of individual runs.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_holly_path.py
python -um experiments.holly_path export
refresh_vectorai_receipt HOLLY-PATH-CHECK
python -um experiments.holly_path verify
```

## QU. Do the guaranteed probability improvements carry over to 60 novels?

[Probability and quotation outcomes](evidence/ACACIA-BOOKS.md) use the development choice unchanged. Reconstruct the frozen menus, fit on development, place all candidates and only then grade the 60 books. Each stage has its separate replay.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export DYLD_FALLBACK_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/sklearn/.dylibs:$PWD/.venv/lib/python3.13/site-packages/torch/lib:/opt/homebrew/lib:/usr/local/lib:/usr/lib"

python -m pytest -q tests/test_acacia*.py
python -um experiments.acacia_inputs test export
refresh_vectorai_receipt ACACIA-TEST-INPUTS
python -um experiments.acacia_inputs test verify
python -um experiments.acacia_fit test export
refresh_vectorai_receipt ACACIA-TEST-FIT
python -um experiments.acacia_fit test verify
python -um experiments.acacia_decision test export
refresh_vectorai_receipt ACACIA-TEST-PLACED
python -um experiments.acacia_decision test verify
python -um experiments.acacia_grade test export
refresh_vectorai_receipt ACACIA-TEST-GRADED
python -um experiments.acacia_grade test verify
python -um experiments.acacia_report test export
refresh_vectorai_receipt ACACIA-TEST-REPORT
python -um experiments.acacia_report test verify
```

## QV. Can a protected rewrite catch up on 60 books?

[Protected placements and two whole-book ceilings](evidence/PROTECTION-BOOKS.md) follow QU. Rebuild the protected placements before grading. The two oracle diagnostics require the answer key and cannot supply reader features.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export DYLD_FALLBACK_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/sklearn/.dylibs:$PWD/.venv/lib/python3.13/site-packages/torch/lib:/opt/homebrew/lib:/usr/local/lib:/usr/lib"

python -m pytest -q tests/test_dogwood*.py tests/test_ironwood*.py tests/test_banyan*.py
python -um experiments.dogwood test placed export
refresh_vectorai_receipt DOGWOOD-TEST-PLACED
python -um experiments.dogwood test placed verify
python -um experiments.dogwood test graded export
refresh_vectorai_receipt DOGWOOD-TEST-GRADED
python -um experiments.dogwood test graded verify
python -um experiments.dogwood_report test export
refresh_vectorai_receipt DOGWOOD-TEST-REPORT
python -um experiments.dogwood_report test verify
python -um experiments.ironwood test export
refresh_vectorai_receipt IRONWOOD-TEST-PRICES
python -um experiments.ironwood test verify
python -um experiments.ironwood_report test export
refresh_vectorai_receipt IRONWOOD-TEST-REPORT
python -um experiments.ironwood_report test verify
python -um experiments.banyan test export
refresh_vectorai_receipt BANYAN-TEST-PRICES
python -um experiments.banyan test verify
python -um experiments.banyan_report test export
refresh_vectorai_receipt BANYAN-TEST-REPORT
python -um experiments.banyan_report test verify
```

## QW. How much does a finer display grid buy after paying to build it?

[Measured placement costs and outcomes](evidence/HOLLY-BOOKS.md) require the same MIMOSA input receipts and proposals as QU, the native path checks in QT and the outcomes from QV. Verify before grading each split. Timings are local, numerical decisions must reproduce.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export DYLD_FALLBACK_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/sklearn/.dylibs:$PWD/.venv/lib/python3.13/site-packages/torch/lib:/opt/homebrew/lib:/usr/local/lib:/usr/lib"

python -m pytest -q tests/test_holly*.py
python -um experiments.holly_books val export
refresh_vectorai_receipt HOLLY-BOOKS-VAL-PLACED
python -um experiments.holly_books val verify
refresh_vectorai_receipt HOLLY-BOOKS-VAL-REPLAY
python -um experiments.holly_grade val grade export
refresh_vectorai_receipt HOLLY-GRADE-VAL-GRADED
python -um experiments.holly_grade val grade verify
python -um experiments.holly_grade val report export
refresh_vectorai_receipt HOLLY-GRADE-VAL-REPORT
python -um experiments.holly_grade val report verify
python -um experiments.holly_books test export
refresh_vectorai_receipt HOLLY-BOOKS-TEST-PLACED
python -um experiments.holly_books test verify
refresh_vectorai_receipt HOLLY-BOOKS-TEST-REPLAY
python -um experiments.holly_grade test grade export
refresh_vectorai_receipt HOLLY-GRADE-TEST-GRADED
python -um experiments.holly_grade test grade verify
python -um experiments.holly_grade test report export
refresh_vectorai_receipt HOLLY-GRADE-TEST-REPORT
python -um experiments.holly_grade test report verify
```

## QX. Which gains survive a change of comparator?

[Retrospective audit](evidence/LINEAGE.md) starts with the published numerical outputs in [the input inventory](results/lineage_sources.csv), including the sibling bookfield study. It has no model or private cache dependency. Export checks existing output files before attempting any write. The original model timing studies are separate.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_lineage.py
python -m experiments.lineage export
refresh_vectorai_receipt LINEAGE-RESULTS
python -m experiments.lineage verify
```

## QY. Does an independent implementation reproduce the published-release book scores?

Use the two [pinned data files](https://huggingface.co/datasets/LumberChunker/GutenQA/tree/5f0f6f10d92a819f8efac7c10c0c983033bbe430) from §IL in `tmp/fable/sources`. With those files and the saved ranking tensor, the [score audit](evidence/GUTEN-AUDIT.md) requires NumPy and PyArrow only. The authors' workbook and embedding model are not required to check our ranking scores.

```sh
python -m pytest -q tests/test_guten_audit.py
python -m experiments.guten_audit export
refresh_vectorai_receipt GUTEN-AUDIT-RESULTS
python -m experiments.guten_audit verify
```

## QZ. Does a direct evaluation preserve the decisions in every book region?

Use a single numerical thread and the extension builder from §IL. Start with the ungraded locations, embeddings and score receipts for the original 100 books from §IL and §IW. Keep the private inputs and `tmp/guten_controls/plan_*.npz` out of version control. The [input checks](evidence/GUTEN-CONTROLS-INPUTS.md) use the old shortlists for verification after the new search. Repeat after export to rebuild the numeric arrays from their sources and compare them with the stored selections. The first clock is preserved.

```sh
python -m pytest -q tests/test_guten_controls.py
python -m experiments.guten_control_inputs export
refresh_vectorai_receipt GUTEN-CONTROLS-INPUTS
python -m experiments.guten_control_inputs verify
```

## RA. Can other readers link evidence just as well?

[Decisions and data](evidence/NOVEL-CONTROLS.md) · [Controls](NOVEL-CONTROLS.md) · [Schedules](NOVEL-CONTROLS-PLACEMENT.md) · [Follow-up](NOVEL-CONTROLS-TAIL.md)

Recompute the grouped estimates and 10,000 paired title resamples from the anonymous counts and receipts. These commands do not require private editions, checkpoint weights or inference. Use one numerical thread throughout.

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m experiments.novel_control_report replay
python -m experiments.novel_control_extended replay
```

An independent placement rebuild needs the full-volume, ordered path, fragment, role, review and scatter inputs in their original cache locations. Recreate those from the earlier sections and check the title-panel manifest in `results/novel_controls_inputs.csv`. The small public tokenizer files are checked against the pinned model revision. No BGE-large-en weights are needed for this part. The reader runs complete nested schedules, verifies archived positions and records a digest before opening the annotations. Use the existing receipt helper for scratch runs. Do not mix freshly timed outputs with previously archived time records.

```sh
python -m experiments.novel_control_source small
python -m pytest -q tests/test_novel_controls.py
python -m experiments.novel_control_inputs export
refresh_vectorai_receipt NOVEL-CONTROLS-INPUTS
python -m experiments.novel_control_inputs verify
python -m experiments.novel_control_place export
python -m experiments.novel_control_place verify
refresh_vectorai_receipt NOVEL-CONTROLS-LEGACY
python -m experiments.novel_control_grade export
python -m experiments.novel_control_grade verify
refresh_vectorai_receipt NOVEL-CONTROLS-PANELS
python -m experiments.novel_control_report export
refresh_vectorai_receipt NOVEL-CONTROLS-RESULTS
python -m experiments.novel_control_report verify
python -m experiments.novel_control_tail place_export
python -m experiments.novel_control_tail place_verify
refresh_vectorai_receipt NOVEL-CONTROLS-TAIL-READY
python -m experiments.novel_control_tail grade_export
python -m experiments.novel_control_tail grade_verify
refresh_vectorai_receipt NOVEL-CONTROLS-TAIL-PANELS
python -m experiments.novel_control_extended export
refresh_vectorai_receipt NOVEL-CONTROLS-CHECKS
python -m experiments.novel_control_extended verify
```

## RB. Do the compact book equations survive the new comparisons?

Use [MATCHING](evidence/MATCHING.md) to interpret the experiments. The paired intervals, rank summary and exact intersections can be regenerated from the published numerical panels. No source matrix, private model or third-party compaction code is required for this replay.

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m experiments.matching_grade replay
```

For the optional full calculation, use a scratch copy, the sources and calibration from §DD and the same CPU backend. Preserve the published clocks. Remove only the new MATCHING result copies in the scratch output directory before a new export. The source command retrieves the three pinned MIT modules and their license in the ignored `tmp/matching/original/` folder and checks the content hashes before use. The full fits use one numerical thread throughout. Renew the indicated checksums from your own run in the scratch copy.

```sh
python -m experiments.matching_source
python -m pytest -q tests/test_matching.py tests/test_matching_score.py tests/test_rays.py
for stage in parity fit storage
do
    python -m "experiments.matching_$stage" export
    python -m "experiments.matching_$stage" verify
done
refresh_vectorai_receipt MATCHING-READY
python -m experiments.matching_rank export
python -m experiments.matching_rank verify
refresh_vectorai_receipt MATCHING-ANALYSIS
python -m experiments.matching_read export
refresh_vectorai_receipt MATCHING-READ
python -m experiments.matching_read verify
python -m experiments.matching_grade export
refresh_vectorai_receipt MATCHING-RESULTS
python -m experiments.matching_grade verify
```

The original role-swap check uses the separate [bookfield](../bookfield/ATTRIBUTION-ROLES-RESULTS.md) environment. From `bookfield/` run `python -S -m experiments.attribution_roles` for the published choices. Add the original weights and use `python -m experiments.attribution_roles --encode` for the candidate-order intervention.

## RC. Does rounding change the choice of evidence?

[HEATHER training measurements](evidence/HEATHER-TRAIN.md) use the fitting inputs of §QO. Public receipts are sufficient for the recount. Full measurement needs the matching source records, model, MLX version and a clean copy of the scratch directory. The repeat reads every record and recomputes one pair per book. Retain the elapsed times separately when comparing machines.

```sh
shasum -c HEATHER-*.sha256
python -S -m experiments.heather_round
```

In a fresh local reproduction after §QO run these commands to regenerate the underlying records.

```sh
/opt/homebrew/bin/python3.11 -um experiments.heather_read train capture
refresh_vectorai_receipt HEATHER-TRAIN-READ
/opt/homebrew/bin/python3.11 -um experiments.heather_read train repeat
refresh_vectorai_receipt HEATHER-TRAIN-REPEAT
python -S -m experiments.heather_round
```

## RD. Can a fixed title preference explain the attention failure?

[Paired book assignments and exact correction limits](evidence/TITLE-PAIR.md) use the saved §RB and RAYS panels and no model weights. The first command checks the exact-rank and integer optimization tests. The replay verifies all score and interval tables, exact maxima, rational offsets and numerical cutoffs. Use `verify` in place of `replay` for byte comparisons in the original environment.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_title_pair.py tests/test_title_offset.py
shasum -c TITLE-PAIR-*.sha256 TITLE-OFFSET-*.sha256
python -um experiments.title_pair replay
python -um experiments.title_offset replay
```

## RE. Can the original generated solver find passages in four longer books?

[Four-book results](evidence/RESPONSE-AUDIT.md) use the earlier study's frozen generator, §DD and BEARINGS inputs, and the same archived comparisons as §RA. A public CPU replay reads the population costs, word schedules and anonymous outcomes. It requires the public manifests and numerical packages. No encoder or book downloads.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_response_{audit,display,score,oracle}.py
shasum -c RESPONSE-{AUDIT,WRITE,READ,GRADE,ORACLE}*.sha256 RESPONSE-{WRITTEN,REWRITE,REPLAY,GRADED,REPORT,RESULTS,FULL-PLAN}.sha256
python -um experiments.response_report replay
python -um experiments.response_oracle replay
```

For the optional refresh, use a fresh scratch copy with §RA, the original private RAYS fitted arrays, BEARINGS projections, the exact gate weights and the source packages in the adjacent `bookfield/` directory. Keep timing artifacts separate. Recompute the receipts from your run inside the scratch copy. Verification of the gate and all projections requires the original Torch backend. The two query passes require only prepared question inputs and paragraph records, with the C++ word placement and shared solver tables.

```sh
python -um experiments.response_tables export
python -um experiments.response_tables verify
refresh_vectorai_receipt RESPONSE-AUDIT-TABLES
python -um experiments.response_write export
refresh_vectorai_receipt RESPONSE-WRITTEN
python -um experiments.response_write verify
refresh_vectorai_receipt RESPONSE-REWRITE
python -um experiments.response_read export
refresh_vectorai_receipt RESPONSE-READ
python -um experiments.response_read verify
refresh_vectorai_receipt RESPONSE-REPLAY
python -um experiments.response_grade export
refresh_vectorai_receipt RESPONSE-GRADED
python -um experiments.response_grade verify
python -um experiments.response_report export
refresh_vectorai_receipt RESPONSE-RESULTS
python -um experiments.response_report verify
python -um experiments.response_oracle export
refresh_vectorai_receipt RESPONSE-ORACLE
python -um experiments.response_oracle verify
```

## RF. How did the application experiments diverge from the original mechanism?

Read [the historical scope](HISTORY-TRACE.md) and [the paths checked by hand](evidence/HISTORY-TRACE.md). Use a repository containing the original Git commits, including the first 26 application releases. A shallow checkout or source-only snapshot can read the tables but cannot verify that history. The scanner reads immutable Git blobs. It neither checks out old versions nor changes the worktree.

```sh
shasum -c HISTORY-TRACE-PLAN.sha256
shasum -c HISTORY-TRACE-CODE.sha256
shasum -c HISTORY-TRACE-RESULTS.sha256
python -m pytest -q tests/test_history_trace.py
python -m experiments.history_trace verify
```

## RG. How much does the direct comparison change the speed ratio?

Read [the direct service definition](SERVICE-TRACE.md) and [the results](evidence/SERVICE-TRACE.md). Replay all 10,000 paired article draws from the recorded service tables. The calculation reads no private input, does no model inference and holds the measured clocks fixed.

```sh
shasum -c SERVICE-TRACE-PLAN.sha256
shasum -c SERVICE-TRACE-CODE.sha256
shasum -c SERVICE-TRACE-SOURCES.sha256
shasum -c SERVICE-TRACE-RESULTS.sha256
python -m pytest -q tests/test_lineage.py tests/test_service_trace.py
python -m experiments.service_trace replay
```

## RH. Which part of the scientific summary comparison requires the solver?

Read [the placement plan](PAPER-TRACE.md), the [follow-up similarity test](PAPER-MEANING.md) and [the results](evidence/PAPER-TRACE.md). The numeric replay below requires no papers, text generations, model files or acceleration. Python and NumPy run the two reports. The tests also need pytest.

```sh
python -m pytest -q tests/test_paper_trace.py tests/test_paper_trace_report.py tests/test_paper_meaning.py
python -m experiments.paper_trace_report replay
python -m experiments.paper_meaning_report replay
```

For the more demanding reconstruction use the original LADDER and TRIANGLE inputs, the same word and graph placements, all original predictions, the 24 affected generations and the encoder at the revision in [the source record](experiments/fetch.py). The archived inputs and model files remain private. Commands assume the matching numerical environment, including CPU libraries. Verify the receipts and model separately.

```sh
shasum -c PAPER-MEANING-MODEL.sha256
python -m experiments.paper_trace_read verify
python -m experiments.paper_trace_grade verify
python -m experiments.paper_meaning_read export
python -m experiments.paper_meaning_read verify
python -m experiments.paper_trace_report verify
python -m experiments.paper_meaning_report verify
```

The two meaning passes correspond to the original and changed batch orders. Neither command replaces existing outputs. A different processor can change very small floating-point values. The saved-panel replay tolerates roundoff, while local reconstruction tests equality to the signed numerical files.

## RI. Can a larger grid change the conclusion on four novels?

Read [the plan](GRID-LIMIT.md), [the mathematical contract](GRID-LIMIT-BOUND.md) and [the resolution limits](evidence/GRID-LIMIT.md). Recompute the mass envelopes and results from the public numerical panel. The §RE results are required.

```sh
python -m pytest -q tests/test_grid_limit*.py
python -m experiments.grid_limit_tables replay
python -m experiments.grid_limit_report replay
python -m experiments.grid_limit_fixed replay
```

Complete reconstruction requires the original training and formula assets in the book study, the linked four-book response data of §RE and the same numerical environment. Compare the stored predictions against the original overlap and the fine-grid enclosures before opening answers.

```sh
python -m experiments.grid_limit_tables verify
python -m experiments.grid_limit_read verify
python -m experiments.grid_limit_grade verify
python -m experiments.grid_limit_report verify
python -m experiments.grid_limit_fixed verify
```

The public table replay rebuilds the envelope calculations from the frozen coefficients. Rebuilding the full private grid sweep is separate. A report-only replay checks counts, uncertainty calculations and overlap and does not repeat the field generator.

## RJ. What did the released passage decisions actually get right?

Read [the paired comparison plan](PAIR-RELEASE.md) and [the reversal on MuSiQue](evidence/PAIR-RELEASE.md). The public NPZ contains small integer score and agreement arrays only. Replay all 10,000 paired uncertainty draws without downloading either dataset.

```sh
python -m pytest -q tests/test_pair_release.py tests/test_pair_release_report.py
python -m experiments.pair_release_report replay
```

To reconstruct the joins, use the SHA-256 verified public inputs listed [here](results/pair_release_sources.csv), plus the [original local predictions](results/pair_release_local_inputs.csv) from the earlier HotpotQA, MuSiQue and TICKET runs. The source command fetches only missing data files, approximately 160 MB in total. The grade command reads prior model outputs and independently recomputes labels from source records. It never uses the label to choose a candidate permutation. It also checks the paid calls and the live sample against the offline table.

```sh
python -m experiments.pair_release_source fetch
python -m experiments.pair_release_source verify
python -m experiments.pair_release_grade verify
python -m experiments.pair_release_report verify
```

For the December 2Wiki alignment follow the [earlier study](evidence/TWOWIKI.md). Its paired decision table is an input to this replay. Timings refer to the original local port and its competitors, never to the authors' saved predictions.

## RK. Does the early decision help a strong final reader?

[Historical rules](TICKET.md) · [Replacement study](PAIR-FALLBACK.md) · [Post hoc comparison of all 50 choices](PAIR-FALLBACK-SCOPE.md) · [Results and break-even point](evidence/PAIR-FALLBACK.md)

From the committed integer outcomes, proposed ranks, routes and exact change points, recompute the direct continuum, both sets of 10,000 paired draws and all fixed-mixture witnesses. This requires NumPy. The tests additionally use SciPy to verify the cost envelope independently.

```sh
python -m pytest -q tests/test_pair_fallback*.py
python -m experiments.pair_fallback_report replay
python -m experiments.pair_fallback_scope replay
```

To verify the earlier parts, retain the original [TICKET](TICKET.md) model, the four [proposal score files](results/pair_release_proposals.csv) and the evidence inputs from RJ. The first step permits only the four proposal files under the temporary and results roots before sealing decisions. The second verifies [all original routes](results/pair_release_routes.csv) and attaches reference scores. Neither step runs the published final model.

```sh
python -m experiments.pair_fallback_read verify
python -m experiments.pair_fallback_grade verify
python -m experiments.pair_fallback_report verify
python -m experiments.pair_fallback_scope verify
shasum -c PAIR-FALLBACK*.sha256
```

The replay counts a delegated question once. Replicating timings is a different experiment and requires complete live systems.

## RL. Does nonlinear passage retrieval need a generated field?

[Transfer](BOOK-ROOTS.md) · [Grading](BOOK-ROOTS-GRADE.md) · [Grid bound](BOOK-ROOTS-GRIDS.md) · [Direct shortlist](BOOK-ROOTS-DIRECT.md) · [Independent check](BOOK-ROOTS-CHECK.md) · [Findings](evidence/BOOK-ROOTS.md)

From the committed anonymous outcomes, verify all denominators, both placement schedules, source counts, paired title resampling, oracle ceilings and the decomposition of the ranking. The neighboring [bookfield](../bookfield/README.md) directory supplies the pinned source code and model parameters. No book downloads are needed at this step.

```sh
python -m pytest -q tests/test_book_roots*.py
python -m experiments.book_roots_report replay
python -m experiments.book_roots_stages report replay
python -m experiments.book_roots_overlap replay
shasum -c BOOK-ROOTS-*.sha256
```

For the underlying calculation use the [MiniLM weights](results/book_roots_encoder.csv), all original [book inputs](results/novel_controls_inputs.csv) and earlier private ranking files. Run the writer in the original bookfield environment with two Torch threads. Use one numerical thread throughout these procedures unless the code overrides it. Use a separate output location for new receipts. Rebuilding real-valued embeddings across different BLAS libraries can alter the last bits. Preserve and investigate differences before scoring. The writer compares each complete vector against the first run. An extra check changes the block shape for nearest neighbors. On this host the latter disagreed only for one **exact tie** for a 64-paragraph group in book 33. The following commands preserve the original choice, check the tie by integer products and evaluate the alternate edge separately.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
p=../bookfield/.venv/bin/python
"$p" -m experiments.book_roots_write export
"$p" -m experiments.book_roots_tie verify
"$p" -m experiments.book_roots_tie merge
"$p" -m experiments.book_roots_tie check
"$p" -m experiments.book_roots_write verify
"$p" -m experiments.book_roots_write merge verify
for stage in raw model direct check; do
    for act in export verify; do
        case "$stage" in
            raw|model) python -m experiments.book_roots_read "$stage" "$act" ;;
            direct|check) python -m "experiments.book_roots_$stage" "$act" ;;
        esac
    done
done
python -m experiments.book_roots_read merge verify
python -m experiments.book_roots_direct merge verify
python -m experiments.book_roots_grade verify
python -m experiments.book_roots_stages panels verify
```

The last checks require the original private receipt times and file hashes. An independent run has new times. In a separate copy use `export` for each merge, then reseal that stage's files against the paths in its manifest before the next stage. Compare logical hashes and arrays before interpreting new times. Do not mix the alternate link into primary predictions or reuse a grade after changing predictions.

## RM. How many negations can a sentence gradient recover?

[Outcome](evidence/LANTANA.md) · [Evaluation contract](LANTANA-GRADE.md) · [Threshold proof](LANTANA-LIMIT.md). From a clean copy of the committed evidence, the following recomputes the original comparisons and all 60 post hoc optima without the original readings.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
shasum -c LANTANA-*.sha256
python -m pytest -q tests/test_lantana*.py
python -um experiments.lantana_grade replay
python -um experiments.lantana_limit replay
```

Full generation requires the private intermediate scores from QP, the historical panels and the grouped reader. Use QP's library environment. Generate in a separate reproduction copy with clean output locations. Preserve the plan, code and development pins. The read verification repeats every forward pass. Machine-specific timing fields must be refreshed locally before a downstream verification.

```sh
python -um experiments.lantana_read test export
refresh_vectorai_receipt LANTANA-TEST-READ
python -um experiments.lantana_read test verify
python -um experiments.lantana_field test export
refresh_vectorai_receipt LANTANA-TEST-FIELD
python -um experiments.lantana_field test verify
python -um experiments.lantana_fit test export
refresh_vectorai_receipt LANTANA-TEST-VOTES
python -um experiments.lantana_fit test verify
python -um experiments.lantana_grade export
refresh_vectorai_receipt LANTANA-GRADED
python -um experiments.lantana_grade verify
python -um experiments.lantana_limit export
refresh_vectorai_receipt LANTANA-LIMIT-RESULTS
python -um experiments.lantana_limit verify
```

## RN. Does restoring the original attention operation rescue retrieval?

[Result](evidence/RESPONSE-FULL.md) · [Uncompressed reference](RESPONSE-FULL-RUN.md) · [Crossed conditions](RESPONSE-FULL-CROSS.md). Recompute the public tables and intervals from the archived anonymous outcomes in an unchanged copy.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
shasum -c RESPONSE-FULL*.sha256
python -m pytest -q tests/test_response_{full,full_score,cross}.py
python -um experiments.response_full_report replay
```

Full generation uses the same book, projection and query caches as RE. Work in a separate reproduction copy. Keep the hardware pilot and the timing metadata of a new run separate. To repeat the optional pilot before making new receipts use `experiments.response_full_speed pilot` and `repeat` and refresh `RESPONSE-FULL-CODE`. An export calculates each missing head twice with different batch sizes and normalization orders. Verification reloads the completed heads and checks their content and log masses. The display verification repeats the entire comparison with the second set of outputs.

```sh
python -um experiments.response_full_run export
refresh_vectorai_receipt RESPONSE-FULL-TEACHER
python -um experiments.response_full_run verify
python -um experiments.response_full_display export
refresh_vectorai_receipt RESPONSE-FULL-DISPLAY
python -um experiments.response_full_display verify
refresh_vectorai_receipt RESPONSE-FULL-DISPLAY-AGAIN
python -um experiments.response_full_grade export
refresh_vectorai_receipt RESPONSE-FULL-GRADED
python -um experiments.response_full_grade verify
python -um experiments.response_full_report export
refresh_vectorai_receipt RESPONSE-FULL-RESULTS
python -um experiments.response_full_report verify
```

## RO. What did positions buy after independent reranking?

[All results](evidence/GUTEN-CONTROLS.md) · [Prior plan](GUTEN-CONTROLS.md). Use the two verified source data files and the original ranks from QY. The published tensors suffice for regrading. There is no model requirement for grading.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
shasum -c GUTEN-CONTROLS*.sha256
python -m pytest -q tests/test_guten_control{_read,s}.py
python -um experiments.guten_control_grade verify
```

For an independent run in a separate reproduction copy first generate the sealed QZ choices and the historical neural observations. The first command processes unscored plans only, writing a fresh record for each method and book. Export reopens completed observations after an interruption. Verification rereads all records, checks their hashes and recalculates ranks. It does not repeat the four alternative neural passes. The original arm must also agree with the historical ranks. Keep raw source text and measurements in private caches. Replace stage-specific prices only in this reproduction copy.

```sh
python -um experiments.guten_control_read export
python -um experiments.guten_control_read verify
refresh_vectorai_receipt GUTEN-CONTROLS-READ
python -um experiments.guten_control_grade export
python -um experiments.guten_control_grade verify
refresh_vectorai_receipt GUTEN-CONTROLS-GRADE
```

## RP. How much does the adaptive service depend on the equilibrium reader?

[Result](evidence/SWITCH.md) · [Intervention](SWITCH.md). Replay needs only the public summaries from CASHEW and SWITCH. Check the original article counts and competitor frontier and all six new deliveries. The replay file has article-draw totals. It cannot regenerate individual text or predictions.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
shasum -c SWITCH*.sha256
python -m pytest -q tests/test_switch.py
python -um experiments.switch_grade replay
```

Run the following only in a reproduction copy with newly generated CASHEW and PECAN inputs and private SUMAC weights, no SWITCH caches or pre-existing result files. Refresh only that copy's receipts after saving each stage. The first call uses the original calibration inputs. The 12 service executions load general assets, start from raw strings, alternate order and verify identical private traces. The separate audit buys only missing calls required for resampling. Use an otherwise idle device and retain both clocks. Calibration, audit and grading expenses are separate from the identical service boundary across the three policies.

```sh
python -um experiments.switch_fit export
refresh_vectorai_receipt SWITCH-FIT
python -um experiments.switch_fit verify
for stage in service audit
do
  for pass in 1 2
  do
    for slot in 0 1 2 3 4 5
    do
      python -um experiments.switch_live "$stage" "$pass" "$slot"
    done
  done
  if test "$stage" = service
  then refresh_vectorai_receipt SWITCH-SERVED
  else refresh_vectorai_receipt SWITCH-AUDITED
  fi
done
python -um experiments.switch_grade export
refresh_vectorai_receipt SWITCH-RESULTS
python -um experiments.switch_grade verify
python -um experiments.switch_grade replay
```

## RQ. Which negation groups belong in published consistency scores?

[Corrected comparison](evidence/CONDA-SPLITS.md) · [File weighting](CONDA-SPLITS-LIMIT.md) · [Original membership](CONDA-FOUR.md). With the public numerical archives through RM, verify the local and redefined scores and all paired draws. The second verification reselects competitors for five complete-group comparisons and uses no private model predictions.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
shasum -c CONDA-*.sha256
python -m pytest -q tests/test_conda_split.py tests/test_conda_four.py
python -um experiments.conda_split_grade report verify
python -um experiments.conda_four_grade report verify
```

To regenerate the panels, reproduce all earlier vote archives, including test, development and supplied-source inputs from the LANTANA workflow. Use a separate reproduction copy and remove only its generated CONDA outputs before exporting. Fetch requires the existing original test file. It downloads the five public files at the revision and hashes recorded in the source verifier. Export and verify compare the complete test file against each split. The restoration of individual votes stays local.

```sh
python -um experiments.conda_split_source fetch
python -um experiments.conda_split_source verify
python -um experiments.conda_split_grade inputs export
python -um experiments.conda_split_grade inputs verify
refresh_vectorai_receipt CONDA-SPLITS-MAPPED
python -um experiments.conda_split_grade report export
refresh_vectorai_receipt CONDA-SPLITS-SCORED
python -um experiments.conda_split_grade report verify
python -um experiments.conda_four_grade measure export
python -um experiments.conda_four_grade measure verify
refresh_vectorai_receipt CONDA-FOUR-PANELS
python -um experiments.conda_four_grade report export
refresh_vectorai_receipt CONDA-FOUR-RESULTS
python -um experiments.conda_four_grade report verify
```

## RR. What did the changed bids and proposed answers each contribute?

[Results](evidence/SWITCH-PATHS.md) · [Requirements](SWITCH-PATHS.md). The public replay loads the numerical results from CASHEW and RP. It verifies all four original outcomes and splits each difference in both orders of substitution.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
shasum -c SWITCH-PATHS*.sha256
python -m pytest -q tests/test_switch_paths.py
python -um experiments.switch_paths grade replay
```

In a fresh reproduction copy after RP, use the actual six private delivery and audit trajectories. The first pair of commands verifies coverage with a C++ priority queue before reading the outcomes. Each later step keeps all original caps and compares the six actual combinations against the earlier results.

```sh
python -um experiments.switch_paths cover export
refresh_vectorai_receipt SWITCH-PATHS-COVER
python -um experiments.switch_paths cover verify
python -um experiments.switch_paths grade export
refresh_vectorai_receipt SWITCH-PATHS-RESULTS
python -um experiments.switch_paths grade verify
python -um experiments.switch_paths grade replay
```

## RS. Would another stopping point rescue the same adaptive schedule?

[Question](SWITCH-LIMIT.md) · [Proof](THEORY.md#1067-can-a-different-stopping-point-rescue-the-same-adaptive-queue). Use the numerical public records from CASHEW, SUNDEW, RP and RR. Public replay checks the original endpoints, rebuilds every common quota from runs of the six failure indicators, and verifies both optimistic limits on longer trajectories and the separate individual-label calculation.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
shasum -c SWITCH-LIMIT*.sha256
python -m pytest -q tests/test_switch_limit.py
python -um experiments.switch_limit report verify
```

For the full check reproduce RR first, keeping all private service and audit records. In a reproduction copy in which only the new numerical outputs are absent, recompute the prefixes twice with different batch sizes. The repeated-priority calculation is checked against the earlier full-queue results on every draw and an independent serial order at every prefix on four prespecified draws.

```sh
python -um experiments.switch_limit measure export
refresh_vectorai_receipt SWITCH-LIMIT-RUNS
python -um experiments.switch_limit measure verify
python -um experiments.switch_limit report export
refresh_vectorai_receipt SWITCH-LIMIT-RESULTS
python -um experiments.switch_limit report verify
```

## RT. Did the selector ever receive the answers needed for the hard cases?

[Bound and observations](evidence/SWITCH-SUPPORT.md) · [Correction to validation](SWITCH-SUPPORT-REPLAY.md). The public checks require only the published numerical summaries through RS. The final calculation compares potential F1 on late locator cases after adding other purchased passages from the first complete service. It verifies both complete repetitions for every arm.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
shasum -c SWITCH-SUPPORT*.sha256
python -m pytest -q tests/test_switch_support.py
python -um experiments.switch_support report verify
python - <<'PY'
import numpy as np
x = np.load("results/switch_support_articles.npz")
w = np.load("results/switch_limit_runs.npz")["weights"].astype(float)
n = x["count"][:, 2:].sum(1)
assert (n > 0).sum() == 17 and n.sum() == 27 and ((w @ n) > 0).all()
for m in ("solve", "step", "direct", "union"):
    for u in ("same", "new", "all", "locator"):
        assert np.array_equal(x[m+"_"+u+"_1"], x[m+"_"+u+"_2"])
    assert np.array_equal(x[m+"_purchased_0"], x[m+"_same_1"])
    assert np.array_equal(x[m+"_new_1"], x[m+"_all_1"])
num = (x["union_locator_1"] - x["union_purchased_0"])[:, 2:, 0].sum(1)
gain = 100 * (w @ num) / (w @ n)
print(gain[0], np.percentile(gain[1:], [2.5, 97.5]))
PY
```

For the underlying replay use the original private MACADAMIA-TIME and RP deliveries, including both all-eight runs, in a reproduction copy with fresh RT outputs. The independent raw capture uses the question order and the actual final intervals. Only paid checks from each original delivery are eligible. No additional bootstrap call is offered to the selector.

```sh
python -um experiments.switch_support measure export
refresh_vectorai_receipt SWITCH-SUPPORT-ARTICLES
python -um experiments.switch_support measure verify
python -um experiments.switch_support report export
refresh_vectorai_receipt SWITCH-SUPPORT-RESULTS
python -um experiments.switch_support report verify
```

## RU. Which paid checks missed the right passage?

[Diagnostic](evidence/SWITCH-ACCESS.md). Public replay uses the article totals and stage counts from the two independent deliveries. The last check requires exact agreement of the two runs, including the value of the one added call and the priority cutoffs.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
shasum -c SWITCH-ACCESS*.sha256
python -m pytest -q tests/test_switch_access.py
python -um experiments.switch_access report verify
python - <<'PY'
import numpy as np
x = np.load("results/switch_access_articles.npz")
for mode in ("solve","step","direct"):
    for test in ("stages","coverage","choice","upper"):
        prefix = mode+"_"+test+"_"
        assert np.array_equal(x[prefix+"1"],x[prefix+"2"])
PY
```

To recapture the observations in a reproduction copy with fresh RU outputs, use the same private deliveries as RT. Keep the trial order and both all-eight runs. Evaluator labels are required.

```sh
python -um experiments.switch_access measure export
refresh_vectorai_receipt SWITCH-ACCESS-ARTICLES
python -um experiments.switch_access measure verify
python -um experiments.switch_access report export
refresh_vectorai_receipt SWITCH-ACCESS-RESULTS
python -um experiments.switch_access report verify
```

## RV. Do the original and compact operations respond to edits that change an answer?

[Definition](SCOPE-PAIR.md) · [Calculations](SCOPE-PAIR-READ.md) · [Scoring](SCOPE-PAIR-GRADE.md) · [Findings](evidence/SCOPE-PAIR.md). The article totals and endpoint events suffice for replay. The numerical replay requires NumPy. The full tests include the restricted writer selection against RAYS and use the fitting environment.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
shasum -c SCOPE-PAIR*.sha256
python -m pytest -q tests/test_scope_pair*.py
python -um experiments.scope_pair_grade report replay
```

For the raw calculation use a reproduction copy with fresh RV outputs, the test file from LILAC, the original [frozen encoder](results/scope_pair_encoder.csv) and the separate glass and wild calibration projections from RAYS. Restore the numerical lookup tables from the earlier four-book study. Use the encoder interpreter only for projection. The fitting, evaluation and grading code runs from `zoom`. Every head is stored locally with its fingerprint. Reopening a completed head checks the stored record. The two full calculations and both compact batches are performed inside each first head run. To generate them again, start from a separate clean run. Keep every observed clock and refresh its receipt, even on a different machine.

```sh
python -um experiments.scope_pair_inputs export
python -um experiments.scope_pair_inputs verify
refresh_vectorai_receipt SCOPE-PAIR-TEXTS
p=../bookfield/.venv/bin/python
"$p" -B experiments/scope_pair_encode.py export
"$p" -B experiments/scope_pair_encode.py verify
refresh_vectorai_receipt SCOPE-PAIR-ENCODED
python -um experiments.scope_pair_fit export
python -um experiments.scope_pair_fit verify
refresh_vectorai_receipt SCOPE-PAIR-WRITTEN
python -um experiments.scope_pair_read export
python -um experiments.scope_pair_read verify
refresh_vectorai_receipt SCOPE-PAIR-OBSERVED
python -um experiments.scope_pair_grade measure export
python -um experiments.scope_pair_grade measure verify
refresh_vectorai_receipt SCOPE-PAIR-PANELS
python -um experiments.scope_pair_grade report export
refresh_vectorai_receipt SCOPE-PAIR-RESULTS
python -um experiments.scope_pair_grade report verify
python -um experiments.scope_pair_grade report replay
```

## What counts as a replication?

An identical frozen score replay should have the same winners, costs and counts. A freshly computed neural run should be checked against the parity tables and changes near ties reported separately. Use the paired resampling unit in each protocol. Comparing wall-clock figures obtained on different days, with different inputs, or under different background loads does not justify a speed ratio. A checksum that verifies a saved table establishes integrity of that table only. Certification of a numerical score does not certify the underlying words or the interpretation of a source.
