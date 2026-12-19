# Replay the Gate 1 research

## Read a record before rebuilding anything

Download [reader-kit.zip](reader-kit.zip) from this branch. The [examples](DEMO.md) run in a new directory with Python and NumPy alone. The manifest checks each enclosed public asset and demonstration packet. The kit includes a six-way counterexample and the paid repair. A prediction in the kit is a guess. Correctness is evaluated separately with the source. The larger public QA network and test corpora are excluded.

For open questions try [pier-kit.zip](pier-kit.zip) with [these instructions](PIER-DEMO.md). This second kit uses the public QA model, ten packets, a shared calibration and a free-form question. The [example](PIER.md) reports exactly what changed.

## Literal words

Download the [cased archive](surface-kit.zip) and follow [the examples](SURFACE-DEMO.md) for a standalone read. To rebuild both ferry experiments, first verify or fetch the original inputs and the additional public weights and data. This replays the development calibration, with no textbook or film evaluation. The launcher writes to a new directory.

```sh
bash gate1-research/replay.sh qa-inputs --fetch
bash gate1-research/replay.sh surface-inputs --fetch
bash gate1-research/replay.sh surface
```

[The case study](surface.md) reports limitations and costs. The kit rehearsal used already verified public model files. Live downloads were not tested.

## Environment

The working research baseline is [5635d3a](https://github.com/arjmandi/vectorai/tree/5635d3a82f9884e3e1d0cd82e4748966badc9842). The research branch preserves the checkpoint's `gate1/` code and reference outputs. Use a full clone with that commit and the `bookfield` and `zoom` symlinks. Run the following in the repository root. Runs used Python 3.13 on an Apple M1 Pro. MLX is used by some earlier fits. Use the [pinned packages](../gate1/requirements.txt) on a compatible machine. Set `VECTORAI_BASE` to an independent checkout of the baseline with its own inputs if needed.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r gate1/requirements.txt
bash gate1-research/replay.sh test
```

[The launcher](replay.sh) checks the source tree against the checkpoint. Each new fit run copies the research code to a fresh `gate1-research/tmp/replay.*` directory and prints the path. Measurements and intermediate states go there. The small test and local packet audits do not refit. Use a prepared research environment if one already exists. The script prefers `zoom/.venv/bin` when present. Floating point kernels and dependency revisions can affect rounded results. Receipt files include timings and hashes and can differ across legitimate replays.

## Open-question study from a clean clone

This path only needs seven public files, together 140,386,874 bytes in this run. [qa_inputs.py](qa_inputs.py) pins file hashes, the deepset model revision, a matching tokenizer revision and three MRQA v2 development inputs. Check the original [model card](https://huggingface.co/deepset/minilm-uncased-squad2) and [data terms](https://github.com/mrqa/MRQA-Shared-Task-2019) before reuse. The input command with no flag only checks the local files. The fetch option downloads missing ones to ignored input directories. It refuses to overwrite a file that fails validation.

```sh
bash gate1-research/replay.sh qa-inputs --fetch
bash gate1-research/replay.sh qa-dev
```

The development replay verifies inputs, rebuilds the split, calibrates the shared readout and quantizer, reruns the earlier failures, trains the final controls, performs the numerical audit, runs the three deployment examples and freezes its own receipts. It then encodes the two versions of the original ferry office passage, scores the eight questions and builds and checks the standalone kit. For a full fresh replay including all four panels use `bash gate1-research/replay.sh qa`. Allow many CPU hours and free space for the 201 MB training-state matrix, public model copies, packets and scored records. The submitted panels use the [frozen plan](qa-registered.md). Their [receipt](qa-lock.json) predates the held run. It pins the exact scoring scripts, training receipts and input split. Modifying one requires a new run.

To resume a run interrupted **after** its freeze, set `OUT` to the absolute path that the launcher printed. From the repository root, for example, the following verifies completed records and continues the 2,048-byte textbook panel. Change the scope to `transfer` for film or the cap to `1280` for the lower rate.

```sh
export PYTHONPATH="$OUT:$PWD/gate1"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd gate1
python "$OUT/qa_run.py" test --cap 2048
python "$OUT/qa_report.py" test 2048
```

The regular reporter verifies each local packet's exact paid size and digest. For a complete published panel without local packets use the same reporter with `--archived` on a copy of the scored research directory. This only reaggregates the JSON evidence. The reporter rejects an incomplete panel. Temporary raw arrays, full model files and source corpora are excluded from Git.

## Earlier studies and their caches

These paths build on the [checkpoint preparation and replay](../gate1/REPLAY.md). A new clone lacks the ignored temporary assets. Use a dedicated prepared baseline containing the story archive, MiniLM, projection, shared machine heads, saved inputs and matching record histories. The clean preparation procedure upstream uses its own scratch workspace. Point the launcher at the prepared tree with the same relative paths. Some experiments need the original calibrated assets and packet hashes. A new fit that differs from a frozen hash is a new experiment.

| Command argument after `bash gate1-research/replay.sh` | Inputs and work |
|---|---|
| `quick` | Restore the previous exception trial at source 16, fit the new factor pilot and public product bank. Requires the innovation and phase caches. |
| `scenes` | Includes quick, then the disjoint scene, margin, certificate, coding and projected dynamics studies. |
| `roles` | Frozen story representations, contextual corrections, entropy model, ownership and interleaved chains. |
| `window` | Story archive and MiniLM for joint encoding, fitting, the held mixed-story panels, discordance and location repair. |
| `books` | Requires the earlier full-book fits, public readout, lexical states and history files. The [book driver](books.sh) copies mutable results into the new run before completing the two outstanding Oz variants and both audits. |
| `kv` | Four frozen novel inputs, calibration queries, teacher metadata and prior attention response packet controls. |
| `prose` | Includes books. Also needs the 44 volume inputs, RACE and NewsQA caches. |
| `all` | Runs the test suite, all studies, open QA, the kit build and the local packet audit. Requires the union of input caches. |
| `verify` | Rechecks existing local packets and the rational certificate, then writes the inventory and [verification receipt](verification.json). Requires the original run directory's ignored caches. |

[packet-hashes.json](packet-hashes.json) records original hashes where available. Of the 8,267 pre-panel records in the local audit, 12 older attention comparisons lacked contemporaneous packet hashes. They received structural and in-process decode checks. The fresh QA panel files carry their own per-method hashes. Nothing in the records authenticates a remote publisher or guarantees the truth of an answer.
