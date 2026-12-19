# Reproduce the first representation tests

The measured environment used Apple silicon, Python 3.13, MLX for fitting, PyTorch for the frozen contextual encoder and NumPy and SciPy for reference computations. The [package versions](requirements.txt) describe the run. A different GPU kernel, order of operations or library version can change a rounded fit. Treat hashes as checks on particular files. Do not expect independently measured runtimes or their containing JSON files to have the same hashes.

## Keep the reference results

Start in `gate1/` with a Python environment containing the dependencies. `fresh.py` creates a new directory under the ignored `tmp/replays/`, copies source and specifications, and links the sibling source and input directories. It excludes the published results, saved model manifests, prior temporary files and original checksums. Missing public inputs can be materialized in the sibling caches. Use a checkout that preserves the root `zoom` and `bookfield` symbolic links into `archive/`. The original checks and data loaders depend on those paths.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests
ruff check . --exclude tmp
for f in *.sha256; do shasum -c "$f" || exit 1; done
experiment=$(python fresh.py)
cd "$experiment"
```

The frozen manifests describe the sequence of experiments, including early designs that were abandoned. The initial raw materials are downloaded over HTTPS if absent. `prepare.py` checks the encoder, public story archive, novel text sources and calibration projections. The optional `--stories-only` flag avoids the four novel projections for story-only experiments. The data and large scratch arrays are excluded from Git. Allow several GB of temporary space and several hours for the complete run. The whole-book high-accuracy checks can take considerably longer than training one model.

## Controlled statements and conditional generation

This path can run without the whole-book inputs. The first grant of information to the writer is a continuous embedding array, a ceiling and the purpose.

```sh
python prepare.py --stories-only
python hidden.py --basis pca
python hidden.py --basis semantic --freeze --project train
python hidden.py --project test
python -m machine.data
python -m machine.tree_fit
python -m machine.word_fit
python -m machine.learner --flags 0 15 1 2 4 8 14 13 11 7 3 12 5 10 6 9
python -m machine.selection dev
python -m machine.selection seal
shasum -a 256 results/machine-{selection.json,choices.csv} > MACHINE-CHOICES.sha256
python -m machine.held
python -m machine.summary
python -m machine.ablate
python -m machine.validation numerical
python -m machine.validation benchmark
python -m machine.validation report
python -m machine.attribution
mkdir -p output
python portable.py output/Vectorai-Writer.zip
```

The development step can be split using `--codes`. The held evaluator verifies the choice receipt before enumerating outcomes. Rerunning the learner checks finished fits. Removing only model files while leaving their manifests is not a clean replay. Create a fresh run for a changed study.

To exercise the one-record interface after generating public weights, take a development trajectory. The reader needs the shared weights and the selected record only. Its words are experimental predictions, unsafe to treat as quotes. The sentence reader works on the restricted English grammar in this experiment.

```sh
python -m machine.cli profiles semantic_zoom
python -m machine.cli write --embeddings tmp/machine/inputs/dev-000.npy \
    --use semantic_zoom --family ode --cap 253 --out tmp/example.full --first tmp/example.first
python -m machine.cli read tmp/example.first --predictions tmp/first.txt
python -m machine.cli read tmp/example.full --predictions tmp/complete.txt --states tmp/solution.npy
```

## Original two-panel test

Use the hidden-state steps above, then finish the novel inputs and train the fixed baselines.

```sh
python prepare.py
python novels.py
python novels.py --test-only
python verify_teacher.py
python fit.py dictionaries
python fit.py static
python fit.py flow
python fit.py direct
python evaluate.py numerical
python evaluate.py attention
python evaluate.py semantic
python grade.py
python bounds.py
```

The original experiment evaluated the primary budgets before the secondary budgets. `fit.py` also accepts `--subset primary` and `--subset secondary`. The full pipeline above produces the complete set of rates. [Primary decision](REPORT.md)

## Coupling, capacity allocation and matched counterfactuals

```sh
python coupled_fit.py
python coupled_score.py --report
python partition_fit.py
python partition_fit.py --fit
python partition_local_fit.py
python partition_run.py
python pairs.py
python pairs_fit.py classic
python pairs_fit.py networks
python modulation_train.py --kinds static dynamic
python modulation_fit.py
python modulation_score.py
python pairs_score.py --report
python modulation_score.py --tasks --report
```

Use `partition_run.py` to preload the ZIP filename codec for the isolated process. [Explanation](PARTITION-RESULTS.md)

## Repeated structures and local corrections

These exploratory studies use the trained statement readouts. Keep the two versions of each collection separate when encoding. [Capacity](CAPACITY-RESULTS.md) · [Exceptions](EXCEPTION-RESULTS.md) · [Precision checks](INTERACTIONS.md)

```sh
python phase_data.py
python phase_fit.py
python phase_score.py --report
python phase_report.py
python innovation_data.py
python innovation_run.py
python innovation_score.py --report
python innovation_report.py
python interaction_gap.py
python interaction_precision.py
```

## Natural language and alternative dynamics

The four smaller public books in `bookfield/data` supply passage-context states. The encoder command writes the public training and held trajectories in its local cache. If a verified cache already exists, that command is unnecessary. The first four commands after the encoder concern the older attention-response target. The remaining ones work on contextual trajectories over positions.

```sh
(cd ../bookfield && python -m src.encoder)
python directions.py
python alternate.py
python moments_fit.py --kinds kv6 half_curve curve closure
python moments_score.py --report
python lexical_data.py --freeze
python lexical_train.py --kinds static dynamic
python lexical_fit.py --kinds flow sine tanh
python lexical_fit.py --kinds static dynamic
python lexical_static.py
python lexical_score.py --audit
python shadows.py
python recalibrate.py
python position.py
```

## Whole-population evolving attention

**Paused.** The [controlled results](NONLOCAL-RESULTS.md) cover the first 14 comparisons. The commands below describe the intended full run, including unfinished whole-book fits and numerical checks. The four remaining comparisons have no final verdict.

The previous tests supply controls, trajectories and the common decoder. An optional fit on a small training window using `particles_pilot.py` was used for the initial implementation check.

```sh
python particles_data.py
python frame_fit.py train
python frame_fit.py controls
python frame_fit.py networks
python particles_fit.py --kinds direct evolving scheduled frozen
python particles_score.py --report
python frame_score.py --report
```

Full reference evaluation uses the same fixed records. The additional integrations verify numerical fidelity of the reported reconstructions. They do not train or rank solvers.
