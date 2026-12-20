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

This path also rebuilds [the selective test](selective.md), [group tests](pool.md), the [DROP inventory](drop-split.json) and [development diagnostics](drop-development.md). It verifies the public tokenizer on two seen cases, reruns the angular and pooled experiments and tests the exchangeable model on development. The two teacher-side score caches are local to the new working directory and never enter the isolated reader. [The case study](surface.md) reports limitations and costs. The kit rehearsal used already verified public model files. Live downloads were not tested.

## Paired dates

Run the [registered transposition study](counter-registered.md) on the same Apple Silicon setup as the natural relations experiment. The [restorer](counter_restore.py) first checks the three published bundles and creates a fresh working directory with the two locks. This uses exactly the published public calibrations. The [source inventory](counter-data.md) identifies the additional MRQA short-answer development file. From the repository root use the following commands. Add `--fetch` to the input check to fetch missing inputs. Local verification has been tested. A live download has not been tested.

```sh
bash gate1-research/replay.sh counter-inputs
bash gate1-research/replay.sh counter-dev
```

The development replay checks the frozen protocol, repeats the same-observation pilot and forward audit, checks the expanded first-choice comparison and applies the complete writer to development pair zero only. The new directory is printed at launch. With that path in `OUT`, from the baseline `gate1` directory and the research Python environment, run `python ../gate1-research/counter_restore.py --audit "$OUT"` once the original development receipts are available. Run `counter` instead of `counter-dev` to include both reserved panels in a fresh directory. Nothing is written into an existing score directory. The corresponding `counter_report.py` accepts `768` or `896` and audits all packets by default. The `--archived` flag reaggregates existing JSON receipts without file checks on the omitted binary packets.

From a counter development replay with `OUT` and `PYTHONPATH` set as above, the following reproduce the separate negation and all-depth checks. They use first choices, without the QA head. The position-specific comparison can take several minutes. Only the original seven development pairs are read.

```sh
python "$OUT/polarity_probe.py"
python "$OUT/polarity_fit.py"
python "$OUT/polarity_grade.py"
python "$OUT/reach_pilot.py"
python "$OUT/reach_local.py"
python "$OUT/reach_sweep.py"
python "$OUT/reach_complete.py"
```

To reproduce the [integer all-depth check](int-proof.md) from the public kits, use `bash gate1-research/replay.sh proof`. It regenerates and checks the development packets and tests the witness against the newly decoded coefficients. [The independent run](int-restored.json) includes a per-packet comparison.

## Swapped left words and adverbs

The [scope pilot](scope-pilot.md) requires the same cased public bundles and [one additional MRQA file](scope-data.md) at `zoom/tmp/TriviaQA-web.jsonl.gz`. The loader checks its digest. Use a fresh directory from `counter_restore.py` as above. These commands create only the split, overlap audit and development comparisons. The stage script consumes checksummed binary packets written by the preceding command.

```sh
python "$OUT/scope_inventory.py"
python "$OUT/scope_census.py"
python "$OUT/scope_sources.py"
python "$OUT/scope_audit.py"
python "$OUT/scope_pilot.py"
python "$OUT/scope_stage.py"
python "$OUT/scope_signal.py"
```

Use the following for the [registered comparison](scope-registered.md). The first command checks the cased weights and TriviaQA input. With `--fetch` it can retrieve missing files. The second restores the shared calibration from the three kits, verifies the frozen protocol and replays just source zero at both caps in a fresh directory. The first script checks source hashes locally. Fetching the new input over the network has not been tested.

```sh
bash gate1-research/replay.sh scope-inputs
bash gate1-research/replay.sh scope-dev
```

With the printed path in `OUT`, from the prepared baseline `gate1` directory use `python ../gate1-research/scope_restore.py --audit "$OUT" --cap 448` to compare a replay with the local original development packets. Use 512 for the other rate. The original binary packets live only in the local research cache. Use `scope` instead of `scope-dev` to include all reserved sources. One cap takes several hours. For a completed published cap, run the corresponding `scope_report.py 448 --archived` on a copy of the scored research directory to reaggregate without omitted packets. The archived path cannot verify the omitted binary data.

The [candidate census](cone.md) compares the earlier sign measurements on the development dates and swapped adverbs. In a directory with `counter_packets.py` and the preceding scope pilot already run, use the following. They are post hoc diagnostics. The census radii use grading information, so they cannot be used to select a deployable method.

```sh
python "$OUT/cone_census.py"
python "$OUT/region_ceiling.py"
python "$OUT/region_probe.py"
```

## Contextual measurements on the development denials

The [checked inverse](front.md), [path constraint](string.md) and [64-bit experiment](sketch.md) use the same calibration and the same five previously inspected sources. From a new scope development replay with `OUT` set to the printed directory, the original baseline `gate1` working directory and `PYTHONPATH="$OUT:$BASE/gate1"`, use the following. They recompute the already published observations before the isolated reads. The contextual derivative experiment differentiates through the frozen encoder at every field evaluation. It can take tens of minutes.

```sh
python "$OUT/front_records.py"
python "$OUT/front_screen.py"
python "$OUT/front_trace.py"
python "$OUT/string_screen.py" --pilot
python "$OUT/string_screen.py"
python "$OUT/sketch_probe.py"
python "$OUT/sketch_clash.py"
python "$OUT/sketch_check.py"
python "$OUT/sketch_build.py"
python "$OUT/sketch_axes.py"
python "$OUT/sketch_axes_report.py"
python "$OUT/contrast_ceiling.py"
python "$OUT/sketch_run.py"
python "$OUT/sketch_report.py"
python "$OUT/sketch_compare.py"
python "$OUT/contrast_pilot.py"
python "$OUT/contrast_teacher.py"
python "$OUT/state_teacher.py"
python "$OUT/state_reference.py"
python "$OUT/contrast_build.py"
python "$OUT/contrast_run.py"
python "$OUT/contrast_report.py"
python "$OUT/contrast_crossing.py"
python "$OUT/wide_audit.py"
python "$OUT/wide_report.py"
python "$OUT/sign_price.py"
python "$OUT/sign_law.py"
python "$OUT/sign_estimates.py"
python "$OUT/sign_pilot.py"
python "$OUT/state_run.py"
python "$OUT/state_report.py"
python "$OUT/state_account.py"
python "$OUT/sign_build.py"
python "$OUT/sign_dry.py"
python "$OUT/sign_run.py"
python "$OUT/sign_report.py"
python "$OUT/sign_forecast.py"
python "$OUT/sign_refresh_report.py"
python "$OUT/refresh_fit.py" --pilot
python "$OUT/refresh_check.py"
python "$OUT/refresh_fit.py"
python "$OUT/refresh_numeric.py"
python "$OUT/compact_pilot.py"
python "$OUT/compact_price.py"
python "$OUT/compact_prices.py"
python "$OUT/generic_price.py"
python "$OUT/prior_lag.py" --pilot
python "$OUT/prior_lag.py"
python "$OUT/prior_report.py"
python "$OUT/feed_test.py" --pilot
python "$OUT/feed_test.py"
python "$OUT/feed_robust.py"
python "$OUT/feed_price.py" --pilot
python "$OUT/feed_verify.py" --pilot
python "$OUT/feed_price.py"
python "$OUT/feed_verify.py"
python "$OUT/feed_report.py"
python "$OUT/refresh_run.py"
python "$OUT/refresh_report.py"
python "$OUT/refresh_cross.py"
python "$OUT/compact_fit.py"
python "$OUT/compact_run.py"
python "$OUT/compact_report.py"
python "$OUT/feed_fit.py" --pilot
python "$OUT/feed_fit.py"
python "$OUT/feed_run.py"
python "$OUT/feed_results.py"
python "$OUT/front_read.py"
python "$OUT/front_report.py"
```

## Multi-step questions

Use the [MuSiQue-Ans public development file](hop-data.md) at `zoom/tmp/musique.jsonl` with its exact digest. `hop-inputs` checks this file and the four cased model files locally. The [restorer](hop_restore.py) for the [paired comparison](hop-registered.md) reads the three previous calibration bundles and the protocol chain. It creates a new directory without document packets. The [sixth lock](hop-lock.json) ties this replay to the five earlier experiments.

```sh
bash gate1-research/replay.sh hop-inputs
bash gate1-research/replay.sh hop-dev
```

`hop-dev` runs only the first seen example at both caps with the matched selector. For the earlier [fixed endpoint pilot](hop-pilot.md) use this script sequence in an independent development replay directory. With the printed directory in `OUT`, set `PYTHONPATH` as above and work from the prepared baseline `gate1` directory. These tests read the frozen manifest. They do not regenerate any locked JSON file.

```sh
python "$OUT/hop_teacher.py"
python "$OUT/hop_packet.py"
python "$OUT/hop_pilot.py"
python "$OUT/hop_lean.py"
python "$OUT/hop_lesion.py"
```

The [accuracy check](hop_choice_check.py) and [dry analysis](hop_dry.py) use those earlier pilot packets. Run them in a separate copy if recomputing the two locked checks. Original model files and source data are not republished. For the complete registered replay use `hop` instead of `hop-dev`. For an independent local comparison of restored development records, run `python ../gate1-research/hop_restore.py --audit "$OUT"` from the baseline directory with the original research folder beside it. This requires the original development packets. After a full published rate, `python "$OUT/hop_report.py" fixed --archived` or `floor --archived` on a copy of the scored research directory reaggregates the JSON evidence. It cannot verify the omitted binary packets.

## Checking completed panels

From the same Python environment with `OUT` and `PYTHONPATH` set to the fresh working copy, the following commands are available **after** a complete matching report. The open-question and cased launchers include the first three. For film substitute `transfer` for `test`. For the cased corpus substitute `held 12`, `held 13` or `held 16`. The final command is specific to the textbook panel shown and its recorded disagreement.

```sh
python "$OUT/panel_account.py" test 2048
python "$OUT/evidence_bound.py" test 2048
python "$OUT/panel_examples.py" test 2048
python "$OUT/panel_year.py"  # only on a matching reproduction of the published case
```

The [byte ledger](panel_account.py) and [annotation check](evidence_bound.py) use complete receipts. The [example check](panel_examples.py) verifies the relevant packet hashes and reruns the isolated reader. The [year intervention](panel_year.py) changes a single input to the grader's copy of the QA head and tests lexical fidelity separately from state error. It checks original traces before reporting. Never use it to select a packet.

## Natural relations

Run the [new panel](relation-registered.md) on the same Apple Silicon environment, including MLX. The [lock](relation-lock.json) lists pinned package versions and the hashes of all local source dependencies. The input command verifies each public file. Add `--fetch` to obtain missing files. The check was done with local copies. Run from the repository root.

```sh
bash gate1-research/replay.sh relation-inputs
bash gate1-research/replay.sh relation-dev
```

The second command refits all controls and the shared attention model, writes a new development directory, replays the measurement and path diagnostics and freezes a new trial. Use `relation` in place of `relation-dev` to include both lengthy scored panels in the new directory. Training and platform differences can lead to different fits. For the submitted weights, use the three checked bundles [surface-kit.zip](surface-kit.zip), [turn-shared.zip](turn-shared.zip) and [relation-shared.zip](relation-shared.zip). They include locally fitted assets and code, with public model and external text files supplied separately. The [restorer](relation_restore.py) verifies the archive hashes and makes a separate scratch directory. The following commands replay **only the two development cases**, then audit every independent packet hash, answer trace and total state error against the archived outputs.

```sh
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export SRC="$PWD/gate1-research" PYTHONPATH="$PWD/gate1-research:$PWD/gate1"
cd gate1
OUT=$(python "$SRC/relation_restore.py")
export PYTHONPATH="$OUT:$PWD"
python "$OUT/relation_run.py" freeze
python "$OUT/relation_trial.py"
python "$SRC/relation_restore.py" --audit "$OUT"
python "$OUT/relation_rehearse.py"
python "$OUT/relation_lesion.py"
python "$OUT/relation_river.py"
python "$OUT/angular_probe.py"
python "$OUT/angular_bias.py"
python "$OUT/angular_trial.py"
python "$OUT/angular_grade.py"
python "$OUT/angular_change.py"
python "$OUT/relative_pilot.py"
python "$OUT/relative_audit.py"
python "$OUT/angular_batch.py"
python "$OUT/relative_development.py"
python "$OUT/relative_report.py"
```

For the reserved packets and paired comparisons, continue in the same shell. The commands resume after complete verified records. The reporter requires all 52 collections at the chosen rate. To recompute from committed JSON on a compatible installation, set `OUT` to a **copy** of the scored research directory, update `PYTHONPATH` accordingly and run only the reporter with `--archived`. That mode skips packet-file verification and the environment identity check. It still checks the lock and recorded data.

```sh
for cap in 2048 1792; do
    python "$OUT/relation_run.py" held --cap "$cap"
    python "$OUT/relation_report.py" "$cap"
    python "$OUT/relation_evidence.py" "$cap"
    python "$OUT/relation_witness.py" "$cap"
done
python "$OUT/relation_repairs.py"
```

The last three programs are post-scoring diagnostics. The evidence partition can use `--archived` on checked aggregate inputs. The witness and single-position interventions require actual restored packets and model assets. The latter examines the completed 2,048-byte comparison only.

## Recurrence study

The optional `python "$OUT/turn_residue.py"` inspects every remaining mistake after completing the 16-bit DROP panel. With the scored JSON alone use `--archived` to skip verification of physical packet files.

The [cased protocol](turn-registered.md) has its own [lock](turn-lock.json). Use the same pinned environment as below. Start in the repository root. The input check uses the two MRQA inputs and the frozen model only. Training from scratch is a fresh run. The two following commands check or fetch the inputs and refit the development comparison in a new directory.

```sh
bash gate1-research/replay.sh surface-inputs --fetch
bash gate1-research/replay.sh turn-dev
```

The `turn-dev` launcher trains the calibrated and direct methods, replays the four isolated examples, checks the interaction and numerical precision, and locks its own version. The `turn` argument adds all three lengthy reserved panels. The `surface` command above is for the preceding diagnostics including the rotation sweep. A refit can differ through numerical libraries, thread scheduling and training. A different lock is not the submitted experiment.

To **restore the original fits**, keep both [turn-shared.zip](turn-shared.zip) and [surface-kit.zip](surface-kit.zip) next to [the restore script](turn_restore.py). Neither contains third-party model weights or test corpora. Make sure the public inputs are available. The restore step checks each listed asset and prints a fresh directory. It copies no original results into that directory. The following commands run only the four development cases and check all 52 packet hashes against the original.

```sh
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export SRC="$PWD/gate1-research" PYTHONPATH="$PWD/gate1-research:$PWD/gate1"
cd gate1
OUT=$(python "$SRC/turn_restore.py")
PYTHONPATH="$OUT:$PWD" python "$OUT/turn_run.py" freeze
PYTHONPATH="$OUT:$PWD" python "$OUT/turn_trial.py"
python "$SRC/turn_fidelity.py" --restored "$OUT"
```

The last step writes a comparison receipt beside the script. Use a copy of the experiment for any replay. The model was prepared on an Apple M1 Pro. On a different processor rounding near thresholds may produce different records.

For the [confidence and mixture follow-ups](confidence.md), run the following in a fresh copy prepared with the same environment. The full development readout in `drop_ceiling.py` creates a local cache for the diagnostic. Only the public assets and each new packet and questions enter the worker. Use `PYTHONPATH="$OUT:$PWD"` for all commands. Preserve the baseline training files in the new directory.

```sh
export PYTHONPATH="$OUT:$PWD"
python "$OUT/drop_ceiling.py"
python "$OUT/confidence_panel.py"
python "$OUT/confidence_report.py"
python "$OUT/confidence_names.py"
python "$OUT/confidence_blend.py"
python "$OUT/confidence_change.py"
```

For a **full panel** with the same environment and directory, repeat for 12, 13 and 16. The runner accepts interrupted work only after validating the protocol hash and local packets. To verify archived JSON alone, point `OUT` at a copy of the scored research directory and call only the reporter with `--archived`. It rejects partial panels.

```sh
PYTHONPATH="$OUT:$PWD" python "$OUT/turn_run.py" held --bits 12
PYTHONPATH="$OUT:$PWD" python "$OUT/turn_report.py" 12
```

The follow-up on the 20 **seen** passages uses the same fixed options. It diagnoses whether changing the embedding loss alters the selected packet. With the new scratch directory still set, run the following. They will write only development evidence there. They are outside the registered comparison.

```sh
PYTHONPATH="$OUT:$PWD" python "$OUT/turn_lesion.py"
PYTHONPATH="$OUT:$PWD" python "$OUT/confidence_probe.py"
PYTHONPATH="$OUT:$PWD" python "$OUT/drop_ceiling.py"
PYTHONPATH="$OUT:$PWD" python "$OUT/confidence_panel.py"
PYTHONPATH="$OUT:$PWD" python "$OUT/confidence_report.py"
```

After **both** cased panels have finished, the following commands reproduce the [rate transitions](turn-held-13.md#what-changed-between-the-two-rates) and [one-bit intervention](rates-hester.md). The latter expects the same recorded loss in the same example as the original run. Transition tables also support the complete panel pairs `held 13 16`, `held 12 16`, `test 1280 2048` or `transfer 1280 2048`. Use `--archived` on the transition command only to omit local packet checks in a complete scored copy.

```sh
python "$OUT/rate_transition.py" held 12 13
python "$OUT/rate_signs.py"
python "$OUT/rate_reverse.py"
python "$OUT/rate_reverse.py" --full
```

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

## Additional paired date diagnostics

After **all 34 pairs** at a cap have passed the original report, run `python "$OUT/counter_failures.py" 768` or its 896-byte counterpart. Add `--dev` for the one development quartet of two versions at two rates, calling each rate separately. Run `python "$OUT/counter_change.py"` only after both full reports. These scripts reuse the original lock and stored predictions. The first re-creates the question-to-year alignment from the source on the grading side and checks the position in both versions. If the reported output wording is unavailable for a particular failure it stays null. The second keeps the source, version and question order fixed across both rates and groups resampling at the original collection level. The rate follow-ups are descriptive.

After each cap, `python "$OUT/counter_angles.py" 768` checks the archived first choices for both written schedules, then recomputes all four combinations of schedule and reader and tabulates competing directions, paid signs and compatibility. Use 896 in place of 768 for the second rate. Add `--dev` for the first development pair. This needs the original signed records, the tokenizer, frozen angular assets and the local corpus.

Run `python "$OUT/counter_angle_effect.py" 768` on the exported site and plan tables to audit nominal matches and plan effects. For an isolated crossed read run `python "$OUT/counter_cross.py" 768`, then `python "$OUT/counter_cross_report.py" 768`. Add `--dev` to both crossing commands for the pilot, or use 896 for the second rate. The report alone accepts `--archived` to inspect the saved traces without the original scratch packets. Do not mix different fits or rates.

## Numeric application loss on seen date pairs

The [development test](numbers.md) reuses the fitted date assets, the source split and the original 768-byte pilot at `counter-dev/00-768.json`. From the same environment use these commands.

```sh
python "$OUT/number_fit.py" --pilot
python "$OUT/number_run.py" --pilot
python "$OUT/number_report.py" --pilot
python "$OUT/number_fit.py"
python "$OUT/number_run.py"
python "$OUT/number_report.py"
```

The writer rechecks all original 768-byte pilot hashes before it accepts the application rule. The pilot has one paired source at both rates. The full run keeps these writes and reads and validates them before proceeding through all seven pairs. Only the reporting step accepts `--archived` to reaggregate the receipts without scratch packets. The writer and reader run in different commands. Each prediction loads only its paid record, prompts and the original public assets.

## Full-context chain error audit

After the registered results for one complete rate, use `python "$OUT/hop_failures.py" fixed` or `python "$OUT/hop_failures.py" floor`. Add `--dev` for the one development item or `--archived` to recheck the complete stored responses after offline packet packing. The question text is loaded from the digest-checked input. The original, the individual steps and the complete chains stay separate. The audit classifies missing evidence, failures on exact words, exact supporting paragraphs and exact local evidence in that order. A previous incorrect step may be associated with an incorrect dependent response. The association alone cannot establish that the earlier mistake caused it.

For a complete crossing of measurement schedule, probability map and lift, first run the two earlier crossed-read commands. Then run `python "$OUT/counter_lift.py" 768` and `python "$OUT/counter_lift_report.py" 768`. Use `--dev` on both for the development pilot. The new reads always flip the selected lift on the same measurement body. The two sets of trace digests must match the writer's archived cost for each fitted candidate. This second exploratory diagnostic retains all combinations regardless of answer quality.

For the [post-scoring message decomposition](counter-messages.md), first reproduce the angle tables and original packets. Run `python "$OUT/counter_messages.py" 768 --dev`, `python "$OUT/counter_messages.py" 768` and `python "$OUT/message_limits.py" 768`. Repeat at 896 after that rate is complete. The last command requires only the published message rows. Uncertainty concerns the first choices under a fixed measurement plan. Each source and both versions stay together. The original verified-response comparison is separate.

For the [multi-step failures](hop-held-fixed.md#where-recovery-fails), run `python "$OUT/hop_witness.py" fixed --dev` and `python "$OUT/hop_witness.py" fixed` on the complete panel with packets present. Change `fixed` to `floor` for that rate. The held audit replays every item missing an entire step neighborhood under the field, including cases already wrong with perfect wording. It rechecks the full question trace, first choices, projection changes and charge for the field, strongest verified-step policy and selector, deduplicating identical arms. The grader decodes the signs from the original packet. For history sensitivity, run `python "$OUT/hop_cascade.py" --dev` and `python "$OUT/hop_cascade.py"`. These use the fixed-rate raw-wording reference. Only the diagnostic grader sees previous true answers.

For the single textbook disagreement after the complete 1,280-byte evaluation, run `python "$OUT/panel_swap.py"`. It uses the two previously fitted records and all original questions. On macOS add `--cow` for the verified copy-on-write path. The local `--archived` flag reads the optional lossless concatenation of the paid records, rechecking all digests. Normal replay uses each original file. Only the grader runs one-piece interventions.

After the development digit panel, run `python "$OUT/number_options.py" --pilot` for the one-pair [schedule bound](numbers.md#can-another-measurement-schedule-recover-the-same-site) and omit `--pilot` for all seven sources. This regenerates each continuous input and measurement plan, checks the deployed choices, and computes all first decisions from the paid representation. Only then does the grader calculate the cross-version upper bound.

## Additional audit and selection checks

* [The window analysis](qa-test-1280.md#which-score-moved) runs with `python "$OUT/panel_window.py"` after the one-piece interventions. It records logits during otherwise unchanged reads, reproduces the selected spans and checks equality on every unaffected window.
* [The exact-rate audit](counter-held-896.md#was-this-the-same-record) runs with `python "$OUT/counter_identity.py" 896` and `python "$OUT/counter_identity.py" 768` only after both full reports. This requires all the original signed records. The canonical comparisons normalize the method identifier and checksum only, leaving the lift and measurement plan intact.

The [regional schedules](zones.md) use the same seven development pairs and fixed assets as the original numeric panel. Run the measurement screen first, then the state-only writer, the isolated reads, and finally the analysis. Keep the four-plan pilot results available for the independent control tests.

```sh
python "$OUT/zone_screen.py" --pilot
python "$OUT/zone_run.py" fit --pilot
python "$OUT/zone_run.py" read --pilot
python "$OUT/zone_run.py" report --pilot
python "$OUT/zone_screen.py"
python "$OUT/zone_run.py" fit
python "$OUT/zone_run.py" read
python "$OUT/zone_run.py" report
```

The packet audit requires all selected measurements to reproduce the screen's SHA-256 after recoding the method and lift tags. Screen labels are consulted by the grader only. First choices and locations are rechecked on a separate read. Only `report` accepts `--archived` to skip the raw packet checks. The four-plan and regional analyses share the same grading functions and retain distinct output paths.

## Testing a second device

In an independent working directory, install the pinned packages on arm64 under Python 3.13.2. The fresh source files and frozen protocol receipts must have the recorded SHA-256 values. Restore the public binding assets as for `scope-dev`. For the QA replay we used the three public arrays in [pier-kit.zip](pier-kit.zip) and the original QA direct codebooks with [this digest](qa-static.json), after finding a different digest on a fresh refit. The pinned direct codebooks are local research assets. The kit alone is insufficient to reproduce the five competing generic codecs. The [replication note](restart.md#independent-device-check) records the deviation. Do not copy scored reports or previous packets into the fresh directory.

After fitting and reading the four binding development versions at both caps or the three QA development records, run the matching command. Here `REFERENCE` is the published research folder and each replay directory is the one containing the corresponding lock, results and `tmp` packet folder.

```sh
python "$REFERENCE/device_audit.py" "$REFERENCE" "$BINDING_REPLAY" scope
python "$REFERENCE/device_audit.py" "$REFERENCE" "$QA_REPLAY" qa
```

The check requires every original and new lock dependency to match as well as a fresh packet of the stated size for each candidate. The original packets can be offline. The [binding receipt](device-scope.json) compares 272 original and fresh fits and the [QA receipt](device-qa.json) compares 39. Timing and memory are machine specific and excluded from equality checks.
