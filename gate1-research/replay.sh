#!/usr/bin/env bash
# Place fresh runs below a new directory. No output goes to a previous score directory.
set -euo pipefail

src=$(cd "$(dirname "$0")" && pwd)
default_base="$src/.."
if [[ ! -f "$default_base/gate1/spectral.py" ]]; then default_base="$src/../../vectorai-impl"; fi
base=${VECTORAI_BASE:-"$default_base"}
export BASE="$(cd "$base" && pwd)"
export PATH="$BASE/zoom/.venv/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$BASE/gate1"
git diff --exit-code 5635d3a82f9884e3e1d0cd82e4748966badc9842 -- .
tool=${1:-quick}
case "$tool" in
    qa|qa-dev|test|qa-inputs|surface-inputs|surface|turn|turn-dev|relation-inputs|relation|relation-dev|counter-inputs|counter-dev|counter|proof|scope-inputs|scope-dev|scope|hop-inputs|hop-dev|hop) ;;
    *) test -f tmp/babi.tar.gz ;;
esac
case "$tool" in
    verify|test|qa-inputs|surface-inputs|relation-inputs|counter-inputs|scope-inputs|hop-inputs)
        OUT="$src" ;;
    hop-dev|hop)
        export PYTHONPATH="$src:$BASE/gate1"
        python "$src/hop_restore.py" --verify
        OUT=$(python "$src/hop_restore.py")
        echo "Writing only to $OUT" ;;
    scope-dev|scope)
        export PYTHONPATH="$src:$BASE/gate1"
        python "$src/scope_restore.py" --verify
        OUT=$(python "$src/scope_restore.py")
        echo "Writing only to $OUT" ;;
    proof|counter-dev|counter)
        export PYTHONPATH="$src:$BASE/gate1"
        python "$src/counter_restore.py" --verify
        OUT=$(python "$src/counter_restore.py")
        echo "Writing only to $OUT" ;;
    quick|scenes|roles|window|books|kv|prose|qa-dev|qa|surface|turn|turn-dev|relation|relation-dev|all)
        mkdir -p "$src/tmp"
        OUT=$(mktemp -d "$src/tmp/replay.XXXXXXXX")
        echo "Writing only to $OUT"
        cp "$src"/*.py "$src"/*.md "$src/books.sh" "$src/pier.txt" "$OUT/"
        mkdir -p "$OUT/tmp"
        ;;
    *)
        echo "Use quick, test, verify, scenes, roles, window, books, kv, prose, qa-inputs, qa-dev, qa, surface-inputs, surface, turn-dev, turn, relation-inputs, relation-dev, relation, counter-inputs, counter-dev, counter, proof, scope-inputs, scope-dev, scope, hop-inputs, hop-dev, hop or all" >&2
        exit 2 ;;
esac
export OUT PYTHONPATH="$OUT:$BASE/gate1"
run_stage() {
    for entry in "$@"; do
        printf '%s  %s\n' "$(date -u '+%FT%TZ')" "$entry"
        python "$OUT/$entry.py"
    done
}

run_initial() {
    run_stage first pilot train_scene diagnose product
}

run_scenes() {
    run_initial
    run_stage panel held summary precision_check margin_pilot separator certificate exchange exchange_run exchange_report rate_limit
    python "$OUT/style.py" pilot
    run_stage style completion_pilot completion_audit completion_run completion_report
}

run_roles() {
    run_stage context_fit context_score memory_fit owner trace_owner trellis_test chains chain_audit
}

run_window() {
    run_stage window_data window_encode window_basis window_fit window_pilot window_train window_static_fit window_audit window_check
    run_stage window_score window_report window_examples window_failures window_disagree window_alias window_transfer
    if [[ -f "$OUT/reserve_report.py" ]]; then
        run_stage reserve_fit
        python "$OUT/reserve_run.py" pilot
        run_stage reserve_run reserve_report
    fi
}

run_books() {
    bash "$OUT/books.sh"
    mkdir -p "$OUT/books"
    cp "$OUT/tmp/books/results"/full-*.csv "$OUT/books/"
    cp "$OUT/tmp/books/tmp/history"/whole-oz-16605-particle_{frozen,scheduled}.json "$OUT/books/"
}

run_kv() {
    run_stage kv_targets kv_replay matching_fit matching_score
}

run_prose() {
    run_stage natural_fit natural_score prose_data prose_score prose_report contrast_check
    run_stage aligned_data aligned_fit aligned_score aligned_report
}

run_qa_dev() {
    run_stage qa_inputs qa_data qa_encode qa_teacher qa_fit qa_pilot qa_bias qa_trial qa_active qa_compare
    run_stage qa_train qa_direct_fit qa_smoke qa_audit
    python "$OUT/qa_run.py" dev
    python "$OUT/qa_run.py" freeze
    run_stage pier_run pier_errors pier_diagnose make_pier
    run_stage bias_pilot bias_trial bias_collision
}

run_panel_checks() {
    python "$OUT/panel_account.py" "$1" "$2"
    python "$OUT/evidence_bound.py" "$1" "$2"
    python "$OUT/panel_examples.py" "$1" "$2"
}

run_qa() {
    run_qa_dev
    for cohort in test transfer; do
        for bytes in 2048 1280; do
            python "$OUT/qa_run.py" "$cohort" --cap "$bytes"
            python "$OUT/qa_report.py" "$cohort" "$bytes"
            run_panel_checks "$cohort" "$bytes"
        done
    done
}

run_surface() {
    run_stage surface_inputs surface_fit surface_check surface_regions surface_pilot surface_vote
    python "$OUT/surface_demo.py" write
    python "$OUT/surface_demo.py" read
    run_stage surface_diagnose surface_cases surface_kit
    run_stage selective_pilot pool_pilot
    python "$OUT/pool_trial.py" write
    python "$OUT/pool_trial.py" read
    run_stage pool_audit drop_data drop_pilot drop_ceiling drop_teacher drop_planes drop_refit
    run_stage angular_pilot angular_diagnostic drop_summary repeat_pilot turn_pilot
    run_stage turn_range_pilot turn_summary
}

run_turn_dev() {
    run_stage turn_public turn_train turn_neural_fit turn_trial turn_audit turn_rehearse turn_lesion
    python "$OUT/turn_run.py" freeze
}

run_turn_held() {
    for bits in 12 13 16; do
        python "$OUT/turn_run.py" held --bits "$bits"
        python "$OUT/turn_report.py" "$bits"
        run_panel_checks held "$bits"
    done
}

run_relation_dev() {
    run_stage relation_inputs surface_fit surface_regions drop_data
    run_stage turn_public turn_train turn_neural_fit
    python "$OUT/turn_run.py" freeze
    run_stage relation_data relation_blocks relation_pilot relation_error relation_news
    run_stage relation_fit relation_probe relation_audit relation_head_test
    run_stage relation_order_fit relation_measure relation_balance relation_static_fit
    run_stage relation_smoke relation_development relation_dev_report relation_paths relation_memory
    run_stage relation_trial relation_rehearse relation_lesion relation_river relation_price
    python "$OUT/relation_run.py" freeze
    run_stage angular_probe angular_bias angular_trial angular_grade angular_change
    run_stage relative_pilot relative_audit angular_batch
    run_stage relative_development relative_report
}

run_relation_held() {
    for cap in 2048 1792; do
        python "$OUT/relation_run.py" held --cap "$cap"
        python "$OUT/relation_report.py" "$cap"
    done
}

run_counter_dev() {
    python "$OUT/counter_run.py" freeze
    run_stage counter_screen counter_packets counter_pilot counter_examples
    run_stage margin_report counter_precision counter_check_modes
    run_stage counter_trial
    for cap in 768 896; do
        python "$OUT/counter_report.py" "$cap" --dev
    done
}

run_counter_held() {
    for cap in 768 896; do
        python "$OUT/counter_run.py" held --cap "$cap"
        python "$OUT/counter_report.py" "$cap"
    done
}

run_tests() {
    python -m pytest -q -p no:cacheprovider "$OUT"/test_*.py "$OUT"/bias_tests.py tests/test_factors.py
}

case "$tool" in
    quick) run_initial ;;
    test) run_tests ;;
    verify) run_stage verify_results ;;
    scenes) run_scenes ;;
    roles) run_roles ;;
    window) run_window ;;
    books) run_books ;;
    kv) run_kv ;;
    prose) run_books; run_prose ;;
    qa-inputs) python "$OUT/qa_inputs.py" "${@:2}" ;;
    surface-inputs) python "$OUT/surface_inputs.py" "${@:2}" ;;
    relation-inputs) python "$OUT/relation_inputs.py" "${@:2}" ;;
    counter-inputs)
        if [[ "${2:-}" = --fetch ]]; then
            python "$OUT/counter_restore.py" --fetch
        else
            python "$OUT/counter_restore.py" --verify
        fi
        ;;
    proof)
        cp "$src/counter-screen.json" "$src/int-witness.json" "$OUT/"
        run_stage counter_packets int_check
        ;;
    hop-inputs)
        python "$OUT/hop_restore.py" --verify ;;
    hop-dev|hop)
        python "$OUT/hop_run.py" freeze
        for rate in fixed floor; do
            python "$OUT/hop_run.py" dev --rate "$rate"
            python "$OUT/hop_report.py" "$rate" --dev
        done
        if [[ "$tool" = hop ]]; then
            for rate in fixed floor; do
                python "$OUT/hop_run.py" held --rate "$rate"
                python "$OUT/hop_report.py" "$rate"
            done
        fi ;;
    scope-inputs)
        if [[ "${2:-}" = --fetch ]]; then
            python "$OUT/scope_restore.py" --fetch
        else
            python "$OUT/scope_restore.py" --verify
        fi
        ;;
    scope-dev|scope)
        python "$OUT/scope_run.py" freeze
        for cap in 448 512; do
            python "$OUT/scope_trial.py" --cap "$cap"
            python "$OUT/scope_report.py" "$cap" --dev
        done
        if [[ "$tool" = scope ]]; then
            for cap in 448 512; do
                python "$OUT/scope_run.py" held --cap "$cap"
                python "$OUT/scope_report.py" "$cap"
            done
        fi
        ;;
    counter-dev|counter)
        run_counter_dev
        if [[ "$tool" = counter ]]; then run_counter_held; fi
        ;;
    surface) run_qa_dev; run_surface ;;
    relation-dev|relation)
        run_relation_dev
        if [[ "$tool" = relation ]]; then run_relation_held; fi
        ;;
    turn-dev|turn)
        run_stage surface_inputs surface_fit surface_regions drop_data
        run_turn_dev
        if [[ "$tool" = turn ]]; then run_turn_held; fi
        ;;
    qa-dev) run_qa_dev ;;
    qa) run_qa ;;
    all)
        run_tests
        run_scenes
        run_roles
        run_window
        run_books
        run_kv
        run_prose
        run_qa
        run_surface
        run_turn_dev
        run_turn_held
        run_stage make_demo verify_results
        ;;
esac
echo "Finished $tool in $OUT"
