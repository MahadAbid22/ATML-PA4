#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin="${PA4_PYTHON:-python}"
mkdir -p results/logs

run() {
    local module="$1"
    shift
    "$python_bin" -u -m "$module" "$@" 2>&1 | tee -a "results/logs/${module}.log"
}

mode="${1:-all}"
case "$mode" in
    all|task1|task2a|task2b|task2c|task3) ;;
    *) echo "Usage: bash scripts/run_gpu.sh [all|task1|task2a|task2b|task2c|task3]" >&2; exit 2 ;;
esac
run pa4.run_environment

case "$mode" in
    all)
        run pa4.prepare check
        status=0
        for task in task1 task2a task2b task2c task3; do
            echo "$(date -Iseconds) starting $task"
            if ! bash "$0" "$task"; then
                echo "${task} exited with an error. See results/logs/." >&2
                status=1
            fi
        done
        if ! run pa4.verify_results; then
            status=1
        fi
        if ! run pa4.plots; then
            status=1
        fi
        exit "$status"
        ;;
    task2a) run pa4.attention ;;
    task2b)
        run pa4.mqar train
        run pa4.mqar sweep
        ;;
    task2c) run pa4.kv_cache ;;
    task1) run pa4.compression ;;
    task3)
        run pa4.speculative markov
        run pa4.speculative prefix-banks
        run pa4.distillation
        run pa4.spec_benchmark
        run pa4.spec_analysis
        ;;
esac
