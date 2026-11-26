#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
state=results/logs
mkdir -p "$state"

case "${1:-status}" in
    start)
        task="${2:-all}"
        case "$task" in
            all|task1|task2a|task2b|task2c|task3) ;;
            *) echo "Unknown PA4 task $task" >&2; exit 2 ;;
        esac
        nohup bash "$0" worker "$task" >> "$state/console.log" 2>&1 </dev/null &
        pid=$!
        sleep 1
        if ! kill -0 "$pid" 2>/dev/null; then
            tail -n 12 "$state/console.log" >&2
            exit 1
        fi
        echo "Started PA4 $task with PID $pid. Log at $state/console.log"
        ;;
    worker)
        exec 9>"$state/run.lock"
        if ! flock -n 9; then
            echo "A detached PA4 run is already active."
            exit 1
        fi
        task="$2"
        started="$(date -Iseconds)"
        record() {
            printf '{"pid":%d,"task":"%s","started":"%s","status":"%s","exit_code":%s}\n' \
                "$$" "$task" "$started" "$1" "$2" > "$state/run_status.tmp"
            mv "$state/run_status.tmp" "$state/run_status.json"
        }
        record running null
        if bash scripts/run_gpu.sh "$task"; then
            record complete 0
        else
            code=$?
            record failed "$code"
            exit "$code"
        fi
        ;;
    status)
        if [[ ! -f "$state/run_status.json" ]]; then
            echo "No detached PA4 run has been started."
            exit 0
        fi
        cat "$state/run_status.json"
        if [[ -f "$state/console.log" ]]; then
            tail -n 12 "$state/console.log"
        fi
        ;;
    *) echo "Usage: bash scripts/detach_gpu.sh [start [task]|status]" >&2; exit 2 ;;
esac
