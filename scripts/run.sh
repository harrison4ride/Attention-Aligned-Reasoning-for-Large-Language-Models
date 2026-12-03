#!/usr/bin/env bash
# Run ATAR on all six benchmarks, one shard per GPU.
#
#   scripts/run_main_table.sh <model> "<gpu ids>" [extra atar.run arguments]
#
# Example:
#   scripts/run_main_table.sh Qwen/Qwen3-4B-Instruct-2507 "0 1 2 3"
#
# Every GPU processes the questions whose index modulo the number of GPUs
# equals its position in the list. Runs are resumable; start the same command
# again to continue. Results go to results/<model>/, logs to logs/<model>.shard<i>.log.
set -euo pipefail

MODEL=$1
read -r -a GPUS <<< "$2"
shift 2

cd "$(dirname "$0")/.."
mkdir -p logs
NAME=$(basename "$MODEL")

PIDS=()
for i in "${!GPUS[@]}"; do
    CUDA_VISIBLE_DEVICES=${GPUS[i]} python -m atar.run \
        --model "$MODEL" --task all \
        --shard "$i/${#GPUS[@]}" "$@" \
        > "logs/$NAME.shard$i.log" 2>&1 &
    PIDS+=($!)
done
STATUS=0
for pid in "${PIDS[@]}"; do wait "$pid" || STATUS=1; done
exit $STATUS
