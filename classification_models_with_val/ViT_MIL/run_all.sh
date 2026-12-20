#!/bin/bash
# Train the five ViT MIL tasks one after another on one GPU (CPU cores set by CORES, default 0-3).
# Usage (from anywhere):  bash classification_models_with_val/ViT_MIL/run_all.sh <gpu_id> [task ...]
# CPU: CORES (taskset list, default 0-3) and WORKERS (data-loading workers, default 2), e.g.
#      CORES=4-11 WORKERS=8 bash classification_models_with_val/ViT_MIL/run_all.sh 2
# Logs: outputs/model_results/ViT_MIL/logs/
set -u
GPU=${1:?give the GPU id, e.g. 3}; shift
TASKS=("$@"); [ ${#TASKS[@]} -eq 0 ] && TASKS=(flocstructure filament_effect filament_abundance flocsize SVI)

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
LOGS="$ROOT/outputs/model_results/ViT_MIL/logs"
mkdir -p "$LOGS"
cd "$ROOT"
CORES=${CORES:-0-3}; WORKERS=${WORKERS:-2}
export CUDA_VISIBLE_DEVICES=$GPU PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
echo "GPU $GPU | cores $CORES | workers $WORKERS"

for task in "${TASKS[@]}"; do
    echo "$(date '+%F %T') START $task"
    taskset -c "$CORES" python classification_models_with_val/ViT_MIL/train_mil.py --task "$task" --device cuda:0 \
        --num-workers "$WORKERS" \
        > "$LOGS/$task.log" 2>&1
    echo "$(date '+%F %T') END $task exit=$?"
done
echo ALL DONE
