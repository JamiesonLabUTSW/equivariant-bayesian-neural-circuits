#!/bin/bash
#SBATCH --job-name=eq_exp7_vacancy
#SBATCH --partition=GPURTX6k,GPUA100,GPUL4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Submit from a directory containing logs/. Stage Exp 1, 4 and 7 together.
set -euo pipefail
echo "=== EXP 7 START $(date) on $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
PY=${TORCH_PYTHON:-python3}
ROOT=${BIOHPC_WORKDIR:-/work/bioinformatics/$USER/equivariant_circuits_biohpc}
SCRIPTS="$ROOT/scripts"
if [[ -f "$SCRIPTS/biohpc/exp7_bistable_vacancy.py" ]]; then
    SCRIPTS="$SCRIPTS/biohpc"
fi
"$PY" "$SCRIPTS/exp7_bistable_vacancy.py" \
    --out-dir "$ROOT/results/exp7" \
    --n-seeds 64 \
    --device cuda
echo "=== EXP 7 DONE $(date) ==="
