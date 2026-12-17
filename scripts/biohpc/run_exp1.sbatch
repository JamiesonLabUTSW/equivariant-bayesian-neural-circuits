#!/bin/bash
#SBATCH --job-name=eq_exp1_4ring
#SBATCH --partition=GPURTX6k,GPUA100,GPUL4,GPUv100s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
echo "=== EXP 1 START $(date) on $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
PY=${TORCH_PYTHON:-python3}
$PY ${BIOHPC_WORKDIR:-/work/bioinformatics/$USER/equivariant_circuits_biohpc}/scripts/exp1_four_ring_wm_lesion.py \
    --out-dir ${BIOHPC_WORKDIR:-/work/bioinformatics/$USER/equivariant_circuits_biohpc}/results/exp1 \
    --n-seeds 48 \
    --device auto
echo "=== EXP 1 DONE $(date) ==="
