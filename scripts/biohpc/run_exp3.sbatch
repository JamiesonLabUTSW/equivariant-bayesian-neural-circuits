#!/bin/bash
#SBATCH --job-name=eq_exp3_maze
#SBATCH --partition=512GB,256GB,256GBv1,256GBv2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "=== EXP 3 START $(date) on $(hostname) ==="
PY=${CPU_PYTHON:-python3}
$PY ${BIOHPC_WORKDIR:-/work/bioinformatics/$USER/equivariant_circuits_biohpc}/scripts/exp3_hidden_horizon_maze.py \
    --out-dir ${BIOHPC_WORKDIR:-/work/bioinformatics/$USER/equivariant_circuits_biohpc}/results/exp3 \
    --workers 16
echo "=== EXP 3 DONE $(date) ==="
