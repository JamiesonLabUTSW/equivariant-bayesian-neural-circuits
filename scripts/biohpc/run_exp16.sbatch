#!/bin/bash
#SBATCH --job-name=eq_exp16
#SBATCH --partition=512GB
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Submit with logs/ present. Stage Exp 11, 13, 16 and its tests together.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
BASE=${BIOHPC_WORKDIR:-/work/bioinformatics/$USER/equivariant_circuits_biohpc}
PY=${CPU_PYTHON:-python3}
cd "$BASE"
SCRIPT=exp16_allen_laminar_celltype_temporal.py
SCRIPTS=scripts
if [[ ! -f "$SCRIPTS/$SCRIPT" ]]; then
    SCRIPTS=scripts/biohpc
fi
"$PY" "$SCRIPTS/test_exp16_allen_laminar.py"
# The driver requires the full replication cohort by default.
"$PY" "$SCRIPTS/$SCRIPT" --allen-dir data/allen --out-dir results/exp16 \
    --workers 16 --n-subsamples 8 --bootstrap 4000 --seed 202611
