#!/bin/bash
#SBATCH --job-name=eq_exp11
#SBATCH --partition=512GB
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Submit from the work directory with logs/ present. Stage Exp 6B, 8 and 11.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
BASE=${BIOHPC_WORKDIR:-/work/bioinformatics/$USER/equivariant_circuits_biohpc}
PY=${CPU_PYTHON:-python3}
cd "$BASE"
SCRIPT=exp11_v1_gamma_poisson_hierarchy.py
SCRIPTS=scripts
if [[ ! -f "$SCRIPTS/$SCRIPT" ]]; then
    SCRIPTS=scripts/biohpc
fi
"$PY" "$SCRIPTS/$SCRIPT" --allen-dir data/allen --out-dir results/exp11 \
    --workers 5 --match-n 50 --n-subsamples 8 --seed 202611
