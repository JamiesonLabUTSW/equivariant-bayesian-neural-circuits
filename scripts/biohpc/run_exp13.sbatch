#!/bin/bash
#SBATCH --job-name=eq_exp13
#SBATCH --partition=512GB
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Submit with logs/ present. Stage Exp 6B, 8, 11, 13 and the Exp 13 tests together.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
BASE=${BIOHPC_WORKDIR:-/work/bioinformatics/$USER/equivariant_circuits_biohpc}
PY=${CPU_PYTHON:-python3}
cd "$BASE"
SCRIPT=exp13_allen_recurrence_hierarchy.py
SCRIPTS=scripts
if [[ ! -f "$SCRIPTS/$SCRIPT" ]]; then
    SCRIPTS=scripts/biohpc
fi

"$PY" "$SCRIPTS/test_exp13_allen_recurrence.py"
# Pin the replication cohort so a missing file fails before analysis.
"$PY" "$SCRIPTS/$SCRIPT" --allen-dir data/allen --out-dir results/exp13 \
    --workers 16 --n-subsamples 8 --seed 202611 \
    --sessions 766640955 779839471 771990200 768515987 819701982 \
               819186360 835479236 847657808 778998620 778240327 \
               794812542 816200189 829720705 839557629 840012044
