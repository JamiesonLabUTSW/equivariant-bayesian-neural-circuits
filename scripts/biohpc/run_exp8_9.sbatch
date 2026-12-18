#!/bin/bash
#SBATCH --job-name=eq_exp8_9
#SBATCH --partition=512GB,256GB,256GBv1,256GBv2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=14
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Submit from the BioHPC work directory after creating logs/.
# Stage the Exp 2A, 5 and 6B Python files alongside Exp 8 and 9.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
BASE=${BIOHPC_WORKDIR:-/work/bioinformatics/$USER/equivariant_circuits_biohpc}
PY=${CPU_PYTHON:-python3}
cd "$BASE"
SCRIPTS="$BASE/scripts"
if [[ ! -f "$SCRIPTS/exp8_v1_variance_stabilized_ood.py" ]]; then
    SCRIPTS="$BASE/scripts/biohpc"
fi

echo "Starting Exp 8 and 9 on $(hostname) at $(date)"
"$PY" "$SCRIPTS/exp8_v1_variance_stabilized_ood.py" \
    --data-dir "$BASE/data/allen" --out-dir "$BASE/results/exp8" --workers 5 &
pid8=$!
"$PY" "$SCRIPTS/exp9_mec_theta_vs_momentum.py" \
    --zip-path "$BASE/data/gardner_grid.zip" --out-dir "$BASE/results/exp9" \
    --seed 15051 --n-splits 4 --workers 9 &
pid9=$!

status8=0
status9=0
wait "$pid8" || status8=$?
wait "$pid9" || status9=$?
echo "Finished at $(date) with Exp 8 exit $status8 and Exp 9 exit $status9"
(( status8 == 0 && status9 == 0 ))
