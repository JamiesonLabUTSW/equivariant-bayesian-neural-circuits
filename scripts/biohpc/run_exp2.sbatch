#!/bin/bash
#SBATCH --job-name=eq_exp2_real
#SBATCH --partition=512GB,256GB,256GBv1,256GBv2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "=== EXP 2 (ARMS 2A + 2B CONCURRENT) START $(date) on $(hostname) ==="
PY=${CPU_PYTHON:-python3}
BASE=${BIOHPC_WORKDIR:-/work/bioinformatics/$USER/equivariant_circuits_biohpc}

# Run Arm 2A (Gardner all 9 module-days across 3 rats, 9 workers) and Arm 2B (Alleman 750-neuron calibration, 20 workers) in parallel!
$PY $BASE/scripts/exp2a_gardner_all_rats.py \
    --zip-path $BASE/data/gardner_grid.zip \
    --out-dir $BASE/results/exp2a \
    --n-splits 8 \
    --workers 9 &
PID_2A=$!

$PY $BASE/scripts/exp2b_alleman_calibration.py \
    --data-dir $BASE/data \
    --out-dir $BASE/results/exp2b \
    --n-cohorts 24 \
    --workers 20 &
PID_2B=$!

wait $PID_2A
ST_2A=$?
wait $PID_2B
ST_2B=$?
echo "=== EXP 2 DONE $(date) (exit 2A=$ST_2A, 2B=$ST_2B) ==="
exit $((ST_2A + ST_2B))
