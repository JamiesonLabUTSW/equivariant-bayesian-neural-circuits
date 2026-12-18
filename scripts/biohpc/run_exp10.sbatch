#!/bin/bash
#SBATCH --job-name=eq_exp10
#SBATCH --partition=512GB
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# Stage the Exp 2A, 5, 9 and 10 Python files under scripts/ or scripts/biohpc/.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
BASE=${BIOHPC_WORKDIR:-/work/bioinformatics/$USER/equivariant_circuits_biohpc}
PY=${CPU_PYTHON:-python3}
cd "$BASE"
SCRIPT=scripts/exp10_mec_heading_sweeps.py
if [[ ! -f "$SCRIPT" ]]; then
    SCRIPT=scripts/biohpc/exp10_mec_heading_sweeps.py
fi

exec "$PY" "$SCRIPT" --zip-path "$BASE/data/gardner_grid.zip" \
    --out-dir "$BASE/results/exp10" --splits 4 --seed 202610 \
    --workers "${SLURM_CPUS_PER_TASK:-16}"
