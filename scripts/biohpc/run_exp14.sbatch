#!/bin/bash
#SBATCH --job-name=eq_exp14
#SBATCH --partition=512GB
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=00:45:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# Stage Exp 2A, 5, 9, 10, 14 and the Exp 14 test together.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
BASE=${BIOHPC_WORKDIR:-/work/bioinformatics/$USER/equivariant_circuits_biohpc}
PY=${CPU_PYTHON:-python3}
cd "$BASE"
DIR=scripts/biohpc
if [[ ! -f "$DIR/exp14_mec_multimodule_and_can.py" ]]; then
    DIR=scripts
fi
"$PY" "$DIR/test_exp14_mec_multimodule.py"
exec "$PY" "$DIR/exp14_mec_multimodule_and_can.py" \
    --zip-path "$BASE/data/gardner_grid.zip" --out-dir "$BASE/results/exp14" \
    --workers "${SLURM_CPUS_PER_TASK:-16}" --seed 202614
