#!/bin/bash
#SBATCH --job-name=eq_exp17
#SBATCH --partition=512GB
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=00:15:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# Submit from the project root, or set BIOHPC_WORKDIR. Stage Exp 2A, 5, 9,
# 10, 14 and 17 together. CPU NumPy/SciPy and h5py suffice.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

cd "${BIOHPC_WORKDIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
dir=scripts/biohpc
if [[ ! -f "$dir/exp17_mec_pacing_scale_and_spiking_can.py" ]]; then
    dir=scripts
fi
python_bin=${CPU_PYTHON:-python3}
"$python_bin" "$dir/test_exp17_mec_pacing.py"
exec "$python_bin" "$dir/exp17_mec_pacing_scale_and_spiking_can.py" \
    --zip-path "${GARDNER_ZIP:-data/gardner_grid.zip}" \
    --out-dir "${EXP17_OUT_DIR:-results/exp17}" \
    --workers "${SLURM_CPUS_PER_TASK:-16}" "$@"
