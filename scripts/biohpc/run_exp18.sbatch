#!/bin/bash
#SBATCH --job-name=eq_exp18_wm_pfc
#SBATCH --partition=GPUA100,GPURTX6k
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Submit from the staged root with logs/, data/ and Exp 1, 2B, 4, 7, 12, 15, 18.
# Exp 2B imports SciPy. Part C uses CPU NumPy even with --device cuda.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ROOT=${BIOHPC_WORKDIR:-${SLURM_SUBMIT_DIR:-$PWD}}
cd "$ROOT"
SCRIPTS=scripts
if [[ -f scripts/biohpc/exp18_bistable_bptt_capacity_and_pfc.py ]]; then
    SCRIPTS=scripts/biohpc
fi

# Allow an explicit interpreter, a staged GPU venv or an activated environment.
PY=
for candidate in "${TORCH_PYTHON:-}" "$ROOT/.venv-torch/bin/python" \
                 "$ROOT/.venv/bin/python" "$HOME/.venvs/torch/bin/python" python3; do
    if [[ -n "$candidate" ]] && command -v "$candidate" >/dev/null &&
       "$candidate" -c 'import numpy, torch; torch.ones(1, device="cuda").sum().item()'; then
        PY=$candidate
        break
    fi
done
if [[ -z "$PY" ]]; then
    echo "Set TORCH_PYTHON to a CUDA-capable Python with PyTorch and NumPy." >&2
    exit 1
fi
CUDA_VISIBLE_DEVICES="" "$PY" "$SCRIPTS/test_exp18_bistable_pfc.py"
exec "$PY" "$SCRIPTS/exp18_bistable_bptt_capacity_and_pfc.py" --device cuda \
    --alleman-dir "${ALLEMAN_DIR:-$ROOT/data}" --out-dir "${OUT_DIR:-$ROOT/results/exp18}"
