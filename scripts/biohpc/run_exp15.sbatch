#!/bin/bash
#SBATCH --job-name=eq_exp15_lif_bptt
#SBATCH --partition=GPURTX6k
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Submit with logs/ present. Stage Exp 1, 4, 7, 12 and both Exp 15 scripts together.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ROOT=${BIOHPC_WORKDIR:-/work/bioinformatics/$USER/equivariant_circuits_biohpc}
cd "$ROOT"
SCRIPTS=scripts
if [[ -f scripts/biohpc/exp15_lif_and_bptt_hubs.py ]]; then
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
CUDA_VISIBLE_DEVICES="" "$PY" "$SCRIPTS/test_exp15_lif_bptt_hubs.py"
exec "$PY" "$SCRIPTS/exp15_lif_and_bptt_hubs.py" --device cuda --out-dir "$ROOT/results/exp15"
