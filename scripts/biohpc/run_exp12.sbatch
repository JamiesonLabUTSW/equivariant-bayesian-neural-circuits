#!/bin/bash
#SBATCH --job-name=eq_exp12_spiking_dh
#SBATCH --partition=GPURTX6k,GPUA100,GPUL4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Submit from a directory containing logs/. Stage Exp 1, 4, 7 and 12 together.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
PY=${TORCH_PYTHON:-python3}
ROOT=${BIOHPC_WORKDIR:-/work/bioinformatics/$USER/equivariant_circuits_biohpc}
SCRIPTS="$ROOT/scripts"
if [[ -f "$SCRIPTS/biohpc/exp12_spiking_and_dh_parallel.py" ]]; then
    SCRIPTS="$SCRIPTS/biohpc"
fi
"$PY" "$SCRIPTS/exp12_spiking_and_dh_parallel.py" \
    --out-dir "$ROOT/results/exp12" --device cuda --n-seeds 64
