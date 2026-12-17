#!/usr/bin/env bash
# Fetch the three open electrophysiology datasets analyzed in Figure 6 into ./raw_external_data/
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAW_DIR="${REAL_DATA_DIR:-$ROOT_DIR/raw_external_data}"
mkdir -p "$RAW_DIR"

echo "[1/3] Downloading Gardner et al. (Nature 2022) Rat R MEC Grid Modules (Figshare 16764508)..."
if [ ! -f "$RAW_DIR/rat_r_day1_grid_modules_1_2_3.npz" ]; then
  curl -sL "https://ndownloader.figshare.com/files/35078602" -o "$RAW_DIR/gardner_grid.zip"
  unzip -j -q -o "$RAW_DIR/gardner_grid.zip" "*rat_r_day1_grid_modules_1_2_3.npz" -d "$RAW_DIR/"
  rm -f "$RAW_DIR/gardner_grid.zip"
fi

echo "[2/3] Downloading Steinmetz et al. (Nature 2019) Mouse VISp + LGd Neuropixels (OSF/Figshare 9598406)..."
if [ ! -f "$RAW_DIR/steinmetz_part0.npz" ]; then
  curl -sL "https://osf.io/agvxh/download" -o "$RAW_DIR/steinmetz_part0.npz"
fi

echo "[3/3] Downloading Alleman et al. (PNAS 2024) Macaque 2-Item Retro-Cue WM Sessions (Figshare 26380597)..."
IDS=("47952946" "47952919" "47952973" "47952967" "47953000")
for i in "${!IDS[@]}"; do
  OUT="$RAW_DIR/alleman_postcue_${i}.pkl"
  if [ ! -f "$OUT" ]; then
    curl -sL "https://ndownloader.figshare.com/files/${IDS[$i]}" -o "$OUT"
  fi
done

echo "All open datasets staged in: $RAW_DIR"
