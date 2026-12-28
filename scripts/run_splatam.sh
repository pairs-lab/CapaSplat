#!/usr/bin/env bash
# Run SplaTAM, with or without CapaSplat, and write RUN_DIR/summary.json.
# usage: scripts/run_splatam.sh SCENE METHOD RUN_DIR
#   SCENE   freiburg1_desk freiburg2_xyz freiburg3_long_office_household scene0000_00 scene0059_00 ... scene0207_00
#   METHOD  base capasplat
#   CAPACITY=N overrides the capacity of the paper (500000 on TUM, 1200000 on ScanNet); END=N uses the first N frames
set -euo pipefail
[ $# -eq 3 ] || { sed -n 2,6p "$0"; exit 2; }
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
run="$(realpath -m "$3")"
case $1 in scene*) cfg=scannet cap=${CAPACITY:-1200000};; *) cfg=tum cap=${CAPACITY:-500000};; esac
case $2 in base) cap=0;; capasplat) ;; *) echo "unknown method $2"; exit 2;; esac
export SCENE=$1 CAPACITY=$cap OUT_DIR="$(dirname "$run")" RUN_NAME="$(basename "$run")"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" MPLBACKEND=Agg
cd "$ROOT/backbones/SplaTAM"
python scripts/splatam.py "$ROOT/configs/splatam/$cfg.py"
python "$ROOT/scripts/summarize_splatam.py" "$run"
