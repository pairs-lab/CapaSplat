#!/usr/bin/env bash
# Run one method on one scene with MonoGS.
# usage: scripts/run_monogs.sh SCENE METHOD OUT_DIR [extra slam.py options]
#   SCENE   fr1_desk fr2_xyz fr3_office scene0000_00 scene0059_00 scene0106_00 scene0169_00 scene0181_00 scene0207_00
#   METHOD  base capasplat lightgaussian pup, or an ablation row: cap cap_dc cap_dc_v cap_dc_v_a
#   CAPACITY=N overrides the capacity of the paper (16000 on TUM, 30000 on ScanNet)
set -euo pipefail
[ $# -ge 3 ] || { sed -n 2,6p "$0"; exit 2; }
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
scene=$1 method=$2 out="$(realpath -m "$3")"; shift 3
case $scene in scene*) set_=scannet cap=${CAPACITY:-30000};; *) set_=tum cap=${CAPACITY:-16000};; esac
capa=(--method capasplat --capacity "$cap")
case $method in
  base)          args=(--method base);;
  capasplat)     args=("${capa[@]}");;
  lightgaussian|pup) args=("${capa[@]}" --score "$method");;
  cap)           args=("${capa[@]}" --score opacity --clone-age 99999 --mature-opacity 0.005 --opacity-reset);;
  cap_dc)        args=("${capa[@]}" --score opacity --mature-opacity 0.3);;
  cap_dc_v)      args=("${capa[@]}" --archive-topk 0 --no-recycle);;
  cap_dc_v_a)    args=("${capa[@]}" --no-recycle);;
  *) echo "unknown method $method"; exit 2;;
esac
cd "$ROOT/backbones/MonoGS"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" MPLBACKEND=Agg
exec python slam.py --config "../../configs/monogs/$set_/$scene.yaml" --save-dir "$out" "${args[@]}" "$@"
