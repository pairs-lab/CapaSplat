#!/usr/bin/env bash
# All runs behind one table of the paper, one after another. Finished runs are skipped.
# usage: scripts/reproduce.sh scannet|tum|ablation|splatam OUT_DIR
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; out=${2:?output folder}
run() {  # script, scene, method, options
  local d="$out/$2__$3"
  [ -e "$d/.done" ] && return
  "$here/$1" "$2" "$3" "$d" "${@:4}" && touch "$d/.done"
}
case $1 in
  scannet)  for s in 0000 0059 0106 0169 0181 0207; do for m in base lightgaussian pup capasplat; do run run_monogs.sh scene${s}_00 $m --refine; done; done;;
  tum)      for s in fr1_desk fr2_xyz fr3_office; do for m in base lightgaussian pup capasplat; do run run_monogs.sh $s $m --refine; done; done;;
  ablation) for m in base cap cap_dc cap_dc_v cap_dc_v_a capasplat; do run run_monogs.sh fr1_desk $m; done;;
  splatam)  for s in freiburg1_desk freiburg3_long_office_household scene0059_00 scene0207_00; do for m in base capasplat; do run run_splatam.sh $s $m; done; done;;
  *) sed -n 2,3p "$0"; exit 2;;
esac
