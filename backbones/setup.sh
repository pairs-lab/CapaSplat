#!/usr/bin/env bash
# Fetch the two backbones at their pinned commits and apply the CapaSplat patches. Safe to run again.
set -euo pipefail
cd "$(dirname "$0")/.."
git submodule update --init backbones/MonoGS backbones/SplaTAM
git -C backbones/MonoGS submodule update --init --recursive
apply() {  # folder, patch
  if git -C "$1" apply --reverse --check "$PWD/backbones/patches/$2" 2>/dev/null; then echo "$2: already applied"
  else git -C "$1" apply "$PWD/backbones/patches/$2"; echo "$2: applied"; fi
}
apply backbones/MonoGS monogs.patch
apply backbones/MonoGS/submodules/diff-gaussian-rasterization rasterizer.patch
apply backbones/MonoGS/submodules/simple-knn simple-knn.patch
apply backbones/SplaTAM splatam.patch
mkdir -p data/monogs data/splatam
[ -e backbones/MonoGS/datasets ] || ln -s ../../data/monogs backbones/MonoGS/datasets
[ -e backbones/SplaTAM/data ] || ln -s ../../data/splatam backbones/SplaTAM/data
