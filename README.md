<div align="center">

# CapaSplat

### Capacity-Bounded 3D Gaussian Splatting SLAM via Value-Error Recycling

Anonymous authors · *Paper under review*

![CUDA 12.8](https://img.shields.io/badge/CUDA-12.8-76B900)
![PyTorch 2.7.1](https://img.shields.io/badge/PyTorch-2.7.1-orange)
![Python 3.10](https://img.shields.io/badge/Python-3.10-green)

<!-- TODO: overview figure, media/overview.png -->

</div>

CapaSplat is a plug-in map manager for RGB-D Gaussian Splatting SLAM. It keeps the map near a set number of Gaussians and decides how this capacity is spent. The tracker, the keyframe selection, the losses and the point initialization of the backbone do not change. This repository contains the method, its integration into [MonoGS](https://github.com/muskie82/MonoGS) and [SplaTAM](https://github.com/spla-tam/SplaTAM), and the results of the paper.

## Contents
1. [Highlights](#1-highlights)
2. [Installation](#2-installation)
3. [Data](#3-data)
4. [Run](#4-run)
5. [Configuration](#5-configuration)
6. [Results](#6-results)
7. [Code structure](#7-code-structure)
8. [Acknowledgements](#8-acknowledgements)

## 1. Highlights
- **Value in the unit of the loss.** The value of a Gaussian is the exact increase of the mapping loss when it is removed. One CUDA pass measures it for every Gaussian of the window.
- **Archive of past views.** Each Gaussian keeps its two largest contributions to keyframes that left the window, so local decisions do not erase earlier regions.
- **Room for new observations.** When a keyframe would exceed the capacity, the Gaussians with the lowest value leave first.
- **In-place recycling.** Gaussians with a high attributed error are split, and the second child takes the slot of a Gaussian with a low value. The size of the map does not change.

## 2. Installation
Requirements: Linux, an NVIDIA GPU, the CUDA 12.8 toolkit with `nvcc`, and a C++ compiler that `nvcc` accepts (gcc 13 works).

**Clone and set up the backbones.** `setup.sh` fetches the two submodules (MonoGS at commit `6c9254c`, SplaTAM at commit `da6bbcd`) and applies the patches in `backbones/patches/`. It is safe to run again.
```bash
git clone https://github.com/pairs-lab/CapaSplat.git && cd CapaSplat
bash backbones/setup.sh
```

**Python environments.** The two backbones use rasterizers with the same package name, so each one needs its own Python 3.10 environment.

MonoGS:
```bash
pip install -r requirements/monogs.txt
pip install --no-build-isolation backbones/MonoGS/submodules/simple-knn backbones/MonoGS/submodules/diff-gaussian-rasterization
```
SplaTAM:
```bash
pip install -r requirements/splatam.txt
pip install --no-build-isolation git+https://github.com/JonathonLuiten/diff-gaussian-rasterization-w-depth.git@cb65e4b86bc3bd8ed42174b72a62e8d3a3a71110
```

**Check.** The CapaSplat kernels compile on first use, which takes a few minutes per backbone. The second test deletes Gaussians one by one, renders again, and compares the measured loss change with the predicted value.
```bash
python tests/test_capacity.py
python tests/test_removal_loss.py
```

## 3. Data
`setup.sh` creates `data/monogs` and `data/splatam`. Links to an existing copy work.

| Dataset | MonoGS | SplaTAM |
|---|---|---|
| [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) | `data/monogs/tum/rgbd_dataset_*` | `data/splatam/TUM_RGBD/rgbd_dataset_*` |
| [ScanNet](http://www.scan-net.org) | `data/monogs/scannet/<scene>` | `data/splatam/scannet/<scene>` |

ScanNet comes as `.sens` files. Convert each one for the backbone that you use:
```bash
python scripts/prepare_scannet.py scene0059_00.sens data/monogs/scannet/scene0059_00
python scripts/prepare_scannet_splatam.py scene0059_00.sens data/splatam/scannet/scene0059_00
```

## 4. Run
One run of MonoGS with CapaSplat on TUM fr1/desk, with the final color refinement of MonoGS:
```bash
scripts/run_monogs.sh fr1_desk capasplat outputs/fr1_desk --refine
```
Outputs: `psnr/before_opt/` and `psnr/after_opt/` (rendering metrics before and after the refinement), `traj_kf.txt` (keyframe trajectory), `timing.json`, `backend_summary.json` (peak memory), `capasplat.jsonl` (every decision of the method) and `point_cloud/` (the map).

One run of SplaTAM with CapaSplat; the metrics go to `summary.json`:
```bash
scripts/run_splatam.sh freiburg1_desk capasplat outputs/splatam_fr1_desk
```

All runs behind one table of the paper:
```bash
scripts/reproduce.sh scannet outputs/scannet        # or: tum, ablation, splatam
```

| Method name | Backbone | Meaning |
|---|---|---|
| `base` | both | The original backbone |
| `capasplat` | both | The full method |
| `lightgaussian`, `pup` | MonoGS | The same capacity, with the scores of LightGaussian or PUP 3D-GS |
| `cap`, `cap_dc`, `cap_dc_v`, `cap_dc_v_a` | MonoGS | The rows of the ablation |

> MonoGS runs in single-thread mode here: the mapping of a keyframe ends before tracking continues. Measure time and memory with one run at a time.

## 5. Configuration
The variable `CAPACITY` sets the maximum number of Gaussians. The defaults are the values of the paper:

| | TUM RGB-D | ScanNet |
|---|---:|---:|
| MonoGS | 16,000 | 30,000 |
| SplaTAM | 500,000 | 1,200,000 |

```bash
CAPACITY=12000 scripts/run_monogs.sh fr1_desk capasplat outputs/fr1_desk_12k
```

## 6. Results
MonoGS as the backbone, average of 6 ScanNet and 3 TUM RGB-D sequences. All pruning methods share the same capacity.

| | ScanNet: #G (k) ↓ | ATE (cm) ↓ | PSNR (dB) ↑ | LPIPS ↓ | TUM: #G (k) ↓ | ATE (cm) ↓ | PSNR (dB) ↑ | LPIPS ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MonoGS | 61.7 | 12.62 | 24.87 | 0.333 | 30.5 | 1.62 | 24.39 | 0.233 |
| + LightGaussian | 28.8 | 15.87 | 24.63 | 0.337 | 14.0 | 1.47 | 23.78 | 0.251 |
| + PUP 3D-GS | 28.4 | 15.77 | 24.36 | 0.350 | 14.3 | 1.55 | 23.65 | 0.262 |
| **+ CapaSplat** | 28.4 | 11.76 | 25.33 | 0.313 | 13.6 | 1.55 | 24.17 | 0.239 |

SplaTAM, memory and speed, the ablation and per-scene numbers are in [`results/`](results/README.md).

## 7. Code structure
```
capasplat/           the method
  scoring.py           value, attributed error, archive and cleanup rule
  capacity.py          what to evict, what to recycle, and when
  config.py            every setting, with the values of the paper
  cuda/                CUDA kernels, compiled on first use
  monogs/  splatam/    adapters: loss coefficients, render, edits of the map
  baselines.py         scores of LightGaussian and PUP 3D-GS
backbones/           MonoGS and SplaTAM (git submodules)
  patches/             the calls to CapaSplat, as patches on the original code
  setup.sh             fetches the submodules and applies the patches
configs/             scene settings for both backbones
scripts/             run, reproduce and data scripts
results/             raw metrics, manifest.csv, tables and figures
tests/               checks that need no dataset
```

## 8. Acknowledgements
CapaSplat builds on [MonoGS](https://github.com/muskie82/MonoGS), [SplaTAM](https://github.com/spla-tam/SplaTAM) and the [differentiable Gaussian rasterizer](https://github.com/rmurai0610/diff-gaussian-rasterization-w-pose) of 3D Gaussian Splatting. The baselines follow [LightGaussian](https://github.com/VITA-Group/LightGaussian) and [PUP 3D-GS](https://github.com/j-alex-hanson/gaussian-splatting-pup). The evaluation uses [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset), [ScanNet](http://www.scan-net.org) and [evo](https://github.com/MichaelGrupp/evo). We thank the authors.
