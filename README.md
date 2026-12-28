<p align="center">

  <h1 align="center">CapaSplat: Capacity-Bounded 3D Gaussian Splatting SLAM<br>via Value-Error Recycling</h1>
  <p align="center">
    <strong>Anonymous Authors</strong>
  </p>
  <p align="center"><strong>In preparation for IEEE MultiMedia, 2026</strong></p>
  <h3 align="center">Paper (coming soon) | <a href="#results">Results</a> | <a href="#data">Data</a></h3>
  <p align="center">
    <img src="https://img.shields.io/badge/Python-3.10-green" alt="Python 3.10">
    <img src="https://img.shields.io/badge/PyTorch-2.7.1-orange" alt="PyTorch 2.7.1">
    <img src="https://img.shields.io/badge/CUDA-12.8-76B900" alt="CUDA 12.8">
  </p>
</p>
<p align="center">
    <img src="./media/overview.png" alt="Overview of CapaSplat" width="100%">
</p>

<p align="center">
CapaSplat holds a Gaussian map near a fixed capacity and decides how to spend it.
</p>
<br>

<!-- TABLE OF CONTENTS -->
<details open="open" style='padding: 10px; border-radius:5px 30px 30px 5px; border-style: solid; border-width: 1px;'>
  <summary>Table of Contents</summary>
  <ol>
    <li><a href="#overview">Overview</a></li>
    <li><a href="#installation">Installation</a></li>
    <li><a href="#data">Data</a></li>
    <li><a href="#quick-start">Quick start</a></li>
    <li><a href="#reproduce-the-paper">Reproduce the paper</a></li>
    <li><a href="#results">Results</a></li>
    <li><a href="#repository-structure">Repository structure</a></li>
    <li><a href="#license">License</a></li>
    <li><a href="#acknowledgement">Acknowledgement</a></li>
    <li><a href="#citation">Citation</a></li>
    <li><a href="#contact">Contact</a></li>
  </ol>
</details>

## Overview

CapaSplat is a plug-in map manager for RGB-D Gaussian Splatting SLAM. The tracker, the keyframe selection, the losses and
the point initialization of the backbone do not change. It is integrated into
[MonoGS](https://github.com/muskie82/MonoGS) and [SplaTAM](https://github.com/spla-tam/SplaTAM).

- **Value in the unit of the loss.** The value of a Gaussian is the increase of the mapping loss when it is removed. One
  CUDA pass over the window measures it for every Gaussian that the window shows.
- **Archive of past views.** Each Gaussian keeps its two largest contributions to keyframes that left the window, so local
  decisions do not erase earlier regions.
- **Room for new observations.** When a keyframe would exceed the capacity, the Gaussians with the lowest value leave first.
- **In-place recycling.** Gaussians with a high attributed error are split, and the second child takes the slot of a
  Gaussian with a low value. The size of the map does not change.

## Installation

CapaSplat needs Linux, an NVIDIA GPU, the CUDA 12.8 toolkit with `nvcc`, and a C++ compiler that `nvcc` accepts (gcc 13
works).

1. Clone the repository and set up the backbones. The script fetches MonoGS (`6c9254c`) and SplaTAM (`da6bbcd`) and applies
   the patches in [backbones/patches](backbones/patches). It is safe to run again.
   ```bash
   git clone https://github.com/pairs-lab/CapaSplat.git && cd CapaSplat
   bash backbones/setup.sh
   ```

2. Create one Python 3.10 environment per backbone, because the two rasterizers share a package name.

   For MonoGS
   ```bash
   pip install -r requirements/monogs.txt
   pip install --no-build-isolation backbones/MonoGS/submodules/simple-knn backbones/MonoGS/submodules/diff-gaussian-rasterization
   ```

   For SplaTAM
   ```bash
   pip install -r requirements/splatam.txt
   pip install --no-build-isolation git+https://github.com/JonathonLuiten/diff-gaussian-rasterization-w-depth.git@cb65e4b86bc3bd8ed42174b72a62e8d3a3a71110
   ```

3. Check the installation. No dataset is needed. The kernels compile on first use, which takes a few minutes per backbone.
   ```bash
   python tests/test_capacity.py       # rules of the archive and of the settings
   python tests/test_removal_loss.py   # value against the loss measured by deleting each Gaussian and rendering again
   ```

## Data

`setup.sh` creates `data/monogs` and `data/splatam`. Links to an existing copy work.

| Dataset | MonoGS | SplaTAM |
|---|---|---|
| [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) | `data/monogs/tum/rgbd_dataset_*` | `data/splatam/TUM_RGBD/rgbd_dataset_*` |
| [ScanNet](http://www.scan-net.org) | `data/monogs/scannet/<scene>` | `data/splatam/scannet/<scene>` |

ScanNet comes as `.sens` files. Convert each one for the backbone that you use.
```bash
python scripts/prepare_scannet.py scene0059_00.sens data/monogs/scannet/scene0059_00
python scripts/prepare_scannet_splatam.py scene0059_00.sens data/splatam/scannet/scene0059_00
```

## Quick start

```bash
# MonoGS on TUM fr1/desk, with its final color refinement
scripts/run_monogs.sh fr1_desk capasplat outputs/fr1_desk --refine

# SplaTAM on the same sequence, metrics in summary.json
scripts/run_splatam.sh freiburg1_desk capasplat outputs/splatam_fr1_desk

# another capacity
CAPACITY=12000 scripts/run_monogs.sh fr1_desk capasplat outputs/fr1_desk_12k
```

The capacity is the only setting to choose. The defaults are those of the paper.

| Capacity (Gaussians) | TUM RGB-D | ScanNet |
|---|---:|---:|
| MonoGS | 16,000 | 30,000 |
| SplaTAM | 500,000 | 1,200,000 |

<details>
<summary>Outputs of a MonoGS run</summary>

| File | Content |
|---|---|
| `psnr/before_opt/`, `psnr/after_opt/` | Rendering metrics before and after the color refinement |
| `extra_metrics.json` | Depth error and final number of Gaussians |
| `traj_kf.txt`, `traj_gt_kf.txt` | Estimated and true keyframe trajectory |
| `timing.json`, `backend_summary.json` | Runtime and peak memory |
| `capasplat.jsonl` | Every decision of the method |
| `point_cloud/` | The map |

</details>

<details>
<summary>Other settings, with the symbols of the paper</summary>

All settings are in [config.py](capasplat/config.py). The options below belong to `slam.py` of MonoGS and can be appended to
`scripts/run_monogs.sh`.

| Setting | Symbol | Default | Option |
|---|---|---:|---|
| Cleanup threshold | &tau; | 5e-6 (MonoGS), 1.448e-8 (SplaTAM) | `--lam` |
| Contributions in the archive | k | 2 | `--archive-topk` |
| Margin of an exchange | &gamma; | 10 | `--gamma` |
| Weight of the opacity term | &beta; | 0.15 | |
| Exchanges per step | | 1.5% of the capacity | |
| Opacity threshold of mature Gaussians | | 0.1 | `--mature-opacity` |

</details>

## Reproduce the paper

```bash
# all runs of one table, also with tum, ablation or splatam. Finished runs are skipped
scripts/reproduce.sh scannet outputs/scannet

# tables of the paper from the raw metrics in results/raw, no GPU needed
python results/tables/make_tables.py
```

| Method name | Backbone | Meaning |
|---|---|---|
| `base` | both | The original backbone |
| `capasplat` | both | The full method |
| `lightgaussian`, `pup` | MonoGS | The same capacity, with the scores of LightGaussian or PUP 3D-GS |
| `cap`, `cap_dc`, `cap_dc_v`, `cap_dc_v_a` | MonoGS | The rows of the ablation |

MonoGS runs in single-thread mode, so tracking waits until the mapping of a keyframe ends. Measure time and memory with one
run at a time.

## Results

Every value comes from one run per sequence. Best values are bold. The ablation is in
[tables.md](results/tables/tables.md), per-scene numbers are in [tables.tex](results/tables/tables.tex), and the raw metrics
and the GPU of each run are in [results/](results/README.md).

### Quality at equal capacity (MonoGS)

| ScanNet, 6 scenes, capacity 30k | Gaussians (k) &darr; | ATE (cm) &darr; | PSNR (dB) &uarr; | SSIM &uarr; | LPIPS &darr; | Depth error (cm) &darr; |
|---|---:|---:|---:|---:|---:|---:|
| MonoGS | 61.7 | 12.62 | 24.87 | 0.839 | 0.333 | 14.43 |
| + LightGaussian | 28.8 | 15.87 | 24.63 | 0.837 | 0.337 | 11.50 |
| + PUP 3D-GS | **28.4** | 15.77 | 24.36 | 0.831 | 0.350 | 20.58 |
| **+ CapaSplat (ours)** | **28.4** | **11.76** | **25.33** | **0.847** | **0.313** | **10.83** |

| TUM RGB-D, 3 sequences, capacity 16k | Gaussians (k) &darr; | ATE (cm) &darr; | PSNR (dB) &uarr; | SSIM &uarr; | LPIPS &darr; | Depth error (cm) &darr; |
|---|---:|---:|---:|---:|---:|---:|
| MonoGS | 30.5 | 1.62 | **24.39** | **0.804** | **0.233** | **6.07** |
| + LightGaussian | 14.0 | **1.47** | 23.78 | 0.795 | 0.251 | 14.44 |
| + PUP 3D-GS | 14.3 | 1.55 | 23.65 | 0.791 | 0.262 | 19.99 |
| **+ CapaSplat (ours)** | **13.6** | 1.55 | 24.17 | 0.803 | 0.239 | 6.71 |

The image metrics are measured after the color refinement and the depth error before it, both on every fifth frame. ATE is
the RMSE over keyframes.

<p align="center">
    <img src="./media/qualitative.png" alt="Rendered views of three scenes with the number of Gaussians and the PSNR" width="100%">
</p>

### A second backbone (SplaTAM)

| Average of 4 sequences | Gaussians (k) &darr; | ATE (cm) &darr; | PSNR (dB) &uarr; | MS-SSIM &uarr; | LPIPS &darr; | Depth error (cm) &darr; |
|---|---:|---:|---:|---:|---:|---:|
| SplaTAM | 1845 | 5.03 | **20.88** | **0.814** | **0.251** | **5.00** |
| **+ CapaSplat (ours)** | **848** | **4.86** | 20.85 | **0.814** | 0.257 | 5.69 |

### Memory and speed (MonoGS)

| ScanNet 0000, 5578 frames, RTX 2000 Ada | Gaussians (k) &darr; | Map (MB) &darr; | Mapping memory (GB) &darr; | Tracking rate (Hz) &uarr; | Runtime (min) &darr; |
|---|---:|---:|---:|---:|---:|
| MonoGS | 66.4 | 4.52 | 1.74 | 2.72 | 101.9 |
| + LightGaussian | 29.1 | 1.98 | **0.70** | **3.01** | 94.6 |
| **+ CapaSplat (ours)** | **28.9** | **1.96** | 0.73 | **3.01** | **92.0** |

The tracking rate counts tracking alone. With mapping, CapaSplat on MonoGS processes 0.4 to 1.4 frames per second.

### Known limits

- The capacity is set by hand. On fr2/xyz the map hardly reaches it, and CapaSplat has the lowest PSNR of the four versions.
- A smaller map can have less accurate depth, as on fr3/office (12.6 cm against 9.8 cm of MonoGS) and on all four SplaTAM
  sequences.
- MonoGS renders the scenes 0181 and 0207 better, and CapaSplat has the highest ATE on scene 0000.

## Repository structure

| Module | Contents |
|---|---|
| [capasplat/scoring.py](capasplat/scoring.py) | Value, attributed error, archive and cleanup rule |
| [capasplat/capacity.py](capasplat/capacity.py) | What to evict, what to recycle, and when |
| [capasplat/config.py](capasplat/config.py) | Every setting, with the values of the paper |
| [capasplat/cuda/](capasplat/cuda) | CUDA kernels, compiled on first use |
| [capasplat/monogs/](capasplat/monogs), [capasplat/splatam/](capasplat/splatam) | Adapters with the loss coefficients, the render and the edits of the map |
| [capasplat/baselines.py](capasplat/baselines.py) | Scores of LightGaussian and PUP 3D-GS |

```
backbones/      MonoGS and SplaTAM (git submodules), the patches that call CapaSplat, and setup.sh
configs/        scene settings for both backbones
scripts/        run, reproduce and data scripts
results/        raw metrics, manifest.csv, tables and figures
tests/          checks that need no dataset
media/          figures of this README
```

## License

The backbones and the rasterizers keep their own licenses. [MonoGS](https://github.com/muskie82/MonoGS/blob/main/LICENSE.md)
and the [Gaussian rasterizer](https://github.com/rmurai0610/diff-gaussian-rasterization-w-pose/blob/main/LICENSE.md) allow
research use only, and [SplaTAM](https://github.com/spla-tam/SplaTAM/blob/main/LICENSE) uses the BSD 3-Clause License.

## Acknowledgement

CapaSplat builds on [MonoGS](https://github.com/muskie82/MonoGS), [SplaTAM](https://github.com/spla-tam/SplaTAM) and the
[differentiable Gaussian rasterizer](https://github.com/rmurai0610/diff-gaussian-rasterization-w-pose) of 3D Gaussian
Splatting. The baselines follow [LightGaussian](https://github.com/VITA-Group/LightGaussian) and
[PUP 3D-GS](https://github.com/j-alex-hanson/gaussian-splatting-pup). The evaluation uses
[TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset), [ScanNet](http://www.scan-net.org) and
[evo](https://github.com/MichaelGrupp/evo). Thanks to all authors for making their code and data public.

## Citation

If you find this work useful, please cite
```bibtex
@misc{capasplat2026,
  title  = {CapaSplat: Capacity-Bounded 3D Gaussian Splatting SLAM via Value-Error Recycling},
  author = {Anonymous},
  note   = {In preparation for IEEE MultiMedia},
  year   = {2026}
}
```

## Contact

Please open a [GitHub issue](https://github.com/pairs-lab/CapaSplat/issues) for questions, comments and bug reports.
