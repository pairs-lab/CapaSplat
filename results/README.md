# Results

| File | Content |
|---|---|
| `manifest.csv` | One line per run: tables that use it, method, capacity, commit, GPU |
| `raw/<backbone>/<scene>/<method>/` | Metrics, keyframe trajectories and settings of the run |
| `tables/make_tables.py` | Reads `raw/` and writes `tables.tex` (the tables of the paper) and `tables.md` |
| `figures/` | Figures of the paper |

All tables with their averages: [`tables/tables.md`](tables/tables.md). Per-scene numbers: [`tables/tables.tex`](tables/tables.tex). Build both again with `python results/tables/make_tables.py`.

- MonoGS: ATE is the RMSE over keyframes, and the rendering metrics use every fifth frame after the color refinement. SplaTAM: ATE is the RMSE over all frames.
- In the ablation, the row with density control uses an opacity threshold of 0.3. The rows below it use 0.1.
- On fr2/xyz the capacity of 16k is almost never reached.
- `refined_separately = yes` in the manifest: the color refinement ran on the saved map, after SLAM. `--refine` runs the same loop inside SLAM.

## Origin of the runs

The runs were made with the development version of this code; `manifest.csv` gives the commit of each run. Four baseline runs have
no recorded commit. This repository keeps only the final method. On saved maps of fr1/desk, each step gives the same result as the
development version up to floating-point rounding of the GPU. The `config.yml` files of the runs use the old option names:

| Old name (`V6:` block) | Name here |
|---|---|
| `ncap` | `capacity` |
| `reloc_src: k1 / opa / lightgs / pup` | `score: value / opacity / lightgaussian / pup` |
| `reloc_target: nat_ve / native` | `recycle: true / false` |
| `lambda`, `l_arch_topk`, `cov_w` | `lam`, `archive_topk`, `cov_weight` |
| `clone_max_age`, `mature_opa_min`, `no_reset` | `clone_age`, `mature_opacity`, `not opacity_reset` |
| `ve_gamma`, `ve_split_cap`, `k_step`, `start_kf` | `gamma`, `recycle_frac`, `cleanup_every`, `first_keyframe` |
| `eps`, `hole_w`, `pd_*`, `k3_track`, `no_k3`, `rect` | not used by these runs or fixed |
