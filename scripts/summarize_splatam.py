"""Metrics of a finished SplaTAM run -> RUN_DIR/summary.json (no GPU).

ATE: rigid alignment without scale, frames without a valid ground-truth pose are dropped.
  ate_c2w_rmse_cm : RMSE of the camera centers over all frames (the value in the paper)
  ate_w2c_mean_cm : the number printed by SplaTAM, the mean error of the world-to-camera translations
Rendering: mean of the per-frame files that SplaTAM writes in RUN_DIR/eval (every fifth frame; SSIM is MS-SSIM).
usage: python scripts/summarize_splatam.py RUN_DIR
"""
import json
import os
import sys

import numpy as np


def quat_to_rot(q):  # (w, x, y, z)
    q = q / np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def align_err(gt, est):
    """gt, est: (n, 3). Rigid alignment of est onto gt (same as SplaTAM align, which maps model=gt onto data=est;
    the residual norms are identical either way for a rigid fit). Returns per-frame error (n,)."""
    mu_g, mu_e = gt.mean(0), est.mean(0)
    W = (gt - mu_g).T @ (est - mu_e)
    U, _, Vt = np.linalg.svd(W.T)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt  # maps gt frame -> est frame
    gt_al = (R @ gt.T).T + (mu_e - R @ mu_g)
    return np.linalg.norm(gt_al - est, axis=1)


def ate(params):
    q, t = params["cam_unnorm_rots"][0].astype(np.float64), params["cam_trans"][0].astype(np.float64)
    gt = params["gt_w2c_all_frames"].astype(np.float64)
    est = np.tile(np.eye(4), (t.shape[-1], 1, 1))
    for i in range(len(est)):
        est[i, :3, :3], est[i, :3, 3] = quat_to_rot(q[:, i]), t[:, i]
    ok = np.isfinite(gt).all(axis=(1, 2))
    gt, est = gt[ok], est[ok]
    center = align_err(np.linalg.inv(gt)[:, :3, 3], np.linalg.inv(est)[:, :3, 3])
    return dict(ate_c2w_rmse_cm=100 * float(np.sqrt((center ** 2).mean())),
                ate_w2c_mean_cm=100 * float(align_err(gt[:, :3, 3], est[:, :3, 3]).mean()))


def main(run):
    out = json.load(open(os.path.join(run, "run.json")))
    out.update(ate(np.load(os.path.join(run, "params.npz"))))
    for key, name, k in (("psnr", "psnr", 1), ("ssim", "ssim", 1), ("lpips", "lpips", 1), ("depth_l1_cm", "l1", 100)):
        out[key] = k * float(np.loadtxt(os.path.join(run, "eval", name + ".txt")).mean())
    json.dump(out, open(os.path.join(run, "summary.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
