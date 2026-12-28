"""Command line options, seeds, run outputs and extra metrics for MonoGS."""
import json
import os
import random
import time

import numpy as np
import torch

from capasplat.config import SCORES
from utils.logging_utils import Log


def add_arguments(parser):
    a = parser.add_argument
    a("--method", choices=("base", "capasplat"), default="base", help="base = unmodified MonoGS mapping")
    a("--save-dir", default=None, help="exact output directory")
    a("--seed", type=int, default=0)
    a("--frames", type=int, nargs=2, default=None, metavar=("BEGIN", "END"), help="use only frames [BEGIN, END)")
    a("--refine", type=int, nargs="?", const=26000, default=None, metavar="ITERS",
      help="run the color refinement of MonoGS after SLAM and evaluate again (after_opt)")
    g = parser.add_argument_group("CapaSplat (defaults = paper)")
    g.add_argument("--capacity", type=int, default=0, help="maximum number of Gaussians (paper: 16000 TUM, 30000 ScanNet)")
    g.add_argument("--score", choices=SCORES, default="value", help="ranking used to make room; not `value` = baseline")
    g.add_argument("--lam", type=float, default=5e-6, help="cleanup threshold on the value")
    g.add_argument("--archive-topk", type=int, default=2, help="0 = no archive of past keyframes")
    g.add_argument("--no-recycle", action="store_true", help="no in-place recycling")
    g.add_argument("--gamma", type=float, default=10.0, help="margin of an exchange, E > gamma V")
    g.add_argument("--clone-age", type=int, default=2, help="keyframes during which a Gaussian counts as young")
    g.add_argument("--mature-opacity", type=float, default=0.1, help="opacity threshold for Gaussians that are not young")
    g.add_argument("--opacity-reset", action="store_true", help="keep the periodic opacity reset of MonoGS")


def configure(config, args):
    config["Run"] = dict(method=args.method, seed=args.seed, frames=args.frames)
    if args.refine is not None:
        config["Results"]["refine_iters"] = args.refine
    if args.method == "capasplat":
        from capasplat.config import CapaConfig
        config["CapaSplat"] = CapaConfig(
            capacity=args.capacity, score=args.score, lam=args.lam, archive_topk=args.archive_topk,
            recycle=not args.no_recycle, gamma=args.gamma, clone_age=args.clone_age, mature_opacity=args.mature_opacity,
            opacity_reset=args.opacity_reset, seed=args.seed).as_dict()


def seed_process(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    import open3d as o3d
    o3d.utility.random.seed(seed)


def select_frames(dataset, config):
    if config["Run"]["frames"]:
        b, e = config["Run"]["frames"]
        for name in ("color_paths", "depth_paths", "poses"):
            setattr(dataset, name, getattr(dataset, name)[b:e])
        dataset.num_imgs = len(dataset.color_paths)


class LoopClock:
    """Time of the SLAM loop without the evaluations and map exports that the frontend runs inside it."""

    def __init__(self):
        import utils.slam_frontend as sf
        self.excluded = 0.0
        sf.eval_ate, sf.save_gaussians = self._timed(sf.eval_ate), self._timed(sf.save_gaussians)
        self.t0 = self._now()

    @staticmethod
    def _now():
        torch.cuda.synchronize()
        return time.perf_counter()

    def _timed(self, fn):
        def inner(*a, **k):
            t = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                self.excluded += time.perf_counter() - t
        return inner

    def seconds(self):
        return self._now() - self.t0 - self.excluded


def _timestamp(ds, i):
    try:
        return float(os.path.splitext(os.path.basename(ds.color_paths[i]))[0])
    except Exception:  # noqa: BLE001
        return float(i)


def _c2w(R, T):
    M = np.eye(4)
    M[:3, :3] = R.detach().cpu().double().numpy()
    M[:3, 3] = T.detach().cpu().double().numpy()
    if not np.all(np.isfinite(M)):                 # invalid GT pose (ScanNet inf): row written as nan
        return np.full((4, 4), np.nan), M
    return np.linalg.inv(M), M


def _write_tum(path, rows):
    from scipy.spatial.transform import Rotation
    with open(path, "w") as f:
        for t, P in rows:
            if not np.all(np.isfinite(P)):
                f.write(f"{t:.6f}" + " nan" * 7 + "\n")
                continue
            U, _, Vt = np.linalg.svd(P[:3, :3])      # quaternion of the nearest rotation (MonoGS R may drift)
            R = U @ Vt
            if np.linalg.det(R) < 0:
                U[:, -1] *= -1
                R = U @ Vt
            q = Rotation.from_matrix(R).as_quat()
            f.write(f"{t:.6f} {P[0, 3]:.6f} {P[1, 3]:.6f} {P[2, 3]:.6f} {q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}\n")


def write_run(frontend, dataset, save_dir, total_s, loop_s):
    """Trajectories (TUM format, camera to world), keyframe ids and timing.json."""
    ids = sorted(frontend.cameras)
    pose = {i: (_timestamp(dataset, i), _c2w(frontend.cameras[i].R, frontend.cameras[i].T)[0],
                _c2w(frontend.cameras[i].R_gt, frontend.cameras[i].T_gt)[0]) for i in ids}
    kf = [i for i in frontend.kf_indices if i in pose]
    for name, sel in (("all", ids), ("kf", kf)):
        _write_tum(os.path.join(save_dir, f"traj_{name}.txt"), [(pose[i][0], pose[i][1]) for i in sel])
        _write_tum(os.path.join(save_dir, f"traj_gt_{name}.txt"), [(pose[i][0], pose[i][2]) for i in sel])
    with open(os.path.join(save_dir, "kf_indices.txt"), "w") as f:
        f.write("\n".join(map(str, kf)) + "\n")
    ms = frontend.track_ms
    with open(os.path.join(save_dir, "timing.json"), "w") as f:
        json.dump(dict(total_s=total_s, total_runtime_s=loop_s, n_frames=len(ids), n_kf=len(kf), n_tracked=len(ms),
                       ms_track_mean=float(np.mean(ms)) if ms else None, gpu_name=torch.cuda.get_device_name(0)), f, indent=1)


@torch.no_grad()
def map_metrics(frames, gaussians, dataset, save_dir, pipe, background, kf_indices, tag="", interval=5):
    """extra_metrics{tag}.json: depth L1 (cm, valid ground truth) on every fifth frame and the final number of Gaussians.
    *_fixed includes keyframes, the other value does not (frame set of eval_rendering)."""
    from gaussian_splatting.gaussian_renderer import render
    kf = {int(k) for k in kf_indices}
    rows = []
    for i in range(0, len(frames) - 1, interval):
        gt = torch.as_tensor(np.asarray(dataset[i][1]), dtype=torch.float32, device="cuda")
        valid = gt > 0.01
        if bool(valid.any()):
            d = render(frames[i], gaussians, pipe, background)["depth"][0]
            rows.append((i in kf, 100.0 * float((d - gt).abs()[valid].mean())))
    other = [v for k, v in rows if not k]
    out = dict(depth_l1_cm=float(np.mean(other)) if other else None, depth_l1_cm_fixed=float(np.mean([v for _, v in rows])),
               n_eval_frames_fixed=len(rows), N_final=int(gaussians.get_xyz.shape[0]))
    with open(os.path.join(save_dir, f"extra_metrics{tag}.json"), "w") as f:
        json.dump(out, f, indent=1)
    Log(f"depth L1 {out['depth_l1_cm_fixed']:.2f} cm, {out['N_final']} Gaussians", tag="Eval")
