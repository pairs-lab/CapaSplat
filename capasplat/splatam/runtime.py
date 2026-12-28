"""Run bookkeeping for SplaTAM: per-keyframe log, run summary, keyframes in CPU memory, invalid ScanNet poses."""
import json
import os
import time

import torch


class RunLog:
    """Writes timeseries.jsonl (one line per keyframe) and run.json. total_runtime_s covers the frame loop only."""

    def __init__(self, run_dir):
        self.dir = run_dir
        self.path = os.path.join(run_dir, "timeseries.jsonl")
        open(self.path, "w").close()
        torch.cuda.reset_peak_memory_stats()

    @staticmethod
    def _now():
        torch.cuda.synchronize()
        return time.perf_counter()

    def start(self):
        self.t0 = self._now()

    def keyframe(self, frame, n):
        row = dict(frame=int(frame), num_gaussians=int(n), vram_gb=torch.cuda.memory_allocated() / 1024 ** 3)
        with open(self.path, "a") as f:
            f.write(json.dumps(row) + "\n")

    def stop(self, frames, n, settings):
        out = dict(num_frames=int(frames), num_gaussians_final=int(n), total_runtime_s=self._now() - self.t0,
                   peak_vram_gb=torch.cuda.max_memory_allocated() / 1024 ** 3, gpu_name=torch.cuda.get_device_name(0),
                   capasplat=settings)
        with open(os.path.join(self.dir, "run.json"), "w") as f:
            json.dump(out, f, indent=1)


def pack_keyframe(time_idx, w2c, color, depth, offload):
    """offload=True keeps the images in CPU memory (uint8 color, float16 depth). Used for ScanNet."""
    if not offload:
        return {"id": time_idx, "est_w2c": w2c, "color": color, "depth": depth}
    return {"id": time_idx, "est_w2c": w2c.detach(), "color": (color.detach().clamp(0, 1) * 255.0).round().to(torch.uint8).cpu(),
            "depth": depth.detach().to(torch.float16).cpu()}


def load_keyframe(kf):
    if kf["color"].dtype != torch.uint8:
        return kf["color"], kf["depth"]
    return kf["color"].cuda().float().div_(255.0), kf["depth"].cuda().float()


def safe_inverse(pose):
    """ScanNet has frames without a valid pose: NaN instead of an exception."""
    return torch.linalg.inv(pose) if torch.isfinite(pose).all() else torch.full_like(pose, float("nan"))
