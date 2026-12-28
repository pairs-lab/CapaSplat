"""The value of a Gaussian must equal the loss change measured by deleting it and rendering again (needs a CUDA GPU).

A random scene, no dataset. Both builds of the kernel are tested: MonoGS (no ray tail) and SplaTAM (ray tail).
usage: python tests/test_removal_loss.py
"""
import math
import os
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from capasplat import cuda  # noqa: E402

H, W, F = 120, 160, 140.0


def scene(n, opacity, seed=0):
    r = torch.Generator(device="cuda").manual_seed(seed)
    rand = lambda *s: torch.rand(*s, generator=r, device="cuda")  # noqa: E731
    z = 1.0 + 2.0 * rand(n)
    xyz = torch.stack([(rand(n) - 0.5) * z * W / F, (rand(n) - 0.5) * z * H / F, z], 1)
    q = torch.nn.functional.normalize(rand(n, 4) - 0.5)
    return dict(xyz=xyz, colors=rand(n, 3), opacity=opacity * rand(n, 1), scale=0.02 + 0.08 * rand(n, 3), q=q)


def camera():
    n, f = 0.01, 100.0
    P = torch.tensor([[2 * F / W, 0, 0, 0], [0, 2 * F / H, 0, 0], [0, 0, f / (f - n), -f * n / (f - n)], [0, 0, 1, 0]],
                     device="cuda", dtype=torch.float32).T.contiguous()
    eye = torch.eye(4, device="cuda")
    return SimpleNamespace(image_height=H, image_width=W, FoVx=2 * math.atan(W / (2 * F)), FoVy=2 * math.atan(H / (2 * F)),
                           world_view_transform=eye, projection_matrix=P, full_proj_transform=P,
                           camera_center=torch.zeros(3, device="cuda"))


def render(ext, cam, s, keep=None):
    s = s if keep is None else {k: v[keep].contiguous() for k, v in s.items()}
    sh = ((s["colors"] - 0.5) / 0.28209479177387814).unsqueeze(1)
    g = SimpleNamespace(get_xyz=s["xyz"], get_opacity=s["opacity"], get_scaling=s["scale"], get_rotation=s["q"],
                        get_features=sh, active_sh_degree=0)
    return cuda.rasterize(ext, cam, g, torch.zeros(3, device="cuda"))


def check(ray_tail, opacity, cov=0.15, n=1500, tested=60):
    ext, cam, s = cuda.load(ray_tail), camera(), scene(1500, opacity)
    r = torch.Generator(device="cuda").manual_seed(1)
    gt = torch.rand(4, H, W, generator=r, device="cuda")
    coef = torch.cat([torch.full((3, H, W), 0.95 / (3 * H * W)), torch.full((1, H, W), 0.05 / (H * W))]).cuda()

    def loss(fw):
        L = coef.double() * (torch.cat([fw.color, fw.depth]).double() - gt.double()).abs()
        return L.sum() + cov * (1 - fw.opacity.double()).mean(), L.sum(0)
    fw = render(ext, cam, s)
    img = torch.cat([fw.color, fw.depth])
    full, per_pixel = loss(fw)
    every = torch.ones(n, dtype=torch.bool, device="cuda")
    d, e, w = cuda.value_error(ext, fw, every, img, img - gt, coef, 1.0, cov)
    assert torch.allclose(d, cuda.removal_loss(ext, fw, every, img, img - gt, coef, 1.0, cov), rtol=1e-3, atol=1e-9)
    # the attributed errors add up to the pixel loss times the rendered opacity
    total = float((per_pixel * fw.opacity[0].double()).sum())
    assert abs(float(e.double().sum()) - total) < 1e-3 * total
    ids = torch.argsort(w, descending=True)[torch.linspace(0, int((w > 1).sum()) - 1, tested).long().cuda()]
    measured = []
    for i in ids.tolist():
        keep = every.clone()
        keep[i] = False
        measured.append(float(loss(render(ext, cam, s, keep))[0] - full))
    measured, predicted = torch.tensor(measured, dtype=torch.float64), d[ids].double().cpu()
    err = (predicted - measured).abs() / measured.abs().clamp_min(1e-7)
    print(f"ray_tail={ray_tail!s:5} opacity<={opacity}: {tested} deletions, relative error median {err.median():.1e} "
          f"max {err.max():.1e}")
    return float(err.median()), float(err.max())


if __name__ == "__main__":
    for tail in (False, True):
        for opacity, limit in ((0.3, 1e-2), (0.95, 2e-2)):
            assert check(tail, opacity)[0] < limit
    print("PASS")
