"""Scores of two offline 3DGS pruning methods, used as baselines when the capacity is reached.

Both are recomputed over all past keyframes whenever room is needed. Only the ranking differs from CapaSplat: the trigger, the
candidates and the limits are those of CapacityManager.select_evictions.

LightGaussian (NeurIPS 2024), after VITA-Group/LightGaussian @ 6676b98:
  score = opacity * (number of pixels hit over the views) * (volume / volume_k)^0.1, volume_k = 90th percentile from the top.
  The official kernel counts hits without atomics and can lose updates; here the count is exact.
PUP 3D-GS (CVPR 2025), after j-alex-hanson/gaussian-splatting-pup @ e971ea4:
  score = log det of the 6 x 6 Fisher matrix of position and log scale, summed over the views.
"""
import math

import torch

from capasplat import cuda


def _rotations(q):
    """Rotation matrices of quaternions (w, x, y, z)."""
    w, x, y, z = torch.nn.functional.normalize(q).unbind(1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)


def screen_jacobian(cam, xyz, scaling, R):
    """D (N, 5, 6) float64: rows px, py, conic00, conic01, conic11; cols x, y, z, log s0, log s1, log s2.
    Projection, 1.3 tan clamp and + 0.3 dilation of the CUDA forward."""
    f = torch.float64
    V = cam.world_view_transform.T.to(f)
    Pr = cam.projection_matrix.T.to(f)
    W, H = int(cam.image_width), int(cam.image_height)
    tanx, tany = math.tan(cam.FoVx * 0.5), math.tan(cam.FoVy * 0.5)
    fx, fy = W / (2 * tanx), H / (2 * tany)
    xyz, s, R = xyz.to(f), scaling.to(f), R.to(f)
    N = xyz.shape[0]
    Rw = V[:3, :3]
    pc = xyz @ Rw.T + V[:3, 3]
    ph = pc @ Pr[:, :3].T + Pr[:, 3]
    pw = 1.0 / (ph[:, 3:4] + 1e-7)
    D = torch.zeros((N, 5, 6), dtype=f, device=xyz.device)
    for r, half in ((0, 0.5 * W), (1, 0.5 * H)):
        dn = Pr[r, :3][None] * pw - ph[:, r:r + 1] * Pr[3, :3][None] * pw * pw      # d ndc / d pc
        D[:, r, :3] = half * (dn @ Rw)
    x, y, z = pc.unbind(1)
    lx, ly = 1.3 * tanx, 1.3 * tany
    ux, uy = x / z, y / z
    cx, cy = ux.clamp(-lx, lx), uy.clamp(-ly, ly)
    inx, iny = (ux.abs() < lx).to(f), (uy.abs() < ly).to(f)
    zz = z * z
    J = torch.zeros((N, 2, 3), dtype=f, device=xyz.device)
    J[:, 0, 0], J[:, 0, 2], J[:, 1, 1], J[:, 1, 2] = fx / z, -fx * cx / z, fy / z, -fy * cy / z
    Tm = J @ Rw                                                                    # (N, 2, 3)
    A = Tm @ R                                                                     # image of the Gaussian axes
    s2 = s * s
    C = (A * s2[:, None, :]) @ A.transpose(1, 2)
    C = C + 0.3 * torch.eye(2, dtype=f, device=xyz.device)
    Q = torch.linalg.inv(C)
    S = (R * s2[:, None, :]) @ R.transpose(1, 2)
    ST = S @ Tm.transpose(1, 2)                                                    # (N, 3, 2)
    for k in range(6):
        if k < 3:
            dx, dy, dz = Rw[0, k], Rw[1, k], Rw[2, k]
            dtx = inx * dx + (1 - inx) * cx * dz                                   # tx = clamp(x / z) z
            dty = iny * dy + (1 - iny) * cy * dz
            tx, ty = cx * z, cy * z
            dJ = torch.zeros_like(J)
            dJ[:, 0, 0] = -fx / zz * dz
            dJ[:, 1, 1] = -fy / zz * dz
            dJ[:, 0, 2] = -fx * (dtx / zz - 2 * tx / (zz * z) * dz)
            dJ[:, 1, 2] = -fy * (dty / zz - 2 * ty / (zz * z) * dz)
            h = (dJ @ Rw) @ ST
            dC = h + h.transpose(1, 2)
        else:
            a = A[:, :, k - 3]
            dC = 2 * s2[:, k - 3, None, None] * (a[:, :, None] * a[:, None, :])
        dQ = -Q @ dC @ Q
        D[:, 2, k], D[:, 3, k], D[:, 4, k] = dQ[:, 0, 0], dQ[:, 0, 1], dQ[:, 1, 1]
    return D


@torch.no_grad()
def score(name, ad, cams, g):
    """Score (N,) of every Gaussian over `cams`; the lowest is removed first."""
    N = int(g.get_xyz.shape[0])
    if name == "lightgaussian":
        hits = torch.zeros(N, device="cuda")
        for c in cams:
            hits += cuda.view_stats(ad.ext, ad.forward(c, g))[0]
        vol = torch.prod(g.get_scaling.detach(), dim=1)
        ref = torch.sort(vol, descending=True).values[int(N * 0.9)]
        return torch.pow(vol / ref, 0.1) * (hits * g.get_opacity.detach().squeeze(-1))
    if name == "pup":
        R = _rotations(g.get_rotation.detach())
        F = torch.zeros((N, 6, 6), dtype=torch.float64, device="cuda")
        r, c = torch.triu_indices(5, 5, device="cuda")
        for cam in cams:
            hits, m = cuda.view_stats(ad.ext, ad.forward(cam, g), moments=True)
            ids = torch.nonzero(hits > 0).squeeze(1)
            M = torch.zeros((ids.numel(), 5, 5), dtype=torch.float64, device="cuda")
            M[:, r, c] = m[ids]
            M[:, c, r] = m[ids]
            D = screen_jacobian(cam, g.get_xyz.detach()[ids], g.get_scaling.detach()[ids], R[ids])
            F.index_add_(0, ids, D.transpose(1, 2) @ M @ D)
        return torch.log(torch.linalg.svdvals(F)).sum(dim=1)      # never hit: -inf, removed first
    raise ValueError(f"unknown score {name}")
