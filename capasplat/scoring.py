"""Value and error of Gaussians over the keyframe window.

  dL_i : exact increase of the mapping loss of the window when Gaussian i is removed (removal_loss)
  A_i  : archive, the sum of the largest contributions of i to keyframes that left the window
  V_i  : value, max(dL_i, 0) + A_i
  E_j  : mapping loss attributed to Gaussian j by its blending weights, in the same unit as V

`ad` is the backbone adapter: ad.static(cam) gives the ground truth and the loss coefficients, ad.forward(cam, g) renders,
ad.shape_term(g) is the part of dL that comes from the scale regularizer of the backbone.
`g` is the map: get_xyz, get_scaling, get_opacity, birth_kf (CPU), ever_vis (CPU), archive (N,).
Only one keyframe is held in GPU memory at a time.
"""
from types import SimpleNamespace

import torch

from capasplat import cuda


def value(dL, archive):
    base = torch.clamp(dL, min=0.0)
    return base if archive is None else base + archive


def ascending(V, dL):
    """Order of increasing V. Ties (all Gaussians with dL <= 0 and the same archive) are broken by dL."""
    o = torch.argsort(dL, stable=True)
    return o[torch.argsort(V[o], stable=True)]


def _inputs(fw, cam, st):
    ea = float(torch.exp(cam.exposure_a.detach().reshape(())).item())
    residual = torch.cat([ea * fw.color + cam.exposure_b.detach() - st["I"], fw.depth - st["depth"][None]], 0)
    return torch.cat([fw.color, fw.depth], 0), residual, st["coef"], ea


def _zeros(n):
    return torch.zeros(n, dtype=torch.float64, device="cuda")


@torch.no_grad()
def exit_loss(ad, cam, g, kf_count, cov_weight):
    """Loss increase (N,) in one keyframe that is about to leave the window."""
    cand = g.birth_kf.cuda() <= kf_count - 1
    fw = ad.forward(cam, g)
    return cuda.removal_loss(ad.ext, fw, cand, *_inputs(fw, cam, ad.static(cam)), cov_weight).double()


@torch.no_grad()
def window_values(ad, cams, g, kf_count, cov_weight, use_archive, with_value=True):
    """Values of the mature Gaussians seen in the window. Returns B (their indices), V, order (ascending V) and vis (N,)."""
    N = int(g.get_xyz.shape[0])
    vis = torch.zeros(N, dtype=torch.bool, device="cuda")
    mature = g.birth_kf.cuda() <= kf_count - 2
    acc = _zeros(N)
    for cam in cams:
        fw = ad.forward(cam, g)
        vis |= fw.n_touched > 0
        if with_value:
            acc += cuda.removal_loss(ad.ext, fw, mature, *_inputs(fw, cam, ad.static(cam)), cov_weight).double()
        del fw
    B = torch.nonzero(vis & mature).squeeze(1)
    if not with_value or B.numel() == 0:
        return SimpleNamespace(B=B, V=None, order=None, vis=vis)
    dL = (acc - ad.shape_term(g))[B]
    V = value(dL, g.archive[B].double() if use_archive else None)
    return SimpleNamespace(B=B, V=V, order=ascending(V, dL), vis=vis)


@torch.no_grad()
def window_value_error(ad, cams, g, kf_count, cov_weight, use_archive):
    """Value and error in the same pass. Adds dL, E, W (total blending weight), best_cam (index of the window keyframe that
    weights the Gaussian most) and pixels (H W) to the fields of window_values. None when no Gaussian qualifies."""
    N = int(g.get_xyz.shape[0])
    vis = torch.zeros(N, dtype=torch.bool, device="cuda")
    mature = g.birth_kf.cuda() <= kf_count - 2
    acc, err, wt = _zeros(N), _zeros(N), _zeros(N)
    best_w = torch.full((N,), -1.0, device="cuda")
    best_cam = torch.zeros(N, dtype=torch.int64, device="cuda")
    pixels = 1
    for i, cam in enumerate(cams):
        fw = ad.forward(cam, g)
        vis |= fw.n_touched > 0
        pixels = fw.H * fw.W
        d, e, w = cuda.value_error(ad.ext, fw, mature, *_inputs(fw, cam, ad.static(cam)), cov_weight)
        acc += d.double()
        err += e.double()
        wt += w.double()
        better = w > best_w
        best_w = torch.where(better, w, best_w)
        best_cam = torch.where(better, torch.full_like(best_cam, i), best_cam)
        del fw
    B = torch.nonzero(vis & mature).squeeze(1)
    if B.numel() == 0:
        return None
    dL = (acc - ad.shape_term(g))[B]
    V = value(dL, g.archive[B].double() if use_archive else None)
    return SimpleNamespace(B=B, V=V, dL=dL, order=ascending(V, dL), vis=vis, E=err[B], W=wt[B], best_cam=best_cam[B],
                           pixels=pixels)


@torch.no_grad()
def cleanup_mask(ad, cams, g, kf_count, lam, cov_weight, use_archive, exiting=(), max_frac=0.30):
    """Gaussians to remove by value: V < lam, at most max_frac of the scored set, plus those that were never visible.
    exiting: positions in cams of keyframes that leave the window; a Gaussian seen only there needs one keyframe of age, not two.
    Updates g.ever_vis. Returns (mask (N,), loss increase in the exiting keyframes (N,) or None, log)."""
    N = int(g.get_xyz.shape[0])
    exiting = set(exiting)
    born = g.birth_kf.cuda()
    cand = born <= kf_count - (1 if exiting else 2)
    acc = _zeros(N)
    acc_exit = _zeros(N) if use_archive and exiting else None
    vis_exit = torch.zeros(N, dtype=torch.bool, device="cuda")
    vis_stay = torch.zeros(N, dtype=torch.bool, device="cuda")
    for i, cam in enumerate(cams):
        fw = ad.forward(cam, g)
        seen = fw.n_touched > 0
        if i in exiting:
            vis_exit |= seen
        else:
            vis_stay |= seen
        d = cuda.removal_loss(ad.ext, fw, cand, *_inputs(fw, cam, ad.static(cam)), cov_weight).double()
        acc += d
        if acc_exit is not None and i in exiting:
            acc_exit += d
        del fw, d
    vis = vis_exit | vis_stay
    mature = (born <= kf_count - 2) | (vis_exit & ~vis_stay & (born <= kf_count - 1))
    B = torch.nonzero(vis & mature).squeeze(1)
    g.ever_vis |= vis.cpu()
    never = (~g.ever_vis & (int(kf_count) - g.birth_kf.cpu() >= len(cams) + 2)).cuda()
    mask = torch.zeros(N, dtype=torch.bool, device="cuda")
    if B.numel():
        dL = (acc - ad.shape_term(g))[B]
        V = value(dL, g.archive[B].double() if use_archive else None)
        order = ascending(V, dL)
        mask[B[order[V[order] < lam][: int(max_frac * B.numel())]]] = True
    log = dict(scored=int(B.numel()), by_value=int(mask.sum()), never_visible=int(never.sum()))
    return mask | never, acc_exit, log
