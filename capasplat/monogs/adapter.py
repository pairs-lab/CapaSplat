"""MonoGS side of CapaSplat: loss coefficients, render, and the edits of the Gaussian map."""
import numpy as np
import torch

from capasplat import cuda
from capasplat.capacity import CapacityManager, reset_adam_rows, sampled_colors
from gaussian_splatting.utils.general_utils import build_rotation, inverse_sigmoid
from gaussian_splatting.utils.sh_utils import RGB2SH, SH2RGB


class MonoGSAdapter:
    def __init__(self, config, background):
        self.ext = cuda.load(ray_tail=False)
        self.tr, self.bg = config["Training"], background

    def static(self, cam):
        """Ground truth and the per-pixel coefficients of get_loss_mapping_rgbd."""
        alpha = float(self.tr.get("alpha", 0.95))
        I = cam.original_image.cuda()
        depth = torch.from_numpy(np.asarray(cam.depth)).to(dtype=torch.float32, device="cuda").contiguous()
        H, W = depth.shape
        rgb = alpha / (3 * H * W) * (I.sum(0) > self.tr["rgb_boundary_threshold"]).float()
        dep = (1 - alpha) / (H * W) * (depth > 0.01).float()
        return dict(I=I, depth=depth, coef=torch.stack([rgb, rgb, rgb, dep]))

    def forward(self, cam, g):
        return cuda.rasterize(self.ext, cam, g, self.bg)

    @staticmethod
    def shape_term(g):
        """Contribution of each Gaussian to the isotropy regularizer of MonoGS (it disappears with the Gaussian)."""
        s = g.get_scaling.detach()
        return ((10.0 / (3.0 * s.shape[0])) * (s - s.mean(1, keepdim=True)).abs().sum(1)).double()


class MonoGSCapacity(CapacityManager):
    def __init__(self, cfg, config, background, save_dir=None):
        super().__init__(cfg, MonoGSAdapter(config, background), save_dir)

    def _delete(self, be, mask):
        g = be.gaussians
        N = int(mask.shape[0])
        g.prune_points(mask)                                       # slices the Adam moments, does not reset them
        assert int(g.get_xyz.shape[0]) == N - int(mask.sum()) == int(g.birth_kf.shape[0]) == int(g.archive_slots.shape[0])
        for k, v in list(be.occ_aware_visibility.items()):
            if v is not None and v.shape[0] == N:
                be.occ_aware_visibility[k] = v[~mask]

    @torch.no_grad()
    def insert_keyframe(self, be, frame_idx, viewpoint, depth_map):
        """Replaces BackEnd.add_next_kf: the native points of the keyframe are added after enough Gaussians made room."""
        g, cap = be.gaussians, self.cfg.capacity
        points = g.create_pcd_from_image(viewpoint, False, scale=2.0, depthmap=depth_map)
        if points[0] is None or points[0].shape[0] == 0:
            return
        N, M = int(g.get_xyz.shape[0]), int(points[0].shape[0])
        need = max(0, N + M - cap) if cap > 0 else 0
        if need == 0:
            g.extend_from_pcd(*points, frame_idx)
            return
        mask, info = self.select_evictions(be, [be.viewpoints[int(i)] for i in be.current_window], need)
        if bool(mask.any()):
            self._delete(be, mask)
        room = min(M, max(0, cap - int(g.get_xyz.shape[0])))
        if room < M:                                               # not enough room: keep a random subset of the new points
            sel = torch.randperm(M, generator=self.rng)[:room].sort().values.to(points[0].device)
            points = [p[sel] for p in points]
        if room > 0:
            g.extend_from_pcd(*points, frame_idx, cap_born=True)
        self.log("insert", kf_count=int(be.kf_count), frame=int(frame_idx), N=N, new=M, needed=need, added=room, **info)

    @torch.no_grad()
    def recycle(self, be, window):
        """In the middle of a mapping step: split recipients along their longest axis and store the second child in the slot
        of a donor. The number of Gaussians does not change."""
        cams = [be.viewpoints[int(i)] for i in window]
        picked = self.select_exchanges(be, cams)
        if picked is None:
            return
        j, i, best, log = picked
        g = be.gaussians
        K = int(j.numel())
        xyz, scale, rot = g._xyz.data[j], g.get_scaling.detach()[j], g._rotation.data[j]
        ar, ax = torch.arange(K, device="cuda"), scale.argmax(dim=1)
        s_max = scale[ar, ax]
        offset = (0.5 * s_max)[:, None] * build_rotation(rot)[ar, :, ax]
        child_scale = scale * 0.85
        child_scale[ar, ax] = s_max * 0.60
        child_scale = torch.log(child_scale.clamp_min(1e-3))
        opacity = inverse_sigmoid(g.get_opacity.detach()[j].clamp(0.15, 0.995))
        parent = torch.clamp(SH2RGB(g._features_dc.data[j][:, 0, :]), 0.0, 1.0)
        rest = g._features_rest.data[j].clone()
        for rows, center in ((j, xyz + offset), (i, xyz - offset)):
            rgb = sampled_colors(cams, self.ad.static, best, center, parent)
            g._xyz.data[rows] = center
            g._scaling.data[rows] = child_scale
            g._rotation.data[rows] = rot
            g._opacity.data[rows] = opacity
            g._features_dc.data[rows] = RGB2SH(rgb).unsqueeze(1)
            g._features_rest.data[rows] = rest
        g.archive_slots[j] *= 0.5                                  # each child takes half of the archive
        g.archive_slots[i] = g.archive_slots[j]
        jc, ic = j.cpu(), i.cpu()
        for state in (g.birth_kf, g.unique_kfIDs, g.n_obs, g.ever_vis):   # the children keep the age of the parent
            state[ic] = state[jc]
        both = torch.cat([j, i])
        g.cap_born[both.cpu()] = True
        for stat in (g.xyz_gradient_accum, g.denom, g.max_radii2D):
            stat[both] = 0.0
        reset_adam_rows(g.optimizer, both)
        self.log("recycle", **log)
