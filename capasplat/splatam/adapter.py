"""SplaTAM side of CapaSplat: views of its map and keyframes, loss coefficients, render, and the edits of the map.

The per-Gaussian state (birth keyframe, visibility flag, archive) is kept in the `variables` dictionary of SplaTAM.
"""
import math

import torch
import torch.nn.functional as F

from capasplat import cuda
from capasplat.capacity import CapacityManager, reset_adam_rows, sampled_colors
from capasplat.config import CapaConfig

SH_C0 = 0.28209479177387814
CAMERA_KEYS = ("cam_unnorm_rots", "cam_trans")
WINDOW = 8                        # the last 8 keyframes, as in MonoGS
STATE = ("capa_birth", "capa_ever_vis", "capa_slots")
SPLATAM_STATS = ("means2D_gradient_accum", "denom", "max_2D_radius", "timestep")


def grow_state(variables, n):
    """Append rows for the Gaussians that SplaTAM added since the last call."""
    d = n - int(variables["capa_birth"].shape[0])
    if d <= 0:
        return
    slots = variables["capa_slots"]
    variables["capa_birth"] = torch.cat((variables["capa_birth"], torch.full((d,), int(variables["capa_kf"]), dtype=torch.int32)))
    variables["capa_ever_vis"] = torch.cat((variables["capa_ever_vis"], torch.zeros(d, dtype=torch.bool)))
    variables["capa_slots"] = torch.cat((slots, torch.zeros((d, slots.shape[1]), device=slots.device)))


def slice_state(variables, keep):
    """Called by remove_points of SplaTAM, so the state follows every removal."""
    if "capa_birth" not in variables:
        return
    grow_state(variables, int(keep.shape[0]))
    for k in STATE:
        variables[k] = variables[k][keep.to(variables[k].device)]


class MapView:
    """The map of SplaTAM with the attribute names used by the shared code."""
    active_sh_degree = 0

    def __init__(self):
        self.params = self.variables = self.optimizer = None

    get_xyz = property(lambda s: s.params["means3D"])
    get_opacity = property(lambda s: torch.sigmoid(s.params["logit_opacities"]))
    get_rotation = property(lambda s: F.normalize(s.params["unnorm_rotations"]))

    @property
    def get_scaling(self):
        s = torch.exp(self.params["log_scales"])
        return s.repeat(1, 3) if s.shape[1] == 1 else s

    def _state(self, key):
        grow_state(self.variables, int(self.get_xyz.shape[0]))
        return self.variables[key]

    birth_kf = property(lambda s: s._state("capa_birth"))
    archive_slots = property(lambda s: s._state("capa_slots"))
    archive = property(lambda s: s.archive_slots.sum(1))

    @property
    def ever_vis(self):
        return self._state("capa_ever_vis")

    @ever_vis.setter
    def ever_vis(self, v):
        self.variables["capa_ever_vis"] = v

    def archive_insert(self, v):
        insert_topk(self.archive_slots, v)


@torch.no_grad()
def insert_topk(slots, v):
    """Keep the K largest contributions per Gaussian: v replaces the smallest slot when it is larger."""
    v = v.to(slots.dtype)
    low, col = slots.min(dim=1)
    rows = torch.nonzero(v > low).squeeze(1)
    slots[rows, col[rows]] = v[rows]


class Keyframe:
    """Camera view of one SplaTAM keyframe. The Gaussians are moved to the camera frame before the render, as in SplaTAM."""

    def __init__(self, kf, K, first_w2c):
        w2c = kf["est_w2c"].detach().float().cuda()
        color, depth = kf["color"].detach(), kf["depth"].detach().float()
        self.original_image = (color.cuda().float() / 255.0 if color.dtype == torch.uint8 else color.cuda().float()).contiguous()
        self.depth = depth.reshape(depth.shape[-2:]).cpu()
        H, W = self.image_height, self.image_width = self.depth.shape
        self.fx, self.fy, self.cx, self.cy = (float(K[r, c]) for r, c in ((0, 0), (1, 1), (0, 2), (1, 2)))
        self.w2c, self.R, self.T = w2c, w2c[:3, :3].clone(), w2c[:3, 3].clone()
        n, f = 0.01, 100.0
        proj = torch.tensor([[2 * self.fx / W, 0.0, -(W - 2 * self.cx) / W, 0.0],
                             [0.0, 2 * self.fy / H, -(H - 2 * self.cy) / H, 0.0],
                             [0.0, 0.0, f / (f - n), -(f * n) / (f - n)],
                             [0.0, 0.0, 1.0, 0.0]], dtype=torch.float32, device="cuda")
        self.world_view_transform = first_w2c.T.contiguous()
        self.projection_matrix = proj.T.contiguous()
        self.full_proj_transform = (self.world_view_transform @ self.projection_matrix).contiguous()
        self.FoVx, self.FoVy = 2.0 * math.atan(W / (2.0 * self.fx)), 2.0 * math.atan(H / (2.0 * self.fy))
        self.camera_center = torch.inverse(first_w2c)[:3, 3].contiguous()
        self.exposure_a = self.exposure_b = torch.zeros(1, device="cuda")

    def to_camera(self, xyz):
        ones = torch.ones(xyz.shape[0], 1, device=xyz.device)
        return (self.w2c @ torch.cat((xyz.detach().float(), ones), dim=1).T).T[:, :3].contiguous()


def _color_offsets(geom, P):
    """Byte offsets of `clamped` and `rgb` in the geometry buffer (GeometryState::fromChunk, 128-byte alignment)."""
    base = ptr = int(geom.data_ptr())
    out = {}
    for name, size in (("depths", 4), ("clamped", 3), ("radii", 4), ("means2D", 8), ("cov3D", 24), ("conic", 16), ("rgb", 12)):
        off = (ptr + 127) & ~127
        out[name] = off - base
        ptr = off + size * P
    return out["clamped"], out["rgb"]


class SplaTAMAdapter:
    def __init__(self):
        self.ext = cuda.load(ray_tail=True)
        self.bg = torch.zeros(3, device="cuda")

    @staticmethod
    def static(cam):
        """Ground truth and the L1 coefficients of the mapping loss: 0.5 * 0.8 L1 on color (mean over the image) and L1 on
        depth (mean over valid pixels). The SSIM part of the color loss has no per-Gaussian form and is left out."""
        depth = cam.depth.cuda().contiguous()
        H, W = depth.shape
        valid = depth > 0
        rgb = torch.full((H, W), 0.5 * 0.8 / (3 * H * W), device="cuda")
        return dict(I=cam.original_image, depth=depth,
                    coef=torch.stack([rgb, rgb, rgb, valid.float() * (1.0 / max(1, int(valid.sum())))]))

    def forward(self, cam, g):
        """SplaTAM renders plain RGB. The rasterizer does not store precomputed colors in the geometry buffer, where the
        kernels read them, so they are written there."""
        colors = g.params["rgb_colors"].detach().float().contiguous()
        fw = cuda.rasterize(self.ext, cam, g, self.bg, xyz=cam.to_camera(g.get_xyz), colors=colors)
        clamped, rgb = _color_offsets(fw.geom, fw.P)
        fw.geom[rgb: rgb + 12 * fw.P].view(torch.float32).copy_(colors.reshape(-1))
        fw.geom[clamped: clamped + 3 * fw.P].zero_()
        return fw

    @staticmethod
    def shape_term(g):
        return 0.0                                                 # isotropic Gaussians, no shape regularizer


class SplaTAMCapacity(CapacityManager):
    def __init__(self, settings, params, variables, intrinsics, first_w2c, save_dir=None):
        cfg = CapaConfig(**settings)
        super().__init__(cfg, SplaTAMAdapter(), save_dir)
        self.K = intrinsics.detach().float().cpu().numpy()
        self.first_w2c = first_w2c.detach().float().cuda()
        self.gaussians = MapView()
        self.viewpoints, self.current_window, self.kf_count = {}, [], 0
        n = int(params["means3D"].shape[0])
        variables["capa_kf"] = 0
        variables["capa_birth"] = torch.zeros(n, dtype=torch.int32)
        variables["capa_ever_vis"] = torch.zeros(n, dtype=torch.bool)
        variables["capa_slots"] = torch.zeros((n, cfg.archive_topk), device="cuda")

    def _bind(self, params, variables, optimizer):
        g = self.gaussians
        g.params, g.variables, g.optimizer = params, variables, optimizer
        return g

    def _cams(self):
        return [self.viewpoints[i] for i in self.current_window]

    def _delete(self, be, mask):
        from utils.slam_external import remove_points
        g = self.gaussians
        g.params, g.variables = remove_points(mask, g.params, g.variables, g.optimizer)

    @torch.no_grad()
    def make_room(self, params, variables, new_params, time_idx):
        """Before add_new_gaussians appends new_params. The optimizer of the frame does not exist yet."""
        N, M, cap = int(params["means3D"].shape[0]), int(new_params["means3D"].shape[0]), self.cfg.capacity
        need = N + M - cap
        if cap <= 0 or M == 0 or need <= 0:
            return params, variables, new_params
        self._bind(params, variables, None)
        info = {}
        if self.current_window:
            mask, info = self.select_evictions(self, self._cams(), need)
            if bool(mask.any()):
                keep = ~mask
                slice_state(variables, keep)
                for k in params:
                    if k not in CAMERA_KEYS:
                        params[k] = torch.nn.Parameter(params[k][keep].detach().requires_grad_(True))
                for k in SPLATAM_STATS:
                    if k in variables and int(variables[k].shape[0]) == N:
                        variables[k] = variables[k][keep]
        room = min(M, max(0, cap - int(params["means3D"].shape[0])))
        if room < M:
            sel = torch.randperm(M, generator=self.rng)[:room].sort().values.to(new_params["means3D"].device)
            new_params = {k: v[sel] for k, v in new_params.items()}
        self.log("insert", kf_count=self.kf_count, frame=int(time_idx), N=N, new=M, needed=need, added=room, **info)
        return params, variables, new_params

    @torch.no_grad()
    def recycle(self, params, variables, optimizer):
        """In the middle of the mapping of a frame: split recipients across the viewing ray of their best keyframe and store
        the second child in the slot of a donor. The number of Gaussians does not change."""
        g = self._bind(params, variables, optimizer)
        cams = self._cams()
        picked = self.select_exchanges(self, cams)
        if picked is None:
            return
        j, i, best, log = picked
        N = int(g.get_xyz.shape[0])
        xyz, scale = params["means3D"].data[j], torch.exp(params["log_scales"].data[j])
        eye = torch.stack([-(c.R.T @ c.T) for c in cams])[best]
        ray = F.normalize(xyz - eye, dim=1)
        x, y = (torch.tensor(a, device="cuda").expand_as(ray) for a in ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]))
        ref = torch.where((ray * y).sum(dim=1, keepdim=True).abs() > 0.9, x, y)
        offset = 0.45 * scale.max(dim=1, keepdim=True).values * F.normalize(torch.cross(ray, ref, dim=1), dim=1)
        child_scale = torch.log((scale * 0.70).clamp_min(1e-3))
        o = torch.sigmoid(params["logit_opacities"].data[j]).clamp(0.15, 0.995)
        opacity = torch.log(o / (1 - o))
        rot = params["unnorm_rotations"].data[j].clone()
        parent = params["rgb_colors"].data[j].clamp(0.0, 1.0)
        for rows, center in ((j, xyz + offset), (i, xyz - offset)):
            params["rgb_colors"].data[rows] = sampled_colors(cams, self.ad.static, best, center, parent)
            params["means3D"].data[rows] = center
            params["log_scales"].data[rows] = child_scale
            params["logit_opacities"].data[rows] = opacity
            params["unnorm_rotations"].data[rows] = rot
        slots = g.archive_slots
        slots[j] *= 0.5                                            # each child takes half of the archive
        slots[i] = slots[j]
        both = torch.cat([j, i])
        # SplaTAM maps every frame: the children restart their age, so they are not scored again for two keyframes
        variables["capa_birth"][both.cpu()] = self.kf_count
        variables["capa_ever_vis"][both.cpu()] = True
        for k in SPLATAM_STATS[:3]:
            if k in variables and int(variables[k].shape[0]) == N:
                variables[k][both] = 0.0
        if int(variables["timestep"].shape[0]) == N:
            variables["timestep"][i] = variables["timestep"][j]
        reset_adam_rows(optimizer, both, skip=CAMERA_KEYS)
        self.log("recycle", **log)

    @torch.no_grad()
    def on_keyframe_added(self, params, variables, optimizer, keyframe_list):
        """After SplaTAM appended a keyframe (its mapping is done). Returns the updated params and variables."""
        g = self._bind(params, variables, optimizer)
        kf = keyframe_list[-1]
        self.viewpoints[int(kf["id"])] = Keyframe(kf, self.K, self.first_w2c)
        window = [int(k["id"]) for k in keyframe_list[-WINDOW:]][::-1]
        self.on_window_exit(self, window)
        self.viewpoints = {k: v for k, v in self.viewpoints.items() if k in window}
        self.current_window = window
        self.kf_count += 1
        g.variables["capa_kf"] = self.kf_count
        self.on_keyframe(self, int(kf["id"]))
        return g.params, g.variables
