"""Capacity control shared by the backbones: when to clean up, what to evict, what to recycle.

A backbone subclass applies the decisions to its own map (`_delete`, and the split of a recipient into a donor slot).
`be` is the mapping state: gaussians, viewpoints {id: camera}, current_window [ids], kf_count.
"""
import json
import os
import time

import torch

from capasplat import scoring

EVICT_WINDOW, EVICT_OUTSIDE = 0.05, 0.015      # limits when making room: fraction of the scored set / of the capacity
DONOR_WINDOW, DONOR_OUTSIDE = 0.08, 0.02       # limits on the donors of the recycling step
MIN_AGE = 2                                    # keyframes before a Gaussian outside the window can be removed
MIN_WEIGHT = 4.0                               # recipients: minimum total blending weight in the window
MIN_SCALE = 0.004                              # recipients: minimum longest axis (m)


class CapacityManager:
    def __init__(self, cfg, adapter, save_dir=None):
        self.cfg, self.ad = cfg, adapter
        self.use_archive = cfg.archive_topk > 0
        self.path = os.path.join(save_dir, "capasplat.jsonl") if save_dir else None
        self.rng = torch.Generator().manual_seed(1234 + int(cfg.seed))   # own generator: the backbone RNG is not touched
        self.map_seq = 0                # number of finished mapping steps
        self.last_mapped = {}           # keyframe -> last mapping step that used it
        self.last_cleaned = {}          # keyframe -> last_mapped at the last cleanup that saw it
        self.birth_count = {}           # keyframe -> kf_count when it was mapped first
        self.since_cleanup = 0
        self.archived = set()
        self.n_cleanups = 0

    # ---------------------------------------------------------------- backbone hooks
    def _delete(self, be, mask):
        raise NotImplementedError

    def log(self, event, **rec):
        if self.path:
            with open(self.path, "a") as f:
                f.write(json.dumps(dict(event=event, **rec)) + "\n")

    # ---------------------------------------------------------------- cleanup and archive
    @torch.no_grad()
    def on_window_exit(self, be, new_window):
        """Call before the window changes. Keyframes that leave are archived; a cleanup runs first if they were mapped
        since the last one. Returns the time in ms."""
        if not be.current_window or be.kf_count < 2:
            return 0.0
        window = [int(i) for i in be.current_window]
        new = {int(i) for i in new_window}
        out = [i for i in window if i not in new]
        if not out:
            return 0.0
        due = any(self.last_cleaned.get(i, -1) < self.last_mapped.get(i, 0)
                  or be.kf_count - self.birth_count.get(i, 0) < 2 for i in out)
        if due:
            return self._cleanup(be, window, out)
        out = [i for i in out if i not in self.archived]
        if not self.use_archive or not out:
            return 0.0
        t0 = self._tic()
        for i in out:
            d = scoring.exit_loss(self.ad, be.viewpoints[i], be.gaussians, be.kf_count, self.cfg.cov_weight)
            be.gaussians.archive_insert(torch.clamp(d, min=0.0))
        self.archived.update(out)
        return self._toc(t0)

    @torch.no_grad()
    def on_keyframe(self, be, kf_id):
        """Call after the mapping step of keyframe kf_id. Returns the time in ms."""
        self.map_seq += 1
        for i in be.current_window:
            self.last_mapped[int(i)] = self.map_seq
        self.birth_count.setdefault(int(kf_id), int(be.kf_count))
        self.since_cleanup += 1
        if be.kf_count < self.cfg.first_keyframe or self.since_cleanup < self.cfg.cleanup_every:
            return 0.0
        return self._cleanup(be, [int(i) for i in be.current_window], [])

    def _cleanup(self, be, window, out):
        t0 = self._tic()
        g = be.gaussians
        N = int(g.get_xyz.shape[0])
        mask, exit_loss, info = scoring.cleanup_mask(
            self.ad, [be.viewpoints[i] for i in window], g, be.kf_count, self.cfg.lam, self.cfg.cov_weight,
            self.use_archive, [window.index(i) for i in out])
        n_del = int(mask.sum())
        if n_del:
            self._delete(be, mask)
        new = [i for i in out if i not in self.archived]
        if exit_loss is not None and new:            # survivors keep their contribution to the keyframes that leave
            g.archive_insert(torch.clamp(exit_loss[~mask], min=0.0))
            self.archived.update(new)
        for i in window:
            self.last_cleaned[i] = self.last_mapped.get(i, self.map_seq)
        self.since_cleanup = 0
        self.n_cleanups += 1
        ms = self._toc(t0)
        self.log("cleanup", kf_count=int(be.kf_count), window=window, exiting=out, N=N, deleted=n_del, ms=ms, **info)
        return ms

    # ---------------------------------------------------------------- making room at insertion
    @torch.no_grad()
    def select_evictions(self, be, cams, need):
        """Mask of at most `need` mature Gaussians with the lowest score, first in the window, then outside it."""
        g, cfg = be.gaussians, self.cfg
        N = int(g.get_xyz.shape[0])
        by_value = cfg.score == "value"
        w = scoring.window_values(self.ad, cams, g, be.kf_count, cfg.cov_weight, self.use_archive, with_value=by_value)
        key = None
        if by_value:
            rank = w.B[w.order] if w.B.numel() else w.B
        else:
            if cfg.score == "opacity":
                key = g.get_opacity.detach().squeeze(-1).double()
            else:                                    # their score needs every past keyframe
                from capasplat import baselines
                views = [be.viewpoints[i] for i in sorted(be.viewpoints)]
                key = baselines.score(cfg.score, self.ad, views, g).double()
            rank = w.B[torch.sort(key[w.B], stable=True).indices] if w.B.numel() else w.B
        inside = rank[: min(int(need), int(EVICT_WINDOW * int(w.B.numel())))]
        want = min(int(need) - int(inside.numel()), int(EVICT_OUTSIDE * cfg.capacity))
        outside = inside[:0]
        if want > 0:
            idx, k = self._outside(be, w.vis, key)
            outside = idx[torch.sort(k, stable=True).indices][:want]
        mask = torch.zeros(N, dtype=torch.bool, device="cuda")
        mask[inside] = True
        mask[outside] = True
        return mask, dict(scored=int(w.B.numel()), evicted_window=int(inside.numel()), evicted_outside=int(outside.numel()))

    def _outside(self, be, vis, key=None, exclude=None):
        """Mature Gaussians outside the window and their keys. Without a key: never visible first, then ascending archive;
        a Gaussian that was visible but has an empty archive is skipped (its value is unknown)."""
        g = be.gaussians
        cand = ~vis & (int(be.kf_count) - g.birth_kf.cuda() >= MIN_AGE)
        if exclude is not None:
            cand &= ~exclude
        if key is None:
            seen = g.ever_vis.cuda()
            base = g.archive.double() if self.use_archive else g.get_opacity.detach().squeeze(-1).double()
            if self.use_archive:
                cand &= ~seen | (base > 0)
            key = torch.where(seen, base, torch.full_like(base, -1.0))
        idx = torch.nonzero(cand).squeeze(1)
        return idx, key[idx]

    # ---------------------------------------------------------------- in-place recycling
    @torch.no_grad()
    def select_exchanges(self, be, cams):
        """Pairs (recipient j, donor i): j has a high attributed error, i a low value, and E_j > gamma V_i.
        Returns (j, i, index of the best window keyframe of j, log), or None."""
        g, cfg = be.gaussians, self.cfg
        N = int(g.get_xyz.shape[0])
        if not cfg.recycle or cfg.recycle_frac <= 0 or be.kf_count < cfg.first_keyframe or len(cams) < 2 or N < 64:
            return None
        s = scoring.window_value_error(self.ad, cams, g, be.kf_count, cfg.cov_weight, self.use_archive)
        if s is None:
            return None
        covered = s.W >= MIN_WEIGHT
        if int(covered.sum()) < 8:
            return None
        mean_err = s.E * float(s.pixels) / s.W.clamp_min(1e-6)
        ok = (covered & (mean_err >= mean_err[covered].median()) & (s.dL > 0.0)
              & (g.get_scaling.detach()[s.B].max(dim=1).values > MIN_SCALE))
        pos = torch.nonzero(ok).squeeze(1)
        if pos.numel() == 0:
            return None
        ref = cfg.capacity if cfg.capacity > 0 else N
        limit = max(1, int(cfg.recycle_frac * ref))
        pos = pos[torch.argsort(s.E[pos], descending=True, stable=True)][:limit]
        recipients = s.B[pos]
        is_rec = torch.zeros(N, dtype=torch.bool, device="cuda")
        is_rec[recipients] = True
        # donors: lowest values of the window and of the outside pool, merged
        free = s.order[~is_rec[s.B[s.order]]]
        free = free[: int(DONOR_WINDOW * int(s.B.numel()))]
        donors, V, dL = s.B[free], s.V[free], s.dL[free]
        idx, key = self._outside(be, s.vis, exclude=is_rec)
        n_out = min(int(DONOR_OUTSIDE * ref), int(idx.numel()))
        if n_out > 0:
            o = torch.sort(key, stable=True).indices[:n_out]
            V_out = key[o].clamp_min(0.0) if self.use_archive else torch.zeros_like(key[o])
            donors = torch.cat([donors, idx[o]])
            V, dL = torch.cat([V, V_out]), torch.cat([dL, torch.zeros_like(V_out)])
            o = scoring.ascending(V, dL)
            donors, V, dL = donors[o], V[o], dL[o]
        K = min(limit, int(recipients.numel()), int(donors.numel()))
        if K == 0:
            return None
        E = s.E[pos][:K]
        accept = E > cfg.gamma * V[:K].clamp_min(0.0)
        log = dict(kf_count=int(be.kf_count), N=N, recipients=int(ok.sum()), donors=int(donors.numel()), exchanged=int(accept.sum()))
        if not log["exchanged"]:
            self.log("recycle", **log)
            return None
        return recipients[:K][accept], donors[:K][accept], s.best_cam[pos][:K][accept], log

    # ---------------------------------------------------------------- time
    @staticmethod
    def _tic():
        torch.cuda.synchronize()
        return time.perf_counter()

    @staticmethod
    def _toc(t0):
        torch.cuda.synchronize()
        return 1000.0 * (time.perf_counter() - t0)


@torch.no_grad()
def sampled_colors(cams, static, best_cam, centers, parent_rgb):
    """Color of a new child: the mean of the parent color and the pixel it projects to in the best keyframe of the parent,
    or the parent color when the projection is outside the image or the depth disagrees by more than 10 %."""
    rgb = parent_rgb.clone()
    for i in torch.unique(best_cam).tolist():
        sel = torch.nonzero(best_cam == i).squeeze(1)
        cam = cams[i]
        st = static(cam)
        H, W = st["depth"].shape
        p = centers[sel] @ cam.R.float().T + cam.T.float()[None]
        z = p[:, 2]
        u = (p[:, 0] / z.clamp_min(1e-4) * cam.fx + cam.cx).round().long()
        v = (p[:, 1] / z.clamp_min(1e-4) * cam.fy + cam.cy).round().long()
        ok = (z > 0.05) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        sel, u, v, z = sel[ok], u[ok], v[ok], z[ok]
        d = st["depth"][v, u].float()
        ok = (d > 0.01) & ((z - d).abs() < 0.10 * d)
        sel, u, v = sel[ok], u[ok], v[ok]
        ea = torch.exp(cam.exposure_a.detach()).clamp_min(0.1)
        pixel = torch.clamp((st["I"][:, v, u].T - cam.exposure_b.detach()) / ea, 0.0, 1.0)
        rgb[sel] = 0.5 * parent_rgb[sel] + 0.5 * pixel
    return rgb


@torch.no_grad()
def reset_adam_rows(optimizer, rows, skip=()):
    """Zero the Adam moments of the given Gaussians only."""
    if optimizer is None:
        return
    for group in optimizer.param_groups:
        st = optimizer.state.get(group["params"][0])
        if st and group.get("name") not in skip:
            st["exp_avg"][rows] = 0.0
            st["exp_avg_sq"][rows] = 0.0
