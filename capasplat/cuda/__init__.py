"""Python side of the CUDA kernels. The extension is compiled on first use with torch.utils.cpp_extension.load.

It needs the sources of the differentiable rasterizer of MonoGS (backbones/MonoGS/submodules/diff-gaussian-rasterization,
or the folder in CAPASPLAT_RASTERIZER). CAPASPLAT_SO loads a prebuilt module instead, CAPASPLAT_BUILD moves the build folder.
"""
import importlib.machinery
import importlib.util
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
_loaded = {}


def load(ray_tail=False):
    """ray_tail=False: MonoGS build; True: SplaTAM build (splats behind the ray stop are included)."""
    if ray_tail in _loaded:
        return _loaded[ray_tail]
    name = "capasplat_cuda_tail" if ray_tail else "capasplat_cuda"
    so = os.environ.get("CAPASPLAT_SO")
    if so:
        loader = importlib.machinery.ExtensionFileLoader(name, so)
        mod = importlib.util.module_from_spec(importlib.util.spec_from_file_location(name, so, loader=loader))
        loader.exec_module(mod)
    else:
        from torch.utils import cpp_extension
        # nvcc 12.8 rejects gcc > 14: prefer the conda-forge compiler of the environment when it is there
        cxx = os.path.join(os.path.dirname(os.path.realpath(sys.executable)), "x86_64-conda-linux-gnu-g++")
        if os.path.exists(cxx) and "NVCC_PREPEND_FLAGS" not in os.environ:
            os.environ.update(CC=cxx[:-3] + "gcc", CXX=cxx, NVCC_PREPEND_FLAGS="-ccbin " + cxx)
        root = os.environ.get("CAPASPLAT_RASTERIZER",
                              os.path.join(REPO, "backbones", "MonoGS", "submodules", "diff-gaussian-rasterization"))
        if not os.path.exists(os.path.join(root, "rasterize_points.cu")):
            raise FileNotFoundError(f"rasterizer sources not found in {root}: run backbones/setup.sh")
        build = os.path.join(os.environ.get("CAPASPLAT_BUILD", os.path.join(HERE, "build")), name)
        os.makedirs(build, exist_ok=True)
        src = [os.path.join(root, "cuda_rasterizer", f) for f in ("rasterizer_impl.cu", "forward.cu", "backward.cu")]
        src += [os.path.join(root, "rasterize_points.cu"), os.path.join(HERE, "kernels.cu"), os.path.join(HERE, "ext.cpp")]
        flags = ["-I" + root, "-I" + os.path.join(root, "third_party", "glm")] + (["-DCAPASPLAT_RAY_TAIL"] if ray_tail else [])
        mod = cpp_extension.load(name=name, sources=src, build_directory=build, extra_cflags=["-O3", "-I" + root],
                                 extra_cuda_cflags=flags, verbose=False)
    _loaded[ray_tail] = mod
    return mod


class Forward:
    """One render with the internal buffers that the kernels read."""

    def __init__(self, out, P, W, H):
        (self.num_rendered, self.color, self.radii, self.geom, self.binning, self.imgbuf, self.depth, self.opacity,
         self.n_touched) = out
        self.P, self.W, self.H = P, W, H

    def args(self):
        return self.geom, self.binning, self.imgbuf, self.P, self.num_rendered, self.W, self.H


@torch.no_grad()
def rasterize(ext, cam, g, bg, xyz=None, colors=None):
    """Render g from cam. colors: precomputed RGB (N, 3), else the spherical harmonics of g."""
    H, W = int(cam.image_height), int(cam.image_width)
    empty = torch.empty(0, device="cuda")
    xyz = g.get_xyz.detach().contiguous() if xyz is None else xyz
    sh = g.get_features.detach().contiguous() if colors is None else empty
    out = ext.rasterize_gaussians(
        bg, xyz, empty if colors is None else colors, g.get_opacity.detach().contiguous(),
        g.get_scaling.detach().contiguous(), g.get_rotation.detach().contiguous(), 1.0, empty,
        cam.world_view_transform, cam.full_proj_transform, cam.projection_matrix,
        math.tan(cam.FoVx * 0.5), math.tan(cam.FoVy * 0.5), H, W, sh, g.active_sh_degree if colors is None else 0,
        cam.camera_center, False, False)
    return Forward(out, int(xyz.shape[0]), W, H)


def _call(fn, fw, cand, image, residual, coef, ea, cov_w):
    on = cov_w > 0
    opa = fw.opacity.reshape(fw.H, fw.W).float().contiguous() if on else torch.empty(0, device="cuda")
    out, cov, err, wt = fn(*fw.args(), cand.to(torch.uint8).contiguous(), image.contiguous(), residual.contiguous(),
                           coef.contiguous(), float(ea), opa, float(cov_w) / float(fw.H * fw.W) if on else 0.0)
    return (out + cov if on else out), err, wt


def removal_loss(ext, fw, cand, image, residual, coef, ea, cov_w):
    """Loss increase (N,) when each candidate alone is removed. image, residual, coef: (4, H, W), RGB and depth."""
    return _call(ext.removal_loss, fw, cand, image, residual, coef, ea, cov_w)[0]


def value_error(ext, fw, cand, image, residual, coef, ea, cov_w):
    """(loss increase, attributed error, blending weight), each (N,), in the same loss unit."""
    return _call(ext.value_error, fw, cand, image, residual, coef, ea, cov_w)


def view_stats(ext, fw, moments=False):
    """(hit count (N,), second moments (N, 15) float64 or empty) of one view, for the baseline scores."""
    return ext.view_stats(*fw.args(), fw.color.float().contiguous() if moments else torch.empty(0, device="cuda"))
