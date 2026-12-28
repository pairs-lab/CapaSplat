"""Settings of CapaSplat. The defaults are the values of the paper."""
from dataclasses import asdict, dataclass

SCORES = ("value", "opacity", "lightgaussian", "pup")


@dataclass
class CapaConfig:
    capacity: int = 0             # N_max, hard limit on the number of Gaussians before each mapping step (0 = no limit)
    score: str = "value"          # ranking used to make room; the last three are baselines
    lam: float = 5e-6             # cleanup threshold on V, in the unit of the mapping loss of the backbone
    archive_topk: int = 2         # contributions to past keyframes kept per Gaussian (0 = no archive)
    recycle: bool = True          # in-place recycling in the middle of each mapping step
    gamma: float = 10.0           # a pair is exchanged only if E_j > gamma * V_i
    recycle_frac: float = 0.015   # maximum number of exchanges per step, as a fraction of the capacity
    cov_weight: float = 0.15      # weight of the opacity term in the removal loss
    cleanup_every: int = 2        # a cleanup runs at least every this many keyframes
    first_keyframe: int = 4       # no cleanup and no recycling before this keyframe
    # density control of MonoGS (unused by SplaTAM)
    clone_age: int = 2            # Gaussians younger than this many keyframes can be cloned and use the native opacity rule
    mature_opacity: float = 0.1   # opacity below which an older Gaussian is removed
    opacity_reset: bool = False   # periodic opacity reset of MonoGS
    seed: int = 0

    def __post_init__(self):
        if self.score not in SCORES:
            raise ValueError(f"score {self.score!r}: expected one of {SCORES}")
        if self.score != "value":  # the other scores are not in the unit of the loss: no cleanup by value, no recycling
            self.lam, self.archive_topk, self.recycle = 0.0, 0, False

    def as_dict(self):
        return asdict(self)
