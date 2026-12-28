"""Rules of the archive and of the settings (CPU, no dataset).  usage: python tests/test_capacity.py"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from capasplat.config import CapaConfig  # noqa: E402
from capasplat.scoring import ascending, value  # noqa: E402
from capasplat.splatam.adapter import grow_state, insert_topk, slice_state  # noqa: E402


def test_archive_keeps_the_largest():
    slots = torch.zeros((2, 2))
    for v in ([1.0, 5.0], [3.0, 0.0], [2.0, 4.0]):
        insert_topk(slots, torch.tensor(v))
    assert slots.sum(1).tolist() == [5.0, 9.0]


def test_value_order():
    dL, archive = torch.tensor([-2.0, 1.0, -3.0, 0.5]), torch.tensor([0.0, 0.0, 0.0, 2.0])
    V = value(dL, archive)
    assert V.tolist() == [0.0, 1.0, 0.0, 2.5]
    assert ascending(V, dL).tolist() == [2, 0, 1, 3]      # ties at V = 0: the most harmful Gaussian first


def test_state_follows_the_map():
    v = dict(capa_kf=7, capa_birth=torch.tensor([1, 2]).int(), capa_ever_vis=torch.tensor([True, False]), capa_slots=torch.ones(2, 2))
    grow_state(v, 3)
    assert v["capa_birth"].tolist() == [1, 2, 7] and v["capa_slots"][2].sum() == 0
    slice_state(v, torch.tensor([False, True, True, True]))   # one more Gaussian appeared before the removal
    assert v["capa_birth"].tolist() == [2, 7, 7] and len(v["capa_ever_vis"]) == 3


def test_baseline_scores_disable_value_steps():
    for s in ("opacity", "lightgaussian", "pup"):
        c = CapaConfig(capacity=10, score=s)
        assert (c.lam, c.archive_topk, c.recycle) == (0.0, 0, False)
    c = CapaConfig()
    assert (c.lam, c.archive_topk, c.recycle, c.gamma) == (5e-6, 2, True, 10.0)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
