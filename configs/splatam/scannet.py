"""ScanNet: SCENE = scene0000_00 | scene0059_00 | scene0106_00 | scene0169_00 | scene0181_00 | scene0207_00."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load  # noqa: E402

os.environ.setdefault("SEED", "0")          # read by the base config
os.environ.setdefault("SCENE_NUM", "0")
config, scene = load("scannet/scannet_eval.py")
config["data"]["sequence"] = scene
config["offload_keyframes"] = True          # keyframe images stay in CPU memory
