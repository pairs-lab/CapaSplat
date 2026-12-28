"""TUM RGB-D: SCENE = freiburg1_desk | freiburg2_xyz | freiburg3_long_office_household."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load  # noqa: E402

config, scene = load("tum/splatam.py")
config["data"]["gradslam_data_cfg"] = f"./configs/data/TUM/{scene}.yaml"
config["data"]["sequence"] = f"rgbd_dataset_{scene}"
