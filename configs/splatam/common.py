"""Settings shared by tum.py and scannet.py. The base configs are those of SplaTAM (backbones/SplaTAM/configs); the environment
variables set by scripts/run_splatam.sh select the scene, the capacity and the output folder.

  SCENE       sequence name
  CAPACITY    maximum number of Gaussians; unset or 0 = original SplaTAM
  OUT_DIR     parent folder of the run, RUN_NAME: its name
  END         number of frames (-1 = all)
"""
import copy
import importlib.util
import os

LAM = 1.448e-8      # cleanup threshold in the unit of the SplaTAM mapping loss


def load(base):
    spec = importlib.util.spec_from_file_location("splatam_base", os.path.join("configs", base))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    config = copy.deepcopy(mod.config)
    capacity = int(os.environ.get("CAPACITY", "0"))
    scene = os.environ["SCENE"]
    config["seed"] = 0
    config["workdir"] = os.environ.get("OUT_DIR", "./experiments")
    config["run_name"] = os.environ.get("RUN_NAME", f"{scene}_{'capasplat' if capacity else 'base'}")
    config["use_wandb"] = False
    config["eval_every"] = 5
    config["data"]["end"] = int(os.environ.get("END", "-1"))
    if capacity:
        config["capasplat"] = dict(capacity=capacity, lam=LAM)
    return config, scene
