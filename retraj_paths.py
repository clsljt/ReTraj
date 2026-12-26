"""Shared locations.  Every script imports this module first, which also makes the model folders importable.

Override with environment variables:
  RETRAJ_DATA    processed check-in data            (default: <repo>/data)
  RETRAJ_RAW     raw data in the TrajAgent layout   (default: <repo>/data/input_format)
  FAIRTRAJ_SRC   src/ of the official FairTraj repo (default: <repo>/third_party/FairTraj/src)
  RETRAJ_GPU     GPU index                          (default: 0)
"""
import os
import sys

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("RETRAJ_DATA", os.path.join(ROOT_DIR, "data"))
RAW_DIR = os.environ.get("RETRAJ_RAW", os.path.join(DATA_DIR, "input_format"))
FAIRTRAJ_SRC = os.environ.get("FAIRTRAJ_SRC", os.path.join(ROOT_DIR, "third_party", "FairTraj", "src"))
GPU = int(os.environ.get("RETRAJ_GPU", "0"))

for _sub in ("baselines/s2tul", "baselines/maintul", "baselines/trajbert", "baselines/teri", "baselines/rotan",
             "baselines/getnext", "baselines/trajgpt", "experiments", "baselines", "baselines/fairtraj"):
    _p = os.path.join(ROOT_DIR, _sub)
    if _p not in sys.path:
        sys.path.append(_p)

# several scripts write straight into these folders
for _sub in ("s2tul", "maintul", "trajbert", "teri", "rotan", "getnext", "trajgpt", "paper_suite", "ablation_equal_n"):
    os.makedirs(os.path.join(ROOT_DIR, "outputs", _sub), exist_ok=True)
