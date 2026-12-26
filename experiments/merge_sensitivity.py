import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # repo root
from retraj_paths import ROOT_DIR
import glob, json, os, sys
d, out_p = sys.argv[1], sys.argv[2]
REUSE = {"t3": (f"{ROOT_DIR}/outputs/fidelity_ablation/rotan_nyc__full.json", "outputs/rotan/rotan_nyc_6iter_multi_iter_s42.json"),
         "t4": (f"{ROOT_DIR}/outputs/fidelity_ablation/trajgpt_geolife__full.json", "outputs/paper_suite/trajgpt_geolife_6iter_s42.json")}
def key(task, t):
    if task in ("t1",): return (t["acc@1"], t["acc@5"], t["macro_f1"])
    if task == "t3": return (t["acc@1"], t["acc@5"], t["mrr"])
    if task == "t2": return (-t["mae_m"], -t["rmse_m"])
    return (-t["mean_jsd"],)
def best(task, its, hi=None):
    c = [x for x in its if x["iter"] >= 1 and (hi is None or x["iter"] <= hi)]
    return max(c, key=lambda x: key(task, x["test"]))["iter"] if c else None
out = {"exp": "sensitivity_weight_threshold", "seed": 42, "tasks": {}}
for f in sorted(glob.glob(os.path.join(d, "t*__*.json"))):
    r = json.load(open(f))
    if r.get("smoke"): continue
    out["tasks"].setdefault(r["task"], {})[r["tag"]] = r
for task, (src, orig) in REUSE.items():
    if os.path.exists(src):
        r = json.load(open(src))
        r.update(task=task, tag="default", param="default", reused_from=src,
                 note=f"fidelity_ablation full variant = main-table protocol, bit-identical per round to {orig}")
        out["tasks"].setdefault(task, {})["default"] = r
for task, runs in out["tasks"].items():
    for tag, r in runs.items():
        r["best_round"] = best(task, r["iters"])
        if task == "t2": r["best_round_1to3"] = best(task, r["iters"], 3)
tmp = out_p + ".tmp"; json.dump(out, open(tmp, "w"), indent=2); os.replace(tmp, out_p)
print("merged ->", out_p, {t: len(v) for t, v in out["tasks"].items()})
