"""Merge finetune_3rounds part files into outputs/finetune_3rounds_s42.json, with best-round selection.
Best round among FT rounds 1-3: TUL by Acc@1 (tie -> Acc@5, then F1); TERI by MAE (tie -> RMSE).
All metrics of the chosen row come from that single round."""
import glob
import json
import os
import sys

part_dir, out_p = sys.argv[1], sys.argv[2]


def best_round(r):
    ft = [x for x in r["iters"] if x["iter"] >= 1]
    if not ft:
        return None
    if r["model"] == "teri":
        b = min(ft, key=lambda x: (x["test"]["mae_m"], x["test"]["rmse_m"]))
    else:
        b = max(ft, key=lambda x: (x["test"]["acc@1"], x["test"]["acc@5"], x["test"]["macro_f1"]))
    return b["iter"]


out = {"exp": "finetune_3rounds", "seed": 42, "main": {}, "side_wsyn035": {}}
for f in sorted(glob.glob(os.path.join(part_dir, "*.json"))):
    r = json.load(open(f))
    if r.get("smoke"):
        continue
    name = os.path.basename(f)[:-5]
    grp, combo = name.split("__")
    r["best_round"] = best_round(r)
    out["main" if grp == "main" else "side_wsyn035"][combo] = r
tmp = out_p + ".tmp"
json.dump(out, open(tmp, "w"), indent=2)
os.replace(tmp, out_p)
print("merged ->", out_p)
