"""Merge tul_6rounds part files -> outputs/tul_6rounds_{main,ablation,sensitivity}_s42.json (+best round, round 6)."""
import glob, json, os, sys
part_dir, out_prefix = sys.argv[1], sys.argv[2]
def key(r, combo):
    t = r["test"]
    if combo == "trajgpt_geolife":
        return (-t["mean_jsd"],)
    return (t["acc@1"], t["acc@5"], t["macro_f1"])
groups = {"main": {}, "ablation": {}, "sensitivity": {}}
for f in sorted(glob.glob(os.path.join(part_dir, "*.json"))):
    d = json.load(open(f))
    if d.get("smoke"):
        continue
    its = [r for r in d["iters"] if r["iter"] >= 1]
    if its:
        b = max(its, key=lambda r: key(r, d["combo"]))
        d["best_round"] = {"iter": b["iter"], "test": b["test"]}
        r6 = [r for r in its if r["iter"] == 6]
        d["round6"] = {"iter": 6, "test": r6[0]["test"]} if r6 else None
    tag = d["tag"]
    g = "sensitivity" if ("__wsyn" in tag or "__tau" in tag or "__alpha" in tag) else ("ablation" if d["variant"] != "full" else "main")
    groups[g][tag] = d
for g, v in groups.items():
    if v:
        out = f"{out_prefix}_{g}_s42.json"
        if os.path.exists(out):
            out = out.replace(".json", "_new.json")
        json.dump(v, open(out, "w"), indent=2)
        print("saved", out, len(v))
