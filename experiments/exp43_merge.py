import glob, json, os, sys
d, out_p = sys.argv[1], sys.argv[2]
def best(r):
    ft = [x for x in r["iters"] if x["iter"] >= 1]
    if not ft: return None
    if r["combo"] == "rotan_nyc":
        return max(ft, key=lambda x: (x["test"]["acc@1"], x["test"]["acc@5"], x["test"]["mrr"]))["iter"]
    return min(ft, key=lambda x: x["test"]["mean_jsd"])["iter"]
out = {"exp": "exp43_fidelity_layer_ablation", "seed": 42, "base": {}, "variants": {}}
for f in sorted(glob.glob(os.path.join(d, "base__*.json"))):
    r = json.load(open(f)); out["base"][r["combo"]] = r
for f in sorted(glob.glob(os.path.join(d, "*__*.json"))):
    if os.path.basename(f).startswith("base__"): continue
    r = json.load(open(f)); r["best_round"] = best(r)
    out["variants"].setdefault(r["combo"], {})[r["variant"]] = r
tmp = out_p + ".tmp"; json.dump(out, open(tmp, "w"), indent=2); os.replace(tmp, out_p)
print("merged ->", out_p)
