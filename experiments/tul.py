"""Trajectory-user linking (S2TUL, MainTUL).

Every round adds at most K = floor(alpha * N0) synthetic trajectories (N0 = size of the original training set).
  --arm retrain  ReTraj: a new model is trained on the enlarged data each round
  --arm ft       ReTraj-FT: training continues from the previous round's weights
  --arm nofid    no fidelity control
--alpha and --w_syn give the sensitivity study; --eta replaces that share of the training POIs by random ones (noise study).
"""
import argparse
import copy
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # repo root

import torch

from retraj_paths import DATA_DIR
from common import save_json, set_seed
from maintul import MainTUL, train_maintul
from s2tul import S2TUL, evaluate_s2tul, generate_s2tul, load_tul_tensors, train_s2tul

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--model", choices=["s2tul", "maintul"], required=True)
p.add_argument("--city", choices=["sydney", "nyc"], required=True)
p.add_argument("--arm", choices=["retrain", "ft", "nofid"], default="retrain")
p.add_argument("--alpha", type=float, default=0.45)
p.add_argument("--w_syn", type=float, default=0.5)
p.add_argument("--eta", type=float, default=0.0)
p.add_argument("--iters", type=int, default=6)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--gpu", type=int, default=0)
p.add_argument("--out", default=None, help="result file (default: outputs/tul/<settings>.json)")
p.add_argument("--smoke", action="store_true", help="2 epochs and 1 round, only checks the pipeline")
a = p.parse_args()

device = torch.device(f"cuda:{a.gpu}")
out = a.out or f"outputs/tul/{a.model}_{a.city}_{a.arm}_alpha{a.alpha:g}_w{a.w_syn:g}_eta{a.eta:g}_s{a.seed}.json"
cls, train = (MainTUL, train_maintul) if a.model == "maintul" else (S2TUL, train_s2tul)
short = {"max_epochs": 2} if a.smoke else {}

splits, num_locs, num_users, c_norm = load_tul_tensors(f"{DATA_DIR}/{a.city}.pkl", max_len=64, device=device)
data = {k: v.clone() for k, v in splits["train"].items()}
if a.eta > 0:
    g = torch.Generator(device=device); g.manual_seed(500 + int(a.eta * 100))
    mask = (torch.rand(data["locs"].shape, generator=g, device=device) < a.eta) & (data["vm"] == 1)
    rand_poi = torch.randint(1, num_locs, data["locs"].shape, generator=g, device=device)
    data["locs"] = torch.where(mask, rand_poi, data["locs"])
N0 = int(data["uids"].size(0))
K = int(round(a.alpha * 100)) * N0 // 100
tau = max(5, min(50, int(0.005 * num_locs)))
fid = a.arm != "nofid"

set_seed(a.seed)
model = cls(num_locs, num_users).to(device)
model, info = train(model, data, splits["val"], c_norm, device, tag="Base", **short)
res = {"args": vars(a), "N0": N0, "K": K, "tau": tau,
       "iters": [{"iter": 0, "n": N0, "train": info, "test": evaluate_s2tul(model, splits["test"], c_norm)}]}
print("[Base]", res["iters"][0]["test"], flush=True)
pool = {k: v.clone() for k, v in data.items()}
for it in range(1, (1 if a.smoke else a.iters) + 1):
    n = int(pool["uids"].size(0))
    pool, gen = generate_s2tul(model, pool, c_norm, device, fidelity_control=fid, tau=tau, top_k=5, max_alpha=K / n,
                               w_syn=a.w_syn, seed=a.seed + it * 100 + (0 if fid else 50))
    set_seed(a.seed + it)
    if a.arm == "ft":
        new = copy.deepcopy(model)
        kw = {"max_epochs": 40, "lr": 2e-4, "patience": 8, "eval_every": 2, **short}
    else:
        new, kw = cls(num_locs, num_users).to(device), short
    model, info = train(new, pool, splits["val"], c_norm, device, tag=f"{a.arm}-It{it}", **kw)
    test = evaluate_s2tul(model, splits["test"], c_norm)
    res["iters"].append({"iter": it, "n": int(pool["uids"].size(0)), "gen": gen, "train": info, "test": test})
    print(f"[{a.arm} It{it}] {gen} {test}", flush=True)
    save_json(res, out)
print("saved", out)
