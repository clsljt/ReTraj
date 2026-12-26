"""Next-location prediction (ROTAN, GETNext).

  --arm retrain  ReTraj: a new model is trained on the enlarged data each round
  --arm ft       ReTraj-FT: training continues from the previous round's weights
  --arm nofid    no fidelity control
  --arm no_phys / no_self  drop the physical constraints / the self-consistency check (ROTAN only)
The paper uses 6 rounds for ROTAN on NYC (--iters 6) and 3 rounds otherwise. --alpha and --w_syn give the sensitivity study.
"""
import argparse
import copy
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # repo root

import torch

from retraj_paths import DATA_DIR
from common import save_json, set_seed
from getnext import GETNext, build_flow_graph_sparse
from rotan import ROTAN, evaluate_rotan, generate_nextloc, generate_rotan, generate_rotan_ablation, load_checkin_tensors, train_rotan

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--model", choices=["rotan", "getnext"], required=True)
p.add_argument("--city", choices=["sydney", "nyc"], required=True)
p.add_argument("--arm", choices=["retrain", "ft", "nofid", "no_phys", "no_self"], default="retrain")
p.add_argument("--alpha", type=float, default=None, help="default 0.25 (0.35 for ft)")
p.add_argument("--w_syn", type=float, default=None, help="default 0.5 (0.35 for ft)")
p.add_argument("--iters", type=int, default=3)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--gpu", type=int, default=0)
p.add_argument("--out", default=None, help="result file (default: outputs/nextloc/<settings>.json)")
p.add_argument("--smoke", action="store_true", help="2 epochs and 1 round, only checks the pipeline")
a = p.parse_args()
if a.arm in ("no_phys", "no_self") and a.model != "rotan":
    p.error("--arm no_phys / no_self is implemented for ROTAN only")

device = torch.device(f"cuda:{a.gpu}")
w_syn = a.w_syn if a.w_syn is not None else (0.35 if a.arm == "ft" else 0.5)
alpha = a.alpha if a.alpha is not None else (0.35 if a.arm == "ft" else 0.25)
out = a.out or f"outputs/nextloc/{a.model}_{a.city}_{a.arm}_alpha{alpha:g}_w{w_syn:g}_s{a.seed}.json"
short = {"max_epochs": 2} if a.smoke else {}

splits, num_locs, num_users, c_deg, c_norm = load_checkin_tensors(f"{DATA_DIR}/{a.city}.pkl", max_len=64, device=device)
N0 = len(splits["train"]["uids"])
K = int(round(N0 * 0.25)) if a.alpha is None else int(round(alpha * 100)) * N0 // 100
tau = max(5, min(50, int(0.005 * num_locs)))
fid = a.arm != "nofid"


def new_model(data):
    if a.model == "rotan":
        return ROTAN(num_locs, num_users).to(device)
    # GETNext: the POI flow graph is rebuilt from the current training data
    return GETNext(num_locs, num_users, build_flow_graph_sparse(data["in_locs"], data["tgt_locs"], num_locs, device)).to(device)


def synthesize(model, pool, it):
    seed = a.seed + it * 100 + (0 if fid else 50)
    if a.arm == "ft" or a.model == "getnext":     # at most alpha * (current pool size) new samples
        return generate_nextloc(model, pool, c_deg, c_norm, device, fidelity_control=fid, tau=tau, top_k=5, v_max_kmh=60.0,
                                max_alpha=alpha, w_syn=w_syn, seed=seed)
    if a.arm in ("no_phys", "no_self"):
        return generate_rotan_ablation(model, pool, c_deg, c_norm, device, phys=a.arm != "no_phys", use_self=a.arm != "no_self",
                                       tau=tau, top_k=10, target_add=K, w_syn=w_syn, seed=seed)
    return generate_rotan(model, pool, c_deg, c_norm, device, fidelity_control=fid, tau=tau, top_k=10, target_add=K, w_syn=w_syn, seed=seed)


set_seed(a.seed)
model = new_model(splits["train"])
model, info = train_rotan(model, splits["train"], splits["val"], c_norm, device, tag="Base", **short)
res = {"args": vars(a), "alpha": alpha, "w_syn": w_syn, "N0": N0, "tau": tau,
       "iters": [{"iter": 0, "n": N0, "train": info, "test": evaluate_rotan(model, splits["test"], c_norm)}]}
print("[Base]", res["iters"][0]["test"], flush=True)
pool = {k: v.clone() for k, v in splits["train"].items()}
for it in range(1, (1 if a.smoke else a.iters) + 1):
    pool, gen = synthesize(model, pool, it)
    set_seed(a.seed + it)
    if a.arm == "ft":
        new = copy.deepcopy(model)
        kw = {"max_epochs": 40, "batch_size": 256, "lr": 2e-4, "patience": 8, "eval_every": 2, **short}
    else:
        new, kw = new_model(pool), short
    model, info = train_rotan(new, pool, splits["val"], c_norm, device, tag=f"{a.arm}-It{it}", **kw)
    test = evaluate_rotan(model, splits["test"], c_norm)
    res["iters"].append({"iter": it, "n": len(pool["uids"]), "gen": gen, "train": info, "test": test})
    print(f"[{a.arm} It{it}] {gen} {test}", flush=True)
    save_json(res, out)
print("saved", out)
