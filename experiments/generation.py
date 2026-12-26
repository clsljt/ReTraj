"""Trajectory generation on Foursquare-NYC (TrajGPT, VOLUNTEER).

  --arm retrain / nofid        ReTraj / no fidelity control, a new model is trained each round
  --arm ft / nofid_ft          the same, continuing from the previous round's weights
  --arm no_phys / no_self      ft without the physical constraints / the self-consistency check
"""
import argparse
import copy
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # repo root

import torch

from retraj_paths import DATA_DIR
from common import save_json, set_seed
from trajgpt import TrajGPT, build_nyc_poi_tensors, evaluate_trajgpt, generate_trajgpt, generate_trajgpt_ablation, train_trajgpt
from volunteer import VOLUNTEER, evaluate_volunteer, train_volunteer

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--model", choices=["trajgpt", "volunteer"], required=True)
p.add_argument("--arm", choices=["retrain", "nofid", "ft", "nofid_ft", "no_phys", "no_self"], default="ft")
p.add_argument("--iters", type=int, default=6)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--gpu", type=int, default=0)
p.add_argument("--out", default=None, help="result file (default: outputs/generation/<settings>.json)")
p.add_argument("--smoke", action="store_true", help="2 epochs and 1 round, only checks the pipeline")
a = p.parse_args()

device = torch.device(f"cuda:{a.gpu}")
out = a.out or f"outputs/generation/{a.model}_{a.arm}_s{a.seed}.json"
vol = a.model == "volunteer"
retrain = a.arm in ("retrain", "nofid")
tr, va, te, c_m, c_norm, num_vocab, _ = build_nyc_poi_tensors(f"{DATA_DIR}/nyc.pkl", win_len=32, stride=16, device=device)


def new_model():
    if vol:
        return VOLUNTEER(num_vocab, d_model=256, d_latent=64, dropout=0.15).to(device)
    return TrajGPT(num_vocab, d_model=256, nhead=4, num_layers=4, dropout=0.15).to(device)


def fit(model, data, lr, epochs):
    return (train_volunteer if vol else train_trajgpt)(model, data, va, c_m, c_norm, num_vocab, device, max_epochs=2 if a.smoke else epochs,
                                                       batch_size=128, lr=lr, patience=10, eval_every=2)


def test(model):
    return (evaluate_volunteer if vol else evaluate_trajgpt)(model, te, c_m, c_norm, num_vocab, device, gen_eval=True, seed=777)


base_lr, ft_lr = (1.5e-3, 3e-4) if vol else (1e-3, 2e-4)
gen_seed = {"nofid": 200, "retrain": 300}.get(a.arm, 500) + 100 * (a.seed - 42)
kw = dict(max_alpha=0.35, w_syn=0.5, v_max_kmh=120.0, tau=50)

set_seed(a.seed)
model, info = fit(new_model(), tr, base_lr, 70)
res = {"args": vars(a), "iters": [{"iter": 0, "train": info, "test": test(model)}]}
print("[Base]", res["iters"][0]["test"], flush=True)
for it in range(1, (1 if a.smoke else a.iters) + 1):
    if a.arm in ("no_phys", "no_self"):
        data, gen = generate_trajgpt_ablation(model, vol, tr, c_m, c_norm, device, phys=a.arm != "no_phys",
                                              self_mode="none" if a.arm == "no_self" else "any", seed=gen_seed + it, **kw)
    else:
        data, gen = generate_trajgpt(model, vol, tr, c_m, c_norm, device, fidelity_control=not a.arm.startswith("nofid"), seed=gen_seed + it, **kw)
    set_seed(a.seed + it + (0 if retrain else 100))
    new = new_model()
    if not retrain:
        new.load_state_dict(copy.deepcopy(model.state_dict()))
    model, info = fit(new, data, base_lr if retrain else ft_lr, 70 if retrain else 30)
    r = test(model)
    res["iters"].append({"iter": it, "added": int(len(data["reg"]) - len(tr["reg"])), "gen": gen, "train": info, "test": r})
    print(f"[{a.arm} It{it}] {gen} {r}", flush=True)
    save_json(res, out)
print("saved", out)
