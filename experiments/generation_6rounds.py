"""Generation on Foursquare-NYC, 6 rounds.  Settings identical to run_t4_nyc_poi_gen / fidelity_ablation / generation_3rounds; only the number of rounds changes (3 -> 6).
One process per (model, arm), all from the generation_3rounds Base checkpoint (bit-identical to run_t4_nyc_poi_gen's Base; test JSD is re-checked here).
  retrain    run_t4_nyc_poi_gen ST-RSI      gen seed 300+it, train seed 42+it, new model, base lr, 70 epochs
  ft         run_t4_nyc_poi_gen ST-RSI-FT   gen seed 500+it, train seed 142+it, previous weights, ft lr, 30 epochs
  nofid_ft   generation_3rounds             as ft with fidelity_control=False
  ft_no_phys / ft_no_self      fidelity_ablation gen_nyc with one layer off, FT settings
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # repo root
from retraj_paths import ROOT_DIR, DATA_DIR
import argparse, copy, json, os, sys, time
import torch
ROOT = ROOT_DIR
import run_t4_nyc_poi_gen as RN
import fidelity_ablation as FA


def dump(o, p):
    json.dump(o, open(p + ".tmp", "w"), indent=2); os.replace(p + ".tmp", p)


p = argparse.ArgumentParser()
p.add_argument("--model", choices=["trajgpt", "volunteer"], required=True)
p.add_argument("--arm", choices=["retrain", "ft", "nofid_ft", "ft_no_phys", "ft_no_self"], required=True)
p.add_argument("--gpu", type=int, required=True); p.add_argument("--dir", required=True); p.add_argument("--smoke", action="store_true")
a = p.parse_args()
dev = torch.device(f"cuda:{a.gpu}"); is_vol = a.model == "volunteer"
os.makedirs(a.dir, exist_ok=True); out = f"{a.dir}/generation_6rounds_nyc_{a.model}_{a.arm}_s42.json"
if os.path.exists(out) and not a.smoke: sys.exit("refuse to overwrite")
tr, va, te, c_m, c_norm, nv, meta = RN.build_nyc_poi_tensors(f"{DATA_DIR}/nyc.pkl", win_len=32, stride=16, device=dev)


def make():
    if is_vol: return RN.VOLUNTEER(nv, d_model=256, d_latent=64, dropout=0.15).to(dev)
    return RN.TrajGPTVisit(nv, d_model=256, nhead=4, num_layers=4, dropout=0.15).to(dev)


def fit(m, d, lr, ep):
    f = RN.train_volunteer if is_vol else RN.train_trajgpt
    return f(m, d, va, c_m, c_norm, nv, dev, max_epochs=2 if a.smoke else ep, batch_size=128, lr=lr, patience=10, eval_every=2)


def ev(m, sp):
    f = RN.evaluate_volunteer if is_vol else RN.evaluate_trajgpt_geolife
    return f(m, sp, c_m, c_norm, nv, dev, gen_eval=True, seed=777)


ck = f"{ROOT}/outputs/generation_3rounds/base_nyc_{a.model}_s42.pt"
cur = make(); cur.load_state_dict(torch.load(ck, map_location=dev))
res = {"model": a.model, "arm": a.arm, "seed": 42, "smoke": a.smoke, "base_ckpt": ck,
       "iters": [{"iter": 0, "test": ev(cur, te), "val": ev(cur, va)}]}
b = res["iters"][0]["test"]["mean_jsd"]; ref = {"trajgpt": 0.19979, "volunteer": 0.16858}[a.model]
print(f"[{a.model} {a.arm} base] {b}", flush=True)
if abs(b - ref) > 1.1e-5: print(f"note: base {b} differs from the reported {ref}", flush=True)
kw = dict(max_alpha=0.35, w_syn=0.5, v_max_kmh=120.0, tau=50)
t0 = time.time()
for it in range(1, 2 if a.smoke else 7):
    gs = (300 if a.arm == "retrain" else 500) + it
    if a.arm in ("ft_no_phys", "ft_no_self"):
        aug, g = FA.gen_nyc(cur, is_vol, tr, c_m, c_norm, dev, seed=gs, **FA.FLAGS[a.arm[3:]], **kw)
    else:
        aug, g = RN.generate_rsi_nyc(cur, is_vol, tr, c_m, c_norm, dev, fidelity_control=a.arm != "nofid_ft", seed=gs, **kw)
    RN.set_seed((42 if a.arm == "retrain" else 142) + it)
    nm = make()
    if a.arm == "retrain":
        nm, ti = fit(nm, aug, 1.5e-3 if is_vol else 1e-3, 70)
    else:
        nm.load_state_dict(copy.deepcopy(cur.state_dict())); nm, ti = fit(nm, aug, 3e-4 if is_vol else 2e-4, 30)
    r = {"iter": it, "added": int(len(aug["reg"]) - len(tr["reg"])), "gen": g, "train": ti, "test": ev(nm, te), "val": ev(nm, va)}
    res["iters"].append(r); cur = nm; dump(res, out)
    print(f"[{a.model} {a.arm} It{it}] test={r['test']['mean_jsd']:.5f} val={r['val']['mean_jsd']:.5f} pass={g['pass_rate']} added={r['added']}", flush=True)
res["done"] = True; res["elapsed_sec"] = round(time.time() - t0, 1); dump(res, out)
print("DONE", flush=True)
