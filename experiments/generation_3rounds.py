"""Generation on Foursquare-NYC, 3 rounds: trains the Base model, then ReTraj-FT and No-Fidelity-FT from it.
Base, model init order, seeds and optimiser settings are run_t4_nyc_poi_gen's (baselines/trajgpt/run_t4_nyc_poi_gen.py main); original functions imported unchanged.
Arms, both from the same Base, 3 rounds, pool = original train set each round:
  st_rsi_ft : control rerun of run_t4_nyc_poi_gen ST-RSI-FT (120 km/h, consecutive cap 4, tau 50, gen seed 500+it, train seed 142+it)
  nofid_ft  : the same call with fidelity_control=False (no Phi_phys, no Phi_self; random selection of target_n), same seeds
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # repo root
from retraj_paths import ROOT_DIR, DATA_DIR
import argparse, copy, json, os, sys, time
import torch
ROOT = ROOT_DIR
import run_t4_nyc_poi_gen as RN


def dump(o, p):
    json.dump(o, open(p + ".tmp", "w"), indent=2); os.replace(p + ".tmp", p)


p = argparse.ArgumentParser()
p.add_argument("--model", choices=["TrajGPT", "VOLUNTEER"], required=True)
p.add_argument("--gpu", type=int, required=True); p.add_argument("--dir", required=True); p.add_argument("--smoke", action="store_true")
a = p.parse_args()
dev = torch.device(f"cuda:{a.gpu}"); is_vol = a.model == "VOLUNTEER"
os.makedirs(a.dir, exist_ok=True)
out = f"{a.dir}/generation_3rounds_nyc_{a.model.lower()}_s42.json"; ck = f"{a.dir}/base_nyc_{a.model.lower()}_s42.pt"
if not a.smoke and (os.path.exists(out) or os.path.exists(ck)): sys.exit("refuse to overwrite")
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


t0 = time.time()
RN.set_seed(42); bm = make(); bm, bi = fit(bm, tr, 1.5e-3 if is_vol else 1e-3, 70)
torch.save(bm.state_dict(), ck)
res = {"model": a.model, "seed": 42, "smoke": a.smoke, "meta": meta, "base_ckpt": ck, "base": {"train": bi, "test": ev(bm, te), "val": ev(bm, va)},
       "st_rsi_ft": [], "nofid_ft": []}
print(f"[{a.model} Base] {res['base']['test']['mean_jsd']}", flush=True)
ft_lr = 3e-4 if is_vol else 2e-4
for arm, fid in (("st_rsi_ft", True), ("nofid_ft", False)):
    cur = make(); cur.load_state_dict(copy.deepcopy(bm.state_dict()))
    for it in range(1, 2 if a.smoke else 4):
        aug, g = RN.generate_rsi_nyc(cur, is_vol, tr, c_m, c_norm, dev, fidelity_control=fid, max_alpha=0.35, w_syn=0.5, v_max_kmh=120.0, tau=50, seed=500 + it)
        RN.set_seed(142 + it); nm = make(); nm.load_state_dict(copy.deepcopy(cur.state_dict()))
        nm, ti = fit(nm, aug, ft_lr, 30)
        te_r, va_r = ev(nm, te), ev(nm, va)
        res[arm].append({"iter": it, "added": int(len(aug["reg"]) - len(tr["reg"])), "gen": g, "train": ti, "test": te_r, "val": va_r})
        print(f"[{a.model} {arm} It{it}] " + " / ".join(f"{te_r[k]:.5f}" for k in ("loc_jsd", "dist_jsd", "rad_jsd", "dur_jsd", "mean_jsd")) + f" val={va_r['mean_jsd']:.5f} gen={g} added={res[arm][-1]['added']}", flush=True)
        cur = nm; dump(res, out)
res["done"] = True; res["elapsed_sec"] = round(time.time() - t0, 1); dump(res, out)
print("DONE", a.model, flush=True)
