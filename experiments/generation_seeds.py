"""Generation on Foursquare-NYC, seeds 43/44, 6 rounds; settings identical to generation_6rounds except the seed.
Seed rule (fixed before running; equals generation_6rounds at s=42): Base set_seed(s); gen seed 500+100*(s-42)+it; FT set_seed(s+100+it); eval seed 777.
All arms of one (model, seed) share one saved Base.  Data split unchanged.
arm legacy_seed: NOT a result arm.  Exact run_multi_seed recipe (gen seed 10*s+it, deepcopy instead of make()+load, 3 rounds) to verify against run_multi_seed per-seed values.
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
p.add_argument("--arm", choices=["base", "ft", "nofid_ft", "ft_no_phys", "ft_no_self", "legacy_seed"], required=True)
p.add_argument("--seed", type=int, required=True); p.add_argument("--gpu", type=int, required=True); p.add_argument("--dir", required=True); p.add_argument("--smoke", action="store_true")
a = p.parse_args()
dev = torch.device(f"cuda:{a.gpu}"); is_vol = a.model == "volunteer"
os.makedirs(a.dir, exist_ok=True); out = f"{a.dir}/generation_seeds_nyc_{a.model}_{a.arm}_s{a.seed}.json"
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


ck = f"{a.dir}/base_nyc_{a.model}_s{a.seed}.pt"
if a.arm == "base":
    if os.path.exists(ck) and not a.smoke: sys.exit("refuse to overwrite base")
    RN.set_seed(a.seed); m = make(); m, ti = fit(m, tr, 1.5e-3 if is_vol else 1e-3, 70)
    torch.save(m.state_dict(), ck)
    res = {"model": a.model, "arm": "base", "seed": a.seed, "smoke": a.smoke, "train": ti, "test": ev(m, te), "val": ev(m, va), "done": True}
    dump(res, out); print(f"[{a.model} s{a.seed} base] test={res['test']['mean_jsd']} val={res['val']['mean_jsd']}", flush=True); print("DONE", flush=True); sys.exit(0)
cur = make(); cur.load_state_dict(torch.load(ck, map_location=dev))
res = {"model": a.model, "arm": a.arm, "seed": a.seed, "smoke": a.smoke, "base_ckpt": ck,
       "iters": [{"iter": 0, "test": ev(cur, te), "val": ev(cur, va)}]}
kw = dict(max_alpha=0.35, w_syn=0.5, v_max_kmh=120.0, tau=50)
t0 = time.time()
for it in range(1, 2 if a.smoke else (4 if a.arm == "legacy_seed" else 7)):
    gs = a.seed * 10 + it if a.arm == "legacy_seed" else 500 + 100 * (a.seed - 42) + it
    if a.arm in ("ft_no_phys", "ft_no_self"):
        aug, g = FA.gen_nyc(cur, is_vol, tr, c_m, c_norm, dev, seed=gs, **FA.FLAGS[a.arm[3:]], **kw)
    else:
        aug, g = RN.generate_rsi_nyc(cur, is_vol, tr, c_m, c_norm, dev, fidelity_control=a.arm != "nofid_ft", seed=gs, **kw)
    RN.set_seed(a.seed + 100 + it)
    if a.arm == "legacy_seed":
        nm = copy.deepcopy(cur)
    else:
        nm = make(); nm.load_state_dict(copy.deepcopy(cur.state_dict()))
    nm, ti = fit(nm, aug, 3e-4 if is_vol else 2e-4, 30)
    r = {"iter": it, "gen_seed": gs, "added": int(len(aug["reg"]) - len(tr["reg"])), "gen": g, "train": ti, "test": ev(nm, te), "val": ev(nm, va)}
    res["iters"].append(r); cur = nm; dump(res, out)
    print(f"[{a.model} {a.arm} s{a.seed} It{it}] test={r['test']['mean_jsd']:.5f} val={r['val']['mean_jsd']:.5f} pass={g['pass_rate']} added={r['added']}", flush=True)
res["done"] = True; res["elapsed_sec"] = round(time.time() - t0, 1); dump(res, out)
print("DONE", flush=True)
