"""TUL with 6 rounds (also TrajGPT on GeoLife). Per-round synthesis budget K = floor(alpha * N0) (N0 = original train size, fixed outside the loop),
as in ROTAN's per_iter_add. Implemented WITHOUT touching the old generators: they compute the cap as
int(round(N_cur * max_alpha)), so we pass max_alpha = K / N_cur, which makes the cap exactly K every round.
(GeoLife: n_trials = min(2*N_cur, 3*K) follows from the same cap.)

combos : s2tul_sydney, s2tul_nyc, maintul_sydney, maintul_nyc, trajgpt_geolife (ratios in ALPHA_STEPS)
arms   : retrain (new model per round, default trainer), ft (continue from previous weights), nofid (fidelity off)
         6 rounds, cumulative pool, gen seed 42+100*it (+50 for nofid), train seed 42+it.
TUL    : generate_s2tul_rsi(tau=clip(0.005|L|,5,50), top_k=5, w_syn=0.5); FT = finetune_3rounds (lr 2e-4, 40 ep, patience 8, eval 2).
GeoLife: fidelity_ablation gen_trajgpt_geolife (bit-identical to generate_trajgpt_rsi), tau=20, v_max=120, w_syn=0.5;
         FT = run_finetune_3rounds run_generation_ft TrajGPT (lr 2e-4, 40 ep, bs 64, patience 8, eval 2, w_syn 0.30).
         --variant no_phys / no_self / rsir_step = fidelity_ablation fidelity-layer ablation (retrain arm).
--w_syn / --tau override for the sensitivity reruns (tau=inf -> no tau filtering, as in sensitivity_weight_threshold).
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # repo root
from retraj_paths import ROOT_DIR, DATA_DIR
import argparse
import copy
import json
import math
import os
import sys
import time

import torch

ROOT = ROOT_DIR
BIG = 10 ** 9
COMBOS = ["s2tul_sydney", "s2tul_nyc", "maintul_sydney", "maintul_nyc", "trajgpt_geolife"]
# synthesis ratio per round, in steps of 0.05 of the original training size N0
ALPHA_STEPS = {"s2tul_sydney": 9, "s2tul_nyc": 9, "maintul_sydney": 9, "maintul_nyc": 9, "trajgpt_geolife": 17}


def dump(obj, path):
    tmp = path + ".tmp"
    json.dump(obj, open(tmp, "w"), indent=2)
    os.replace(tmp, path)


def budget(combo, N0):
    """Per-round cap K = floor(alpha * N0), integer arithmetic throughout."""
    steps = ALPHA_STEPS[combo]
    return {"N0": N0, "alpha_used": round(steps * 0.05, 2), "K": steps * N0 // 20}


def run_tul(combo, arm, device, out, res, iters, w_syn, tau_ov, smoke):
    from run_s2tul_rsi import S2TUL, evaluate_s2tul, generate_s2tul_rsi, load_tul_tensors, set_seed, train_s2tul
    from run_maintul_and_brightkite import MainTUL, train_maintul
    mtype, city = combo.split("_")
    splits, num_locs, num_users, c_norm = load_tul_tensors(f"{DATA_DIR}/{city}.pkl", max_len=64, device=device)
    cls = MainTUL if mtype == "maintul" else S2TUL
    trainer = train_maintul if mtype == "maintul" else train_s2tul
    N0 = int(splits["train"]["uids"].size(0))
    bud = budget(combo, N0); K = bud["K"]
    tau_def = max(5, min(50, int(0.005 * num_locs)))
    tau = tau_def if tau_ov is None else (BIG if tau_ov == "inf" else int(tau_ov))
    sm = {"max_epochs": 2} if smoke else {}
    res.update(**bud, tau=("inf" if tau == BIG else tau), tau_default=tau_def, w_syn=w_syn)
    set_seed(42)
    bm = cls(num_locs, num_users).to(device)
    bm, bi = trainer(bm, splits["train"], splits["val"], c_norm, device, tag=f"{combo}-Base", **sm)
    res["iters"].append({"iter": 0, "n": N0, "added": 0, "train": bi, "test": evaluate_s2tul(bm, splits["test"], c_norm)})
    dump(res, out)
    cm = copy.deepcopy(bm)
    pool = {k: v.clone() for k, v in splits["train"].items()}
    use_f = arm != "nofid"
    for it in range(1, iters + 1):
        n_cur = int(pool["uids"].size(0))
        pool, gs = generate_s2tul_rsi(cm, pool, c_norm, device, fidelity_control=use_f, tau=tau, top_k=5,
                                      max_alpha=K / n_cur, w_syn=w_syn, seed=42 + it * 100 + (0 if use_f else 50))
        gs["n_candidates"] = 3 * n_cur
        gs["pass_rate"] = round(gs["raw_accepted"] / max(1, 3 * n_cur), 4)
        set_seed(42 + it)
        if arm == "ft":
            nm = copy.deepcopy(cm)
            nm, ti = trainer(nm, pool, splits["val"], c_norm, device, max_epochs=2 if smoke else 40, lr=2e-4, patience=8, eval_every=2, tag=f"{combo}-FT-It{it}")
        else:
            nm = cls(num_locs, num_users).to(device)
            nm, ti = trainer(nm, pool, splits["val"], c_norm, device, tag=f"{combo}-{arm}-It{it}", **sm)
        te = evaluate_s2tul(nm, splits["test"], c_norm)
        res["iters"].append({"iter": it, "n": int(pool["uids"].size(0)), "added": gs["kept"], "gen": gs, "train": ti, "test": te})
        cm = nm
        print(f"[{res['tag']} It{it}] A1={te['acc@1']:.4f} A5={te['acc@5']:.4f} F1={te['macro_f1']:.4f} gen={gs}", flush=True)
        dump(res, out)


def run_geolife(arm, variant, device, out, res, iters, w_syn, tau_ov, smoke, base_ckpt):
    from run_trajgpt_geolife_rsi import TrajGPTVisit, build_geolife_tensors, evaluate_trajgpt_geolife, generate_trajgpt_rsi, set_seed, train_trajgpt
    from fidelity_ablation import FLAGS, gen_trajgpt_geolife
    splits, num_vocab, c_m, c_norm = build_geolife_tensors(f"{DATA_DIR}/geolife_trajgpt", win_len=64, stride=16, device=device)
    ev = lambda m: evaluate_trajgpt_geolife(m, splits["test"], c_m, c_norm, num_vocab, device, gen_eval=True, seed=777)
    N0 = int(len(splits["train"]["reg"]))
    bud = budget("trajgpt_geolife", N0); K = bud["K"]
    if arm == "ft" and w_syn is None:
        w_syn = 0.30
    w_syn = 0.5 if w_syn is None else w_syn
    fl = dict(FLAGS[variant])
    tau = 20
    if tau_ov is not None:
        if tau_ov == "inf":
            fl["self_mode"] = "none"
        else:
            tau = int(tau_ov)
    if arm == "nofid":
        fl = {"fidelity_control": False}
    sm = {"max_epochs": 2} if smoke else {}
    res.update(**bud, tau=("inf" if tau_ov == "inf" else tau), w_syn=w_syn, flags=fl)
    bm = TrajGPTVisit(num_vocab, max_len=64).to(device)
    if base_ckpt and os.path.exists(base_ckpt) and not smoke:
        bm.load_state_dict(torch.load(base_ckpt, map_location=device)); bi = {"loaded": base_ckpt}
    else:
        set_seed(42); bm, bi = train_trajgpt(bm, splits["train"], splits["val"], c_m, c_norm, num_vocab, device, tag="Base", **sm)
    res["iters"].append({"iter": 0, "n": N0, "added": 0, "train": bi, "test": ev(bm)})
    dump(res, out)
    cm = copy.deepcopy(bm)
    pool = {k: v.clone() for k, v in splits["train"].items()}
    for it in range(1, iters + 1):
        n_cur = int(len(pool["reg"]))
        sd = 42 + it * 100 + (50 if arm == "nofid" else 0)
        if variant == "full" and tau_ov != "inf":   # original generator (main table / run_finetune_3rounds / no_fidelity arm)
            pool, gs = generate_trajgpt_rsi(cm, pool, c_m, c_norm, device, fidelity_control=(arm != "nofid"), max_alpha=K / n_cur,
                                            w_syn=w_syn, v_max_kmh=120.0, tau=tau, seed=sd)
            gs["pass_rate"] = round(gs["passed"] / max(1, gs["raw_trials"]), 4) if arm != "nofid" else 1.0
        else:                                        # fidelity_ablation switchable copy (layer ablation, tau=inf)
            pool, gs = gen_trajgpt_geolife(cm, pool, c_m, c_norm, device, phys=fl["phys"], self_mode=fl["self_mode"], max_alpha=K / n_cur,
                                           w_syn=w_syn, v_max_kmh=120.0, tau=tau, seed=sd)
        set_seed(42 + it)
        if arm == "ft":
            nm = copy.deepcopy(cm)
            nm, ti = train_trajgpt(nm, pool, splits["val"], c_m, c_norm, num_vocab, device, max_epochs=2 if smoke else 40,
                                   batch_size=64, lr=2e-4, patience=8, eval_every=2, tag=f"geolife-FT-It{it}")
        else:
            nm = TrajGPTVisit(num_vocab, max_len=64).to(device)
            nm, ti = train_trajgpt(nm, pool, splits["val"], c_m, c_norm, num_vocab, device, tag=f"geolife-{arm}-It{it}", **sm)
        te = ev(nm)
        res["iters"].append({"iter": it, "n": int(len(pool["reg"])), "added": gs["kept"], "gen": gs, "train": ti, "test": te})
        cm = nm
        print(f"[{res['tag']} It{it}] MeanJSD={te['mean_jsd']:.5f} gen={gs}", flush=True)
        dump(res, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--combo", choices=COMBOS, required=True)
    p.add_argument("--arm", choices=["retrain", "ft", "nofid"], default="retrain")
    p.add_argument("--variant", choices=["full", "no_phys", "no_self", "rsir_step"], default="full")
    p.add_argument("--w_syn", type=float, default=None)
    p.add_argument("--tau", default=None)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--dir", required=True)
    p.add_argument("--iters", type=int, default=6)
    p.add_argument("--base_ckpt", default=None)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    tag = f"{a.combo}__{a.arm}"
    if a.variant != "full":
        tag += f"__{a.variant}"
    if a.w_syn is not None:
        tag += f"__wsyn{a.w_syn}"
    if a.tau is not None:
        tag += f"__tau{a.tau}"
    os.makedirs(a.dir, exist_ok=True)
    out = os.path.join(a.dir, f"{tag}.json")
    if os.path.exists(out) and not a.smoke:
        sys.exit(f"refuse to overwrite {out}")
    res = {"tag": tag, "combo": a.combo, "arm": a.arm, "variant": a.variant, "seed": 42, "smoke": a.smoke,
           "budget": "at most K = floor(alpha_used*N0) new per round; alpha_used = (N6-N0)/(6*N0) rounded to nearest 0.05; fewer kept if fewer pass", "iters": []}
    t0 = time.time()
    dev = torch.device(f"cuda:{a.gpu}")
    if a.combo == "trajgpt_geolife":
        run_geolife(a.arm, a.variant, dev, out, res, a.iters, a.w_syn, a.tau, a.smoke, a.base_ckpt)
    else:
        run_tul(a.combo, a.arm, dev, out, res, a.iters, 0.5 if a.w_syn is None else a.w_syn, a.tau, a.smoke)
    res["elapsed_sec"] = round(time.time() - t0, 1); res["done"] = True
    dump(res, out)
    print("DONE", tag, flush=True)
