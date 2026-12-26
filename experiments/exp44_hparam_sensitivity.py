"""EXP-44: one-at-a-time hyper-parameter sensitivity (seed 42), protocol = main-table +ReTraj row of each task.

  t1 S2TUL Sydney  : baselines/s2tul/run_s2tul_paper_suite.py multi_iter st_rsi arm: 6 rounds retrain, cumulative pool,
                     generate_s2tul_rsi(fidelity_control=True, tau=clip(0.005|L|,5,50)=11, top_k=5, max_alpha=0.25 (of current pool),
                     w_syn=0.5, seed=42+100*it), train seed 42+it. rho (top_tau_rate>=0.40) fixed.
  t3 ROTAN NYC     : baselines/rotan/run_rotan_multi_iter.py (nyc_6iter): 6 rounds retrain, target_add=round(alpha*N0) per round,
                     tau=34, top_k=10, w_syn=0.5. Generator = exp43 gen_rotan (bit-identical to the original).
  t4 TrajGPT GeoLife: baselines/trajgpt/run_trajgpt_geolife_rsi.py main(): 6 rounds retrain, max_alpha=0.35 (of current pool),
                     tau=20, v_max=120, w_syn=0.5. Generator = exp43 gen_trajgpt_geolife (bit-identical).
  t2 TrajBERT Chengdu: see run_t2 below.
tau = inf means "no tau filtering": rank<=tau always true (S2TUL / ROTAN keep their score-based selection),
GeoLife drops the any_future_hit check.
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # repo root
from retraj_paths import ROOT_DIR, DATA_DIR, RAW_DIR
import argparse
import copy
import json
import os
import sys
import time

import torch

ROOT = ROOT_DIR

BIG = 10 ** 9
DEFAULTS = {"t2": {"w_syn": 0.5, "alpha": 0.3, "tau": 3},
            "t1": {"w_syn": 0.5, "alpha": 0.25, "tau": 11},
            "t3": {"w_syn": 0.5, "alpha": 0.25, "tau": 34},
            "t4": {"w_syn": 0.5, "alpha": 0.35, "tau": 20}}


def dump(obj, path):
    tmp = path + ".tmp"
    json.dump(obj, open(tmp, "w"), indent=2)
    os.replace(tmp, path)


def run_t1(hp, device, out, res, iters, smoke):
    from run_s2tul_rsi import S2TUL, evaluate_s2tul, generate_s2tul_rsi, load_tul_tensors, set_seed, train_s2tul
    splits, num_locs, num_users, c_norm = load_tul_tensors(f"{DATA_DIR}/sydney.pkl", max_len=64, device=device)
    res["tau_default"] = max(5, min(50, int(0.005 * num_locs)))
    kw = {"max_epochs": 2} if smoke else {}
    set_seed(42)
    bm = S2TUL(num_locs, num_users).to(device)
    bm, bi = train_s2tul(bm, splits["train"], splits["val"], c_norm, device, tag="S2TUL-MI-Iter0", **kw)
    res["iters"].append({"iter": 0, "n": int(splits["train"]["uids"].size(0)), "train": bi, "test": evaluate_s2tul(bm, splits["test"], c_norm)})
    dump(res, out)
    cm = copy.deepcopy(bm)
    pool = {k: v.clone() for k, v in splits["train"].items()}
    tau = BIG if hp["tau"] is None else hp["tau"]
    for it in range(1, iters + 1):
        n_prev = int(pool["uids"].size(0))
        pool, gs = generate_s2tul_rsi(cm, pool, c_norm, device, fidelity_control=True, tau=tau, top_k=5,
                                      max_alpha=hp["alpha"], w_syn=hp["w_syn"], seed=42 + it * 100)
        gs["n_candidates"] = 3 * n_prev
        gs["pass_rate"] = round(gs["raw_accepted"] / max(1, 3 * n_prev), 4)
        set_seed(42 + it)
        nm = S2TUL(num_locs, num_users).to(device)
        nm, ti = train_s2tul(nm, pool, splits["val"], c_norm, device, tag=f"S2TUL-MI-st_rsi-It{it}", **kw)
        te = evaluate_s2tul(nm, splits["test"], c_norm)
        res["iters"].append({"iter": it, "n": int(pool["uids"].size(0)), "gen": gs, "train": ti, "test": te})
        cm = nm
        print(f"[t1 {res['tag']} It{it}] {te} gen={gs}", flush=True)
        dump(res, out)


def run_t3(hp, device, out, res, iters, smoke, base_ckpt):
    from run_rotan_rsi import ROTAN, evaluate_rotan, load_checkin_tensors, set_seed, train_rotan
    from exp43_fidelity_layer_ablation import gen_rotan
    splits, num_locs, num_users, c_deg, c_norm = load_checkin_tensors(f"{DATA_DIR}/nyc.pkl", max_len=64, device=device)
    N0 = len(splits["train"]["uids"])
    res["tau_default"] = max(5, min(50, int(0.005 * num_locs)))
    kw = {"max_epochs": 2} if smoke else {}
    bm = ROTAN(num_locs, num_users).to(device)
    if base_ckpt and os.path.exists(base_ckpt) and not smoke:
        bm.load_state_dict(torch.load(base_ckpt, map_location=device)); bi = {"loaded": base_ckpt}
    else:
        set_seed(42); bm, bi = train_rotan(bm, splits["train"], splits["val"], c_norm, device, tag="ROTAN-Base", **kw)
    res["iters"].append({"iter": 0, "n": N0, "train": bi, "test": evaluate_rotan(bm, splits["test"], c_norm)})
    dump(res, out)
    cm = copy.deepcopy(bm)
    pool = {k: v.clone() for k, v in splits["train"].items()}
    tau = BIG if hp["tau"] is None else hp["tau"]
    for it in range(1, iters + 1):
        pool, gs = gen_rotan(cm, pool, c_deg, c_norm, device, phys=True, use_self=True, tau=tau, top_k=10,
                             target_add=int(round(N0 * hp["alpha"])), w_syn=hp["w_syn"], seed=42 + it * 100)
        set_seed(42 + it)
        nm = ROTAN(num_locs, num_users).to(device)
        nm, ti = train_rotan(nm, pool, splits["val"], c_norm, device, tag=f"ROTAN-{res['tag']}-It{it}", **kw)
        te = evaluate_rotan(nm, splits["test"], c_norm)
        res["iters"].append({"iter": it, "n": int(len(pool["uids"])), "gen": gs, "train": ti, "test": te})
        cm = nm
        print(f"[t3 {res['tag']} It{it}] {te} gen={gs}", flush=True)
        dump(res, out)


def run_t4(hp, device, out, res, iters, smoke, base_ckpt):
    from run_trajgpt_geolife_rsi import TrajGPTVisit, build_geolife_tensors, evaluate_trajgpt_geolife, set_seed, train_trajgpt
    from exp43_fidelity_layer_ablation import gen_trajgpt_geolife
    splits, num_vocab, c_m, c_norm = build_geolife_tensors(f"{DATA_DIR}/geolife_trajgpt", win_len=64, stride=16, device=device)
    kw = {"max_epochs": 2} if smoke else {}
    ev = lambda m: evaluate_trajgpt_geolife(m, splits["test"], c_m, c_norm, num_vocab, device, gen_eval=True, seed=777)
    bm = TrajGPTVisit(num_vocab, max_len=64).to(device)
    if base_ckpt and os.path.exists(base_ckpt) and not smoke:
        bm.load_state_dict(torch.load(base_ckpt, map_location=device)); bi = {"loaded": base_ckpt}
    else:
        set_seed(42); bm, bi = train_trajgpt(bm, splits["train"], splits["val"], c_m, c_norm, num_vocab, device, tag="Base", **kw)
    res["iters"].append({"iter": 0, "n": int(len(splits["train"]["reg"])), "train": bi, "test": ev(bm)})
    dump(res, out)
    cm = copy.deepcopy(bm)
    pool = {k: v.clone() for k, v in splits["train"].items()}
    self_mode = "none" if hp["tau"] is None else "any"
    tau = 20 if hp["tau"] is None else hp["tau"]
    for it in range(1, iters + 1):
        pool, gs = gen_trajgpt_geolife(cm, pool, c_m, c_norm, device, phys=True, self_mode=self_mode, max_alpha=hp["alpha"],
                                       w_syn=hp["w_syn"], v_max_kmh=120.0, tau=tau, seed=42 + it * 100)
        set_seed(42 + it)
        nm = TrajGPTVisit(num_vocab, max_len=64).to(device)
        nm, ti = train_trajgpt(nm, pool, splits["val"], c_m, c_norm, num_vocab, device, tag=f"{res['tag']}-It{it}", **kw)
        te = ev(nm)
        res["iters"].append({"iter": it, "n": int(len(pool["reg"])), "gen": gs, "train": ti, "test": te})
        cm = nm
        print(f"[t4 {res['tag']} It{it}] MeanJSD={te['mean_jsd']:.5f} gen={gs}", flush=True)
        dump(res, out)


def run_t2(hp, device, out, res, iters, smoke):
    """Copy of baselines/trajbert/run_trajbert_multi_iter.py (st_rsi arm), the script behind
    outputs/trajbert/chengdu_n2000_multi_iter_s42.json (main-table Base 107.67): n_train=2000, tau=3, rho=0.75, top_k=3,
    per_iter_syn=600 (= alpha 0.3 of N0=2000), syn_weight=0.5, MAE gate max(100, 1.05*val_mae), keep lowest anchor-MAE."""
    import numpy as np
    from run_trajbert_rsi import SpatialGridMapper, TrajBERT, evaluate_trajbert, set_seed
    from run_trajbert_rsi_converged import generate_trajbert_rsi_capped, train_trajbert_converged
    city = "chengdu"
    base_dir = f"{RAW_DIR}/{city}/TrajBERT"
    tr_npz = np.load(os.path.join(base_dir, f"TrajBERT_{city}_train.npz"))
    te_npz = np.load(os.path.join(base_dir, f"TrajBERT_{city}_test.npz"))
    full_tr = tr_npz["traj"] + tr_npz["miss_label"]
    valid_tr = (tr_npz["attn_mask"] | tr_npz["miss_mask"]).astype(np.int64)
    val_start = len(full_tr) - 2000
    tr_slice, va_slice = slice(0, min(2000, val_start)), slice(val_start, len(full_tr))
    tr_full, tr_vm = full_tr[tr_slice], valid_tr[tr_slice]
    va_full, va_am, va_mm, va_vm = full_tr[va_slice], tr_npz["attn_mask"][va_slice], tr_npz["miss_mask"][va_slice], valid_tr[va_slice]
    te_full, te_am, te_mm = te_npz["traj"] + te_npz["miss_label"], te_npz["attn_mask"], te_npz["miss_mask"]
    te_vm = (te_am | te_mm).astype(np.int64)
    mapper = SpatialGridMapper(cell_deg=0.001); mapper.fit(tr_full, tr_vm)
    tr_g = torch.tensor(mapper.encode_grids(tr_full, tr_vm), dtype=torch.long)
    va_g = torch.tensor(mapper.encode_grids(va_full, va_vm), dtype=torch.long)
    te_g = torch.tensor(mapper.encode_grids(te_full, te_vm), dtype=torch.long)
    tr_cd = torch.tensor(np.transpose(tr_full, (0, 2, 1)), dtype=torch.float32)
    va_cd = torch.tensor(np.transpose(va_full, (0, 2, 1)), dtype=torch.float32)
    te_cd = torch.tensor(np.transpose(te_full, (0, 2, 1)), dtype=torch.float32)
    tr_cn = torch.tensor(mapper.normalize_coords(tr_cd.numpy()), dtype=torch.float32)
    va_cn = torch.tensor(mapper.normalize_coords(va_cd.numpy()), dtype=torch.float32)
    te_cn = torch.tensor(mapper.normalize_coords(te_cd.numpy()), dtype=torch.float32)
    tr_v = torch.tensor(tr_vm, dtype=torch.long)
    val_pack = (va_g, va_cn, va_cd, torch.tensor(va_am, dtype=torch.long), torch.tensor(va_mm, dtype=torch.long))
    test_pack = (te_g, te_cn, te_cd, torch.tensor(te_am, dtype=torch.long), torch.tensor(te_mm, dtype=torch.long))
    mk = lambda: TrajBERT(mapper.num_vocab, max_len=150, d_model=256, nhead=8, num_layers=4, dropout=0.1).to(device)
    me = 2 if smoke else 200
    set_seed(42)
    bm, bi = train_trajbert_converged(mk(), mapper, tr_g, tr_cn, tr_v, torch.ones(len(tr_g)), val_pack, device, max_epochs=me,
                                      batch_size=64, lr=1e-3, patience=15, lr_patience=6, tag="Iter0-Base")
    res["iters"].append({"iter": 0, "n": len(tr_g), "train": bi, "test": evaluate_trajbert(bm, mapper, *test_pack, device=device)})
    dump(res, out)
    cm, cval = copy.deepcopy(bm), bi["best_val_mae"]
    pg, pcn, pv, pcd, pw = tr_g.clone(), tr_cn.clone(), tr_v.clone(), tr_cd.clone(), torch.ones(len(tr_g))
    tau = BIG if hp["tau"] is None else hp["tau"]
    per_iter = int(round(hp["alpha"] * len(tr_g)))
    for it in range(1, iters + 1):
        sg, scn, sv, gs = generate_trajbert_rsi_capped(cm, mapper, pg, pcn, pcd, pv, device, fidelity_control=True, tau=tau,
                                                       max_anchor_mae_m=max(100.0, cval * 1.05), min_anchor_top_tau_rate=0.75,
                                                       top_k=3, trials_per_traj=2, max_count=per_iter, seed=42 + it * 100)
        gs["pass_rate"] = round(gs["raw_accepted"] / max(1, gs["trials"]), 4)
        scd = mapper.denormalize_coords_torch(scn)
        pg, pcn, pcd, pv = torch.cat([pg, sg]), torch.cat([pcn, scn]), torch.cat([pcd, scd]), torch.cat([pv, sv])
        pw = torch.cat([pw, torch.full((len(sg),), hp["w_syn"])])
        set_seed(42 + it)
        nm, ti = train_trajbert_converged(mk(), mapper, pg, pcn, pv, pw, val_pack, device, max_epochs=me, batch_size=64,
                                          lr=1e-3, patience=15, lr_patience=6, tag=f"st_rsi-Iter{it}")
        te = evaluate_trajbert(nm, mapper, *test_pack, device=device)
        res["iters"].append({"iter": it, "n": len(pg), "gen": gs, "train": ti, "test": te})
        cm, cval = nm, ti["best_val_mae"]
        print(f"[t2 {res['tag']} It{it}] {te} gen={gs}", flush=True)
        dump(res, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["t1", "t2", "t3", "t4"], required=True)
    p.add_argument("--param", choices=["default", "w_syn", "alpha", "tau"], required=True)
    p.add_argument("--value", default=None, help="number, or 'inf' for tau")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--dir", required=True)
    p.add_argument("--iters", type=int, default=6)
    p.add_argument("--base_ckpt", default=None)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    hp = dict(DEFAULTS[a.task])
    if a.param != "default":
        if a.param == "tau":
            hp["tau"] = None if a.value == "inf" else int(a.value)
        else:
            hp[a.param] = float(a.value)
    tag = "default" if a.param == "default" else f"{a.param}={a.value}"
    os.makedirs(a.dir, exist_ok=True)
    out = os.path.join(a.dir, f"{a.task}__{tag.replace('=', '_')}.json")
    if os.path.exists(out) and not a.smoke:
        sys.exit(f"refuse to overwrite {out}")
    res = {"task": a.task, "param": a.param, "value": a.value, "tag": tag, "hp": hp, "seed": 42, "smoke": a.smoke, "iters": []}
    t0 = time.time()
    dev = torch.device(f"cuda:{a.gpu}")
    if a.task == "t1":
        run_t1(hp, dev, out, res, a.iters, a.smoke)
    elif a.task == "t2":
        run_t2(hp, dev, out, res, a.iters, a.smoke)
    elif a.task == "t3":
        run_t3(hp, dev, out, res, a.iters, a.smoke, a.base_ckpt)
    else:
        run_t4(hp, dev, out, res, a.iters, a.smoke, a.base_ckpt)
    res["elapsed_sec"] = round(time.time() - t0, 1); res["done"] = True
    dump(res, out)
    print("DONE", tag, flush=True)
