"""EXP-42: fill +ReTraj-FT rows for S2TUL / MainTUL (Foursquare Sydney, NYC) and TERI (Chengdu, 2k, 50% missing).

FT protocol follows baselines/rotan/run_exp36_st_rsi_ft.py::run_nextloc_ft:
  each round starts from the previous round's converged weights (no re-init), fine-tunes on the
  cumulative pool (D_k U synthetic_k) with ft_lr=2e-4, max_epochs=40, patience=8, eval_every=2, 3 rounds.
Synthesis + fidelity filtering use each backbone's retrain (+ReTraj) multi-round parameters unchanged:
  TUL  : generate_s2tul_rsi(fidelity_control=True, tau=clip(0.005*|L|,5,50), top_k=5, max_alpha=0.25, w_syn=0.5, seed=42+it*100)
         (baselines/s2tul/run_s2tul_paper_suite.py multi_iter, baselines/maintul/run_tul_nyc_6iter.py)
  TERI : generate_uniform_post_fidelity(tau=5, max_anchor_mae_m=max(100, 1.25*val_mae), min_rate=0.65, top_k=5,
         max_count=800, seed=42+it*100), syn weight 0.5   (baselines/teri/run_teri_uniform_fix.py)
--w_syn overrides the synthetic-sample weight (side run only).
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

import numpy as np
import torch

ROOT = ROOT_DIR

FT_LR, FT_EPOCHS, FT_PATIENCE, FT_EVAL_EVERY = 2e-4, 40, 8, 2


def dump(obj, path):
    tmp = path + ".tmp"
    json.dump(obj, open(tmp, "w"), indent=2)
    os.replace(tmp, path)


def run_tul_ft(mtype, city, device, out_p, w_syn=0.5, iters=3, smoke=False):
    from run_s2tul_rsi import S2TUL, evaluate_s2tul, generate_s2tul_rsi, load_tul_tensors, set_seed, train_s2tul
    from run_maintul_and_brightkite import MainTUL, train_maintul

    t0 = time.time()
    splits, num_locs, num_users, c_norm = load_tul_tensors(f"{DATA_DIR}/{city}.pkl", max_len=64, device=device)
    tau = max(5, min(50, int(0.005 * num_locs)))
    cls = MainTUL if mtype == "maintul" else S2TUL
    trainer = train_maintul if mtype == "maintul" else train_s2tul
    base_kw = {"max_epochs": 2} if smoke else {}
    ft_kw = dict(max_epochs=2 if smoke else FT_EPOCHS, lr=FT_LR, patience=FT_PATIENCE, eval_every=FT_EVAL_EVERY)
    gen_kw = dict(fidelity_control=True, tau=tau, top_k=5, max_alpha=0.25, w_syn=w_syn)

    set_seed(42)
    bm = cls(num_locs, num_users).to(device)
    bm, bi = trainer(bm, splits["train"], splits["val"], c_norm, device, tag=f"{mtype}-{city}-Base", **base_kw)
    b0 = evaluate_s2tul(bm, splits["test"], c_norm)
    print(f"[{mtype}-{city} Base] A1={b0['acc@1']:.4f} A5={b0['acc@5']:.4f} F1={b0['macro_f1']:.4f}", flush=True)

    res = {"model": mtype, "city": city, "seed": 42, "tau": tau, "w_syn": w_syn,
           "ft": {"lr": FT_LR, "max_epochs": ft_kw["max_epochs"], "patience": FT_PATIENCE, "eval_every": FT_EVAL_EVERY},
           "gen": {k: v for k, v in gen_kw.items()}, "smoke": smoke,
           "iters": [{"iter": 0, "n": int(splits["train"]["uids"].size(0)), "train": bi, "test": b0}]}
    dump(res, out_p)

    cm = copy.deepcopy(bm)
    pool = {k: v.clone() for k, v in splits["train"].items()}
    for it in range(1, iters + 1):
        pool, gs = generate_s2tul_rsi(cm, pool, c_norm, device, seed=42 + it * 100, **gen_kw)
        set_seed(42 + it)
        nm = copy.deepcopy(cm)  # FT: continue from previous round's converged weights
        nm, ni = trainer(nm, pool, splits["val"], c_norm, device, tag=f"{mtype}-{city}-FT-It{it}", **ft_kw)
        ti = evaluate_s2tul(nm, splits["test"], c_norm)
        res["iters"].append({"iter": it, "n": int(pool["uids"].size(0)), "gen": gs, "train": ni, "test": ti})
        cm = nm
        print(f"[{mtype}-{city} FT It{it}] A1={ti['acc@1']:.4f} A5={ti['acc@5']:.4f} F1={ti['macro_f1']:.4f} gen={gs}", flush=True)
        dump(res, out_p)
    res["elapsed_sec"] = round(time.time() - t0, 1)
    res["done"] = True
    dump(res, out_p)
    return res


def run_teri_ft(device, out_p, w_syn=0.5, iters=3, smoke=False, city="chengdu", cell_deg=0.001):
    from run_trajbert_rsi import SpatialGridMapper, set_seed
    from run_recovery_fast import evaluate_gpu_resident
    from run_teri_rsi import TERI, train_teri
    from run_teri_uniform_fix import generate_uniform_post_fidelity

    t0 = time.time()
    base_dir = f"{RAW_DIR}/{city}/TrajBERT"
    tr_npz = np.load(os.path.join(base_dir, f"TrajBERT_{city}_train.npz"))
    te_npz = np.load(os.path.join(base_dir, f"TrajBERT_{city}_test.npz"))
    full_tr = tr_npz["traj"] + tr_npz["miss_label"]
    valid_tr = (tr_npz["attn_mask"] | tr_npz["miss_mask"]).astype(np.int64)
    val_start = len(full_tr) - 2000
    tr_full, tr_vm = full_tr[:2000], valid_tr[:2000]
    va_full, va_am, va_mm, va_vm = full_tr[val_start:], tr_npz["attn_mask"][val_start:], tr_npz["miss_mask"][val_start:], valid_tr[val_start:]
    te_full, te_am, te_mm = te_npz["traj"] + te_npz["miss_label"], te_npz["attn_mask"], te_npz["miss_mask"]
    te_vm = (te_am | te_mm).astype(np.int64)

    mapper = SpatialGridMapper(cell_deg=cell_deg); mapper.fit(tr_full, tr_vm)
    tr_g = torch.tensor(mapper.encode_grids(tr_full, tr_vm), dtype=torch.long, device=device)
    va_g = torch.tensor(mapper.encode_grids(va_full, va_vm), dtype=torch.long, device=device)
    te_g = torch.tensor(mapper.encode_grids(te_full, te_vm), dtype=torch.long, device=device)
    tr_cd = torch.tensor(np.transpose(tr_full, (0, 2, 1)), dtype=torch.float32, device=device)
    va_cd = torch.tensor(np.transpose(va_full, (0, 2, 1)), dtype=torch.float32, device=device)
    te_cd = torch.tensor(np.transpose(te_full, (0, 2, 1)), dtype=torch.float32, device=device)
    tr_cn = torch.tensor(mapper.normalize_coords(np.transpose(tr_full, (0, 2, 1))), dtype=torch.float32, device=device)
    va_cn = torch.tensor(mapper.normalize_coords(np.transpose(va_full, (0, 2, 1))), dtype=torch.float32, device=device)
    te_cn = torch.tensor(mapper.normalize_coords(np.transpose(te_full, (0, 2, 1))), dtype=torch.float32, device=device)
    tr_v = torch.tensor(tr_vm, dtype=torch.long, device=device)
    vp = (va_g, va_cn, va_cd, torch.tensor(va_am, dtype=torch.long, device=device), torch.tensor(va_mm, dtype=torch.long, device=device))
    tp = (te_g, te_cn, te_cd, torch.tensor(te_am, dtype=torch.long, device=device), torch.tensor(te_mm, dtype=torch.long, device=device))

    base_kw = {"max_epochs": 2} if smoke else {}
    ft_kw = dict(max_epochs=2 if smoke else FT_EPOCHS, lr=FT_LR, patience=FT_PATIENCE, eval_every=FT_EVAL_EVERY)

    set_seed(42)
    bm = TERI(mapper.num_vocab).to(device)
    bm, bi = train_teri(bm, mapper, tr_g, tr_cn, tr_v, torch.ones(2000, device=device), vp, device, tag=f"TERI-{city}-Base", **base_kw)
    br = evaluate_gpu_resident(bm, mapper, tp)
    print(f"[TERI-{city} Base] {br}", flush=True)
    res = {"model": "teri", "city": city, "seed": 42, "n_train": 2000, "w_syn": w_syn,
           "ft": {"lr": FT_LR, "max_epochs": ft_kw["max_epochs"], "patience": FT_PATIENCE, "eval_every": FT_EVAL_EVERY},
           "gen": {"tau": 5, "max_anchor_mae_m": "max(100, 1.25*prev_best_val_mae)", "min_rate": 0.65, "top_k": 5, "max_count": 800},
           "smoke": smoke, "iters": [{"iter": 0, "n": 2000, "train": bi, "test": br}]}
    dump(res, out_p)

    cm, cmae = copy.deepcopy(bm), bi["best_val_mae"]
    pg, pcn, pcd, pv, pw = tr_g.clone(), tr_cn.clone(), tr_cd.clone(), tr_v.clone(), torch.ones(2000, device=device)
    for it in range(1, iters + 1):
        sg, scn, sv, gs = generate_uniform_post_fidelity(cm, mapper, pg, pcn, pcd, pv, device, fidelity_control=True, tau=5,
                                                         max_anchor_mae_m=max(100.0, cmae * 1.25), min_rate=0.65, top_k=5,
                                                         max_count=800, seed=42 + it * 100)
        scd = mapper.denormalize_coords_torch(scn)
        pg, pcn, pcd, pv = torch.cat([pg, sg]), torch.cat([pcn, scn]), torch.cat([pcd, scd]), torch.cat([pv, sv])
        pw = torch.cat([pw, torch.full((len(sg),), w_syn, device=device)])
        set_seed(42 + it)
        nm = copy.deepcopy(cm)  # FT: continue from previous round's converged weights
        nm, ni = train_teri(nm, mapper, pg, pcn, pv, pw, vp, device, tag=f"TERI-{city}-FT-It{it}", **ft_kw)
        tr = evaluate_gpu_resident(nm, mapper, tp)
        print(f"[TERI-{city} FT It{it}] {tr} gen={gs}", flush=True)
        res["iters"].append({"iter": it, "n": int(pg.size(0)), "gen": gs, "train": ni, "test": tr})
        cm, cmae = nm, ni["best_val_mae"]
        dump(res, out_p)
    res["elapsed_sec"] = round(time.time() - t0, 1)
    res["done"] = True
    dump(res, out_p)
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--combo", required=True, choices=["s2tul_sydney", "s2tul_nyc", "maintul_sydney", "maintul_nyc", "teri_chengdu"])
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--w_syn", type=float, default=0.5)
    p.add_argument("--out", required=True)
    p.add_argument("--iters", type=int, default=3)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if os.path.exists(a.out) and not a.smoke:
        sys.exit(f"refuse to overwrite {a.out}")
    dev = torch.device(f"cuda:{a.gpu}")
    m, c = a.combo.split("_")
    if m == "teri":
        run_teri_ft(dev, a.out, w_syn=a.w_syn, iters=a.iters, smoke=a.smoke)
    else:
        run_tul_ft(m, c, dev, a.out, w_syn=a.w_syn, iters=a.iters, smoke=a.smoke)
    print(f"DONE {a.combo} -> {a.out}", flush=True)
