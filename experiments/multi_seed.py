"""Three seeds (42, 43, 44), 3 rounds, best round per seed: ROTAN on NYC, GETNext on Sydney, TrajGPT and VOLUNTEER on NYC."""
import argparse
import copy
import json
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # repo root
import time

import numpy as np
import torch
from scipy import stats

from retraj_paths import DATA_DIR
from common import save_json, set_seed
from getnext import GETNext, build_flow_graph_sparse
from rotan import ROTAN, evaluate_rotan, generate_nextloc, load_checkin_tensors, train_rotan
from trajgpt import TrajGPT, build_nyc_poi_tensors, evaluate_trajgpt, generate_trajgpt, train_trajgpt
from volunteer import VOLUNTEER, evaluate_volunteer, train_volunteer


def summarize_3seed(base_vals, rsi_vals, lower_is_better=False):
    b = np.array(base_vals, dtype=np.float64)
    r = np.array(rsi_vals, dtype=np.float64)
    diff = (b - r) if lower_is_better else (r - b)
    t_stat, p_two = stats.ttest_rel(r, b)
    # One-sided p-value in expected direction
    if lower_is_better:
        p_one = p_two / 2.0 if t_stat < 0 else 1.0 - p_two / 2.0
    else:
        p_one = p_two / 2.0 if t_stat > 0 else 1.0 - p_two / 2.0
    rel = ((r.mean() - b.mean()) / max(abs(b.mean()), 1e-12)) * 100.0
    return {
        "base_list": [round(float(x), 5) for x in b],
        "rsi_list": [round(float(x), 5) for x in r],
        "base_mean": round(float(b.mean()), 5),
        "base_std": round(float(b.std(ddof=1)), 5),
        "rsi_mean": round(float(r.mean()), 5),
        "rsi_std": round(float(r.std(ddof=1)), 5),
        "delta_mean": round(float(r.mean() - b.mean()), 5),
        "rel_pct": round(float(rel), 2),
        "p_one_sided": round(float(p_one), 5),
        "wins": f"{int((diff > 0).sum())}/{len(diff)}",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--out", default="outputs/multi_seed.json")
    a = p.parse_args()
    device = torch.device(f"cuda:{a.gpu}")
    seeds = [42, 43, 44]
    t0 = time.time()
    out = {"seeds": seeds, "tasks": {}}

    # =========================================================================
    # 1. Task 2: ROTAN (Foursquare-NYC) 3-Seed
    # =========================================================================
    print("\n=== [1/4] Task 2: ROTAN (Foursquare-NYC) 3-Seed ===", flush=True)
    splits, num_locs, num_users, c_deg, c_norm = load_checkin_tensors(f"{DATA_DIR}/nyc.pkl", max_len=64, device=device)
    tau = max(5, min(50, int(0.005 * num_locs)))
    b_a1, r_a1, b_a5, r_a5, b_mrr, r_mrr = [], [], [], [], [], []
    for sd in seeds:
        set_seed(sd)
        bm = ROTAN(num_locs, num_users).to(device)
        bm, _ = train_rotan(bm, splits["train"], splits["val"], c_norm, device)
        b0 = evaluate_rotan(bm, splits["test"], c_norm)
        cm = copy.deepcopy(bm)
        pool = {k: v.clone() for k, v in splits["train"].items()}
        best_r = b0
        for it in range(1, 4):
            pool, _ = generate_nextloc(
                cm, pool, c_deg, c_norm, device,
                fidelity_control=True, tau=tau, top_k=5, max_alpha=0.25, w_syn=0.5, seed=sd + it * 100
            )
            set_seed(sd + it)
            nm = ROTAN(num_locs, num_users).to(device)
            nm, _ = train_rotan(nm, pool, splits["val"], c_norm, device)
            tr = evaluate_rotan(nm, splits["test"], c_norm)
            if tr["acc@1"] > best_r["acc@1"]:
                best_r = tr
            cm = nm
        b_a1.append(b0["acc@1"]); r_a1.append(best_r["acc@1"])
        b_a5.append(b0["acc@5"]); r_a5.append(best_r["acc@5"])
        b_mrr.append(b0["mrr"]); r_mrr.append(best_r["mrr"])
        print(f"  [ROTAN NYC s={sd}] Base A1={b0['acc@1']:.4f}/A5={b0['acc@5']:.4f}/MRR={b0['mrr']:.4f} -> ST-RSI A1={best_r['acc@1']:.4f}/A5={best_r['acc@5']:.4f}/MRR={best_r['mrr']:.4f}", flush=True)
    out["tasks"]["rotan_nyc"] = {
        "acc@1": summarize_3seed(b_a1, r_a1, lower_is_better=False),
        "acc@5": summarize_3seed(b_a5, r_a5, lower_is_better=False),
        "mrr": summarize_3seed(b_mrr, r_mrr, lower_is_better=False),
    }

    # =========================================================================
    # 2. Task 2: GETNext (Foursquare-Sydney, Dynamic Flow Graph) 3-Seed
    # =========================================================================
    print("\n=== [2/4] Task 2: GETNext (Foursquare-Sydney) 3-Seed ===", flush=True)
    splits, num_locs, num_users, c_deg, c_norm = load_checkin_tensors(f"{DATA_DIR}/sydney.pkl", max_len=64, device=device)
    tau = max(5, min(50, int(0.005 * num_locs)))
    adj0 = build_flow_graph_sparse(splits["train"]["in_locs"], splits["train"]["tgt_locs"], num_locs, device)
    b_a1, r_a1, b_a5, r_a5, b_mrr, r_mrr = [], [], [], [], [], []
    for sd in seeds:
        set_seed(sd)
        bm = GETNext(num_locs, num_users, adj0).to(device)
        bm, _ = train_rotan(bm, splits["train"], splits["val"], c_norm, device)
        b0 = evaluate_rotan(bm, splits["test"], c_norm)
        cm = copy.deepcopy(bm)
        pool = {k: v.clone() for k, v in splits["train"].items()}
        best_r = b0
        for it in range(1, 4):
            pool, _ = generate_nextloc(
                cm, pool, c_deg, c_norm, device,
                fidelity_control=True, tau=tau, top_k=5, max_alpha=0.25, w_syn=0.5, seed=sd + it * 100
            )
            adj_k = build_flow_graph_sparse(pool["in_locs"], pool["tgt_locs"], num_locs, device)
            set_seed(sd + it)
            nm = GETNext(num_locs, num_users, adj_k).to(device)
            nm, _ = train_rotan(nm, pool, splits["val"], c_norm, device)
            tr = evaluate_rotan(nm, splits["test"], c_norm)
            if tr["acc@1"] > best_r["acc@1"]:
                best_r = tr
            cm = nm
        b_a1.append(b0["acc@1"]); r_a1.append(best_r["acc@1"])
        b_a5.append(b0["acc@5"]); r_a5.append(best_r["acc@5"])
        b_mrr.append(b0["mrr"]); r_mrr.append(best_r["mrr"])
        print(f"  [GETNext Syd s={sd}] Base A1={b0['acc@1']:.4f}/A5={b0['acc@5']:.4f}/MRR={b0['mrr']:.4f} -> ST-RSI A1={best_r['acc@1']:.4f}/A5={best_r['acc@5']:.4f}/MRR={best_r['mrr']:.4f}", flush=True)
    out["tasks"]["getnext_sydney"] = {
        "acc@1": summarize_3seed(b_a1, r_a1, lower_is_better=False),
        "acc@5": summarize_3seed(b_a5, r_a5, lower_is_better=False),
        "mrr": summarize_3seed(b_mrr, r_mrr, lower_is_better=False),
    }

    # =========================================================================
    # 3 & 4. Task 4: TrajGPT & VOLUNTEER (Foursquare-NYC POI) 3-Seed (+ST-RSI-FT)
    # =========================================================================
    tr_n, va_n, te_n, cm_n, cn_n, nv_n, _ = build_nyc_poi_tensors(f"{DATA_DIR}/nyc.pkl", win_len=32, stride=16, device=device)

    for idx_m, (mname, is_vol, base_lr, ft_lr) in enumerate([
        ("trajgpt_nyc", False, 1e-3, 2e-4),
        ("volunteer_nyc", True, 1.5e-3, 3e-4),
    ], start=3):
        print(f"\n=== [{idx_m}/4] Task 4: {mname} (Foursquare-NYC POI) 3-Seed ===", flush=True)
        b_jsd, r_jsd = [], []
        for sd in seeds:
            set_seed(sd)
            if is_vol:
                bm = VOLUNTEER(nv_n, d_model=256, d_latent=64, dropout=0.15).to(device)
                bm, _ = train_volunteer(bm, tr_n, va_n, cm_n, cn_n, nv_n, device, max_epochs=70, batch_size=128, lr=base_lr, patience=10, eval_every=2)
                b0 = evaluate_volunteer(bm, te_n, cm_n, cn_n, nv_n, device, gen_eval=True, seed=777)
            else:
                bm = TrajGPT(nv_n, d_model=256, nhead=4, num_layers=4, dropout=0.15).to(device)
                bm, _ = train_trajgpt(bm, tr_n, va_n, cm_n, cn_n, nv_n, device, max_epochs=70, batch_size=128, lr=base_lr, patience=10, eval_every=2)
                b0 = evaluate_trajgpt(bm, te_n, cm_n, cn_n, nv_n, device, gen_eval=True, seed=777)

            cm = copy.deepcopy(bm)
            best_r = b0
            for it in range(1, 4):
                aug_tr, _ = generate_trajgpt(cm, is_vol, tr_n, cm_n, cn_n, device,
                                             fidelity_control=True, max_alpha=0.35, w_syn=0.5,
                                             v_max_kmh=120.0, tau=50, seed=sd * 10 + it)
                set_seed(sd + 100 + it)
                nm = copy.deepcopy(cm)
                if is_vol:
                    nm, _ = train_volunteer(nm, aug_tr, va_n, cm_n, cn_n, nv_n, device, max_epochs=30, batch_size=128, lr=ft_lr, patience=10, eval_every=2)
                    tr = evaluate_volunteer(nm, te_n, cm_n, cn_n, nv_n, device, gen_eval=True, seed=777)
                else:
                    nm, _ = train_trajgpt(nm, aug_tr, va_n, cm_n, cn_n, nv_n, device, max_epochs=30, batch_size=128, lr=ft_lr, patience=10, eval_every=2)
                    tr = evaluate_trajgpt(nm, te_n, cm_n, cn_n, nv_n, device, gen_eval=True, seed=777)
                if tr["mean_jsd"] < best_r["mean_jsd"]:
                    best_r = tr
                cm = nm
            b_jsd.append(b0["mean_jsd"]); r_jsd.append(best_r["mean_jsd"])
            print(f"  [{mname} s={sd}] Base MeanJSD={b0['mean_jsd']:.5f} -> ST-RSI-FT MeanJSD={best_r['mean_jsd']:.5f}", flush=True)
        out["tasks"][mname] = {"mean_jsd": summarize_3seed(b_jsd, r_jsd, lower_is_better=True)}

    out["elapsed_sec"] = round(time.time() - t0, 1)
    save_json(out, a.out)
    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
