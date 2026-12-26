import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repo root
from retraj_paths import ROOT_DIR, DATA_DIR, GPU
import copy
import json
import os
import sys
import time

import torch


from run_rotan_rsi import ROTAN, evaluate_rotan, generate_rotan_causal_rsi, load_checkin_tensors, set_seed, train_rotan
from run_getnext_rsi import GETNext, build_flow_graph_sparse
from run_trajgpt_geolife_rsi import (
    TrajGPTVisit,
    build_geolife_tensors,
    evaluate_trajgpt_geolife,
    generate_trajgpt_rsi,
    train_trajgpt,
)
from run_t4_generation_suite import VOLUNTEER, evaluate_volunteer, train_volunteer
from run_t4_physics_only import gen_physics_only


def run_nextloc_ft(model_type, city, pkl_path, device, iters=3, ft_lr=2e-4, w_syn=0.35, max_alpha=0.35):
    t0 = time.time()
    splits, num_locs, num_users, c_deg, c_norm = load_checkin_tensors(pkl_path, max_len=64, device=device)
    tau = max(5, min(50, int(0.005 * num_locs)))
    adj_real = build_flow_graph_sparse(splits["train"]["in_locs"], splits["train"]["tgt_locs"], num_locs, device)

    set_seed(42)
    bm = ROTAN(num_locs, num_users).to(device) if model_type == "rotan" else GETNext(num_locs, num_users, adj_real).to(device)
    bm, _ = train_rotan(bm, splits["train"], splits["val"], c_norm, device, tag=f"FT-{model_type}-{city}-Base")
    b0 = evaluate_rotan(bm, splits["test"], c_norm)
    print(f"  [{model_type}-{city} Base] A1={b0['acc@1']:.4f} A5={b0['acc@5']:.4f} MRR={b0['mrr']:.4f}", flush=True)

    log = [{"iter": 0, "n": int(splits["train"]["in_locs"].size(0)), "test": b0}]
    cm = copy.deepcopy(bm)
    pool = {k: v.clone() for k, v in splits["train"].items()}
    for it in range(1, iters + 1):
        pool, _ = generate_rotan_causal_rsi(
            cm, pool, c_deg, c_norm, device,
            fidelity_control=True, tau=tau, top_k=5, v_max_kmh=60.0,
            max_alpha=max_alpha, w_syn=w_syn, seed=42 + it * 100
        )
        # Fine-Tune directly from previous converged weights with lower LR (RSIR-FT!)
        set_seed(42 + it)
        nm = copy.deepcopy(cm)
        nm, _ = train_rotan(nm, pool, splits["val"], c_norm, device, max_epochs=40, batch_size=256, lr=ft_lr, patience=8, eval_every=2, tag=f"FT-{model_type}-{city}-It{it}")
        ti = evaluate_rotan(nm, splits["test"], c_norm)
        log.append({"iter": it, "n": int(pool["in_locs"].size(0)), "test": ti})
        cm = nm
        print(f"  [{model_type}-{city} ST-RSI-FT It{it}] A1={ti['acc@1']:.4f} A5={ti['acc@5']:.4f} MRR={ti['mrr']:.4f}", flush=True)
    return {"model": model_type, "city": city, "ft_lr": ft_lr, "w_syn": w_syn, "iters": log, "elapsed_sec": round(time.time() - t0, 1)}


def run_generation_ft(device):
    splits, num_vocab, c_m, c_norm = build_geolife_tensors(f"{DATA_DIR}/geolife_trajgpt", win_len=64, stride=16, device=device)
    tr = splits["train"]
    res = {}

    # 1. TrajGPT + ST-RSI-FT
    set_seed(42)
    bm = TrajGPTVisit(num_vocab, max_len=64).to(device)
    bm, _ = train_trajgpt(bm, tr, splits["val"], c_m, c_norm, num_vocab, device)
    b0 = evaluate_trajgpt_geolife(bm, splits["test"], c_m, c_norm, num_vocab, device, gen_eval=True, seed=777)
    print(f"  [TrajGPT   Base] Loc={b0['loc_jsd']:.5f} Dist={b0['dist_jsd']:.5f} Rad={b0['rad_jsd']:.5f} Dur={b0['dur_jsd']:.5f} MeanJSD={b0['mean_jsd']:.5f}", flush=True)
    log_g = [{"iter": 0, "n": len(tr["reg"]), "test": b0}]
    cm = copy.deepcopy(bm)
    pool = {k: v.clone() for k, v in tr.items()}
    for it in range(1, 5):
        pool, _ = generate_trajgpt_rsi(cm, pool, c_m, c_norm, device, fidelity_control=True, max_alpha=0.35, w_syn=0.30, v_max_kmh=120.0, tau=20, seed=42 + it * 100)
        set_seed(42 + it)
        nm = copy.deepcopy(cm)
        nm, _ = train_trajgpt(nm, pool, splits["val"], c_m, c_norm, num_vocab, device, max_epochs=40, batch_size=64, lr=2e-4, patience=8, eval_every=2)
        ti = evaluate_trajgpt_geolife(nm, splits["test"], c_m, c_norm, num_vocab, device, gen_eval=True, seed=777)
        log_g.append({"iter": it, "n": len(pool["reg"]), "test": ti})
        cm = nm
        print(f"  [TrajGPT   FT-It{it}] Loc={ti['loc_jsd']:.5f} Dist={ti['dist_jsd']:.5f} Rad={ti['rad_jsd']:.5f} Dur={ti['dur_jsd']:.5f} MeanJSD={ti['mean_jsd']:.5f}", flush=True)
    res["trajgpt_ft"] = log_g

    # 2. VOLUNTEER + ST-RSI-FT (v_max=350)
    set_seed(42)
    bm2 = VOLUNTEER(num_vocab).to(device)
    bm2, _ = train_volunteer(bm2, tr, splits["val"], c_m, c_norm, num_vocab, device)
    b02 = evaluate_volunteer(bm2, splits["test"], c_m, c_norm, num_vocab, device, gen_eval=True, seed=777)
    print(f"  [VOLUNTEER Base] Loc={b02['loc_jsd']:.5f} Dist={b02['dist_jsd']:.5f} Rad={b02['rad_jsd']:.5f} Dur={b02['dur_jsd']:.5f} MeanJSD={b02['mean_jsd']:.5f}", flush=True)
    log_v = [{"iter": 0, "n": len(tr["reg"]), "test": b02}]
    cm2 = copy.deepcopy(bm2)
    pool2 = {k: v.clone() for k, v in tr.items()}
    for it in range(1, 4):
        pool2, _ = gen_physics_only(cm2, True, pool2, c_m, c_norm, device, max_alpha=0.35, w_syn=0.30, v_max_kmh=350.0, seed=42 + it * 100)
        set_seed(42 + it)
        nm2 = copy.deepcopy(cm2)
        nm2, _ = train_volunteer(nm2, pool2, splits["val"], c_m, c_norm, num_vocab, device, max_epochs=40, batch_size=64, lr=3e-4, patience=8, eval_every=2)
        ti2 = evaluate_volunteer(nm2, splits["test"], c_m, c_norm, num_vocab, device, gen_eval=True, seed=777)
        log_v.append({"iter": it, "n": len(pool2["reg"]), "test": ti2})
        cm2 = nm2
        print(f"  [VOLUNTEER FT-It{it}] Loc={ti2['loc_jsd']:.5f} Dist={ti2['dist_jsd']:.5f} Rad={ti2['rad_jsd']:.5f} Dur={ti2['dur_jsd']:.5f} MeanJSD={ti2['mean_jsd']:.5f}", flush=True)
    res["volunteer_ft"] = log_v
    return res


def main():
    t0 = time.time()
    dev = torch.device(f"cuda:{GPU}")
    out = {
        "rotan_sydney_ft": run_nextloc_ft("rotan", "sydney", f"{DATA_DIR}/sydney.pkl", dev, iters=3, ft_lr=2e-4, w_syn=0.35, max_alpha=0.35),
        "getnext_nyc_ft": run_nextloc_ft("getnext", "nyc", f"{DATA_DIR}/nyc.pkl", dev, iters=3, ft_lr=2e-4, w_syn=0.35, max_alpha=0.30),
        "generation_ft": run_generation_ft(dev),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    p = f"{ROOT_DIR}/outputs/paper_suite/exp36_st_rsi_ft_s42.json"
    json.dump(out, open(p, "w"), indent=2)
    print(f"ALL EXP-36 DONE in {out['elapsed_sec']}s -> {p}", flush=True)


if __name__ == "__main__":
    main()
