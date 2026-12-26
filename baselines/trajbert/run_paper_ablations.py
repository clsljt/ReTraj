import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repo root
from retraj_paths import ROOT_DIR, RAW_DIR, GPU
import copy
import json
import math
import os
import sys
import time

import numpy as np
import torch

from run_trajbert_rsi import SpatialGridMapper, set_seed
from run_recovery_screen import build_model
from run_recovery_fast import evaluate_gpu_resident, generate_fast_gpu, make_custom_mask, train_fast_gpu


def load_chengdu(n_train, miss_prob, device):
    base_dir = f"{RAW_DIR}/chengdu/TrajBERT"
    tr_npz = np.load(os.path.join(base_dir, "TrajBERT_chengdu_train.npz"))
    te_npz = np.load(os.path.join(base_dir, "TrajBERT_chengdu_test.npz"))
    full_tr = tr_npz["traj"] + tr_npz["miss_label"]
    valid_tr = (tr_npz["attn_mask"] | tr_npz["miss_mask"]).astype(np.int64)
    val_start = len(full_tr) - 2000
    tr_full, tr_vm = full_tr[:n_train], valid_tr[:n_train]
    va_full, va_vm = full_tr[val_start:], valid_tr[val_start:]
    te_full = te_npz["traj"] + te_npz["miss_label"]
    te_vm = (te_npz["attn_mask"] | te_npz["miss_mask"]).astype(np.int64)

    if abs(miss_prob - 0.5) < 1e-6:
        va_am, va_mm = tr_npz["attn_mask"][val_start:], tr_npz["miss_mask"][val_start:]
        te_am, te_mm = te_npz["attn_mask"], te_npz["miss_mask"]
    else:
        va_am, va_mm = make_custom_mask(va_vm, miss_prob, seed=777)
        te_am, te_mm = make_custom_mask(te_vm, miss_prob, seed=888)

    mapper = SpatialGridMapper(cell_deg=0.001)
    mapper.fit(tr_full, tr_vm)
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
    val_pack = (va_g, va_cn, va_cd, torch.tensor(va_am, dtype=torch.long, device=device), torch.tensor(va_mm, dtype=torch.long, device=device))
    test_pack = (te_g, te_cn, te_cd, torch.tensor(te_am, dtype=torch.long, device=device), torch.tensor(te_mm, dtype=torch.long, device=device))
    return mapper, tr_g, tr_cn, tr_cd, tr_v, val_pack, test_pack


def main():
    device = torch.device(f"cuda:{GPU}")
    out_path = f"{ROOT_DIR}/outputs/paper_suite/trajbert_ablations.json"
    out = {}

    mapper, tr_g, tr_cn, tr_cd, tr_v, val_pack, test_pack = load_chengdu(2000, 0.5, device)
    N = len(tr_g)

    # 1. Heuristic DA Baseline: Coord-Jitter (Gaussian ~50m jitter + 50% copy, matched alpha=0.5, 3-seed 42/43/44)
    print("\n=== [1] Heuristic Baseline: Coord-Jitter (3-seed) ===", flush=True)
    jitter_res = {}
    for s in [42, 43, 44]:
        set_seed(s)
        idx = torch.randperm(N, device=device)[:1000]
        jg = tr_g[idx].clone()
        # ~0.008 normalized coord noise (~50-80m jitter)
        jcn = (tr_cn[idx] + torch.randn_like(tr_cn[idx]) * 0.008).clamp(-1.0, 1.0)
        jv = tr_v[idx].clone()
        m = build_model("trajbert", mapper.num_vocab, device)
        m, info = train_fast_gpu(
            m, mapper, torch.cat([tr_g, jg]), torch.cat([tr_cn, jcn]), torch.cat([tr_v, jv]),
            torch.cat([torch.ones(N, device=device), torch.full((1000,), 0.5, device=device)]),
            val_pack, device, max_epochs=200, batch_size=64, patience=15, tag=f"Jitter-s{s}"
        )
        r = evaluate_gpu_resident(m, mapper, test_pack)
        jitter_res[str(s)] = r
        print(f"  [Jitter s={s}] {r}", flush=True)
    out["heuristic_jitter_3seed"] = {
        "seeds": jitter_res,
        "mae_mean": round(float(np.mean([jitter_res[str(s)]["mae_m"] for s in [42, 43, 44]])), 2),
        "mae_std": round(float(np.std([jitter_res[str(s)]["mae_m"] for s in [42, 43, 44]], ddof=1)), 2),
        "rmse_mean": round(float(np.mean([jitter_res[str(s)]["rmse_m"] for s in [42, 43, 44]])), 2),
        "acc1_mean": round(float(np.mean([jitter_res[str(s)]["grid_acc@1"] for s in [42, 43, 44]])), 4),
    }
    json.dump(out, open(out_path, "w"), indent=2)

    # Train one clean converged Base (seed=42) for all sensitivity & component ablations
    set_seed(42)
    base_m = build_model("trajbert", mapper.num_vocab, device)
    base_m, b_info = train_fast_gpu(base_m, mapper, tr_g, tr_cn, tr_v, torch.ones(N, device=device), val_pack, device, max_epochs=200, batch_size=64, patience=15, tag="Abl-Base")
    b_res = evaluate_gpu_resident(base_m, mapper, test_pack)
    out["base_s42"] = b_res
    print(f"[Abl Base s=42] {b_res}", flush=True)

    # 2. Component Ablation: w/o Physical Guardrail (disable anchor MAE check -> max_anchor_mae_m=1e9, keep only discrete rank tau=3)
    print("\n=== [2] Component Ablation: w/o Physical Guardrail ===", flush=True)
    sg, scn, sv, gs = generate_fast_gpu(base_m, mapper, tr_g, tr_cn, tr_cd, tr_v, device, fidelity_control=True, tau=3, max_anchor_mae_m=1e9, min_anchor_top_tau_rate=0.70, top_k=3, trials_per_traj=2, max_count=1000, seed=142)
    set_seed(42)
    m = build_model("trajbert", mapper.num_vocab, device)
    m, _ = train_fast_gpu(m, mapper, torch.cat([tr_g, sg]), torch.cat([tr_cn, scn]), torch.cat([tr_v, sv]), torch.cat([torch.ones(N, device=device), torch.full((len(sg),), 0.5, device=device)]), val_pack, device, max_epochs=200, batch_size=64, patience=15, tag="wo-Phys")
    out["wo_physical_guardrail"] = {"test": evaluate_gpu_resident(m, mapper, test_pack), "gen": gs}
    print(f"  [w/o Phys] {out['wo_physical_guardrail']['test']}", flush=True)

    # 3. Sensitivity: tau in {1, 3, 5, 10, 20, 9999}
    print("\n=== [3] Sensitivity: tau ===", flush=True)
    out["sens_tau"] = {}
    mae_th = max(120.0, b_info["best_val_mae"] * 1.10)
    for tau in [1, 3, 5, 10, 20, 9999]:
        use_f = (tau < 9999)
        sg, scn, sv, gs = generate_fast_gpu(base_m, mapper, tr_g, tr_cn, tr_cd, tr_v, device, fidelity_control=use_f, tau=tau, max_anchor_mae_m=mae_th, min_anchor_top_tau_rate=0.70, top_k=3, trials_per_traj=2, max_count=1000, seed=142)
        if len(sg) == 0:
            out["sens_tau"][str(tau)] = {"kept": 0, "test": b_res}
            continue
        set_seed(42)
        m = build_model("trajbert", mapper.num_vocab, device)
        m, _ = train_fast_gpu(m, mapper, torch.cat([tr_g, sg]), torch.cat([tr_cn, scn]), torch.cat([tr_v, sv]), torch.cat([torch.ones(N, device=device), torch.full((len(sg),), 0.5, device=device)]), val_pack, device, max_epochs=200, batch_size=64, patience=15, tag=f"tau={tau}")
        r = evaluate_gpu_resident(m, mapper, test_pack)
        out["sens_tau"][str(tau)] = {"kept": len(sg), "test": r}
        print(f"  [tau={tau}] kept={len(sg)} MAE={r['mae_m']} RMSE={r['rmse_m']} A1={r['grid_acc@1']}", flush=True)
    json.dump(out, open(out_path, "w"), indent=2)

    # 4. Sensitivity: alpha in {0.1, 0.3, 0.5, 0.8, 1.0}
    print("\n=== [4] Sensitivity: alpha ===", flush=True)
    out["sens_alpha"] = {}
    sg_all, scn_all, sv_all, _ = generate_fast_gpu(base_m, mapper, tr_g, tr_cn, tr_cd, tr_v, device, fidelity_control=True, tau=3, max_anchor_mae_m=mae_th, min_anchor_top_tau_rate=0.70, top_k=3, trials_per_traj=3, max_count=2000, seed=142)
    for alpha in [0.1, 0.3, 0.5, 0.8, 1.0]:
        k_n = min(len(sg_all), int(round(N * alpha)))
        set_seed(42)
        m = build_model("trajbert", mapper.num_vocab, device)
        m, _ = train_fast_gpu(m, mapper, torch.cat([tr_g, sg_all[:k_n]]), torch.cat([tr_cn, scn_all[:k_n]]), torch.cat([tr_v, sv_all[:k_n]]), torch.cat([torch.ones(N, device=device), torch.full((k_n,), 0.5, device=device)]), val_pack, device, max_epochs=200, batch_size=64, patience=15, tag=f"alpha={alpha}")
        r = evaluate_gpu_resident(m, mapper, test_pack)
        out["sens_alpha"][str(alpha)] = {"kept": k_n, "test": r}
        print(f"  [alpha={alpha}] MAE={r['mae_m']} RMSE={r['rmse_m']} A1={r['grid_acc@1']}", flush=True)

    # 5. Sensitivity: w_syn in {0.1, 0.3, 0.5, 1.0}
    print("\n=== [5] Sensitivity: w_syn ===", flush=True)
    out["sens_wsyn"] = {}
    k_n = min(len(sg_all), 1000)
    for ws in [0.1, 0.3, 0.5, 1.0]:
        set_seed(42)
        m = build_model("trajbert", mapper.num_vocab, device)
        m, _ = train_fast_gpu(m, mapper, torch.cat([tr_g, sg_all[:k_n]]), torch.cat([tr_cn, scn_all[:k_n]]), torch.cat([tr_v, sv_all[:k_n]]), torch.cat([torch.ones(N, device=device), torch.full((k_n,), ws, device=device)]), val_pack, device, max_epochs=200, batch_size=64, patience=15, tag=f"ws={ws}")
        r = evaluate_gpu_resident(m, mapper, test_pack)
        out["sens_wsyn"][str(ws)] = {"test": r}
        print(f"  [w_syn={ws}] MAE={r['mae_m']} RMSE={r['rmse_m']} A1={r['grid_acc@1']}", flush=True)

    # 6. Sparsity Middle Point: 65% missing
    print("\n=== [6] Sparsity Curve Middle Point: 65% Missing ===", flush=True)
    m65, g65, cn65, cd65, v65, vp65, tp65 = load_chengdu(2000, 0.65, device)
    set_seed(42)
    b65 = build_model("trajbert", m65.num_vocab, device)
    b65, bi65 = train_fast_gpu(b65, m65, g65, cn65, v65, torch.ones(N, device=device), vp65, device, max_epochs=200, batch_size=64, patience=15, dynamic_mask_prob=0.65, tag="m65-Base")
    br65 = evaluate_gpu_resident(b65, m65, tp65)
    sg65, scn65, sv65, gs65 = generate_fast_gpu(b65, m65, g65, cn65, cd65, v65, device, fidelity_control=True, tau=5, max_anchor_mae_m=max(120.0, bi65["best_val_mae"] * 1.15), min_anchor_top_tau_rate=0.65, top_k=3, trials_per_traj=2, max_count=1000, seed=142)
    set_seed(42)
    r65 = build_model("trajbert", m65.num_vocab, device)
    r65, _ = train_fast_gpu(r65, m65, torch.cat([g65, sg65]), torch.cat([cn65, scn65]), torch.cat([v65, sv65]), torch.cat([torch.ones(N, device=device), torch.full((len(sg65),), 0.5, device=device)]), vp65, device, max_epochs=200, batch_size=64, patience=15, dynamic_mask_prob=0.65, tag="m65-STRSI")
    rr65 = evaluate_gpu_resident(r65, m65, tp65)
    out["sparsity_65"] = {"base": br65, "st_rsi": rr65, "gen": gs65}
    print(f"  [m65] Base={br65['mae_m']}m -> ST-RSI={rr65['mae_m']}m", flush=True)

    json.dump(out, open(out_path, "w"), indent=2)
    print(f"Saved ALL TrajBERT ablations -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
