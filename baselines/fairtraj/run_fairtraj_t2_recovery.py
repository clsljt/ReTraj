"""Task 2 (Trajectory Recovery): FairTraj (KDD 2026) baseline on TrajBERT & TERI (Chengdu 2k)."""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repo root
from retraj_paths import ROOT_DIR, GPU
import json
import os
import sys
import time

import numpy as np
import torch

ST_RSI = ROOT_DIR

from fairtraj_engine import run_fairtraj_generate
from run_trajbert_rsi import set_seed
from run_recovery_screen import build_model
from run_recovery_fast import evaluate_gpu_resident, train_fast_gpu
from run_paper_ablations import load_chengdu
from run_teri_rsi import TERI, train_teri


def gen_fairtraj_chengdu(tr_cn, tr_v, mapper, n_syn=1000, device=None, seed=105):
    tr_deg = mapper.denormalize_coords_torch(tr_cn).cpu().numpy()  # (N, L, 2)
    v_np = tr_v.cpu().numpy()
    # Check lat/lon order (Chengdu lat ~ 30.65, lon ~ 104.07)
    swap = abs(tr_deg[:, 0, 0].mean()) > 90
    if swap:
        tr_latlon = tr_deg[:, :, [1, 0]]
    else:
        tr_latlon = tr_deg

    raw_trajs = []
    valid_orig_idx = []
    for i in range(len(tr_latlon)):
        L_i = int(v_np[i].sum())
        if L_i < 2:
            continue
        pts = [[float(tr_latlon[i, t, 0]), float(tr_latlon[i, t, 1]), float(t * 15.0)] for t in range(L_i)]
        raw_trajs.append(pts)
        valid_orig_idx.append(i)
    valid_orig_idx = np.array(valid_orig_idx, dtype=np.int64)

    gen_coords, cond_sub_idx, fstats = run_fairtraj_generate(
        raw_trajs,
        n_syn=n_syn,
        device=device,
        traj_length=64,
        search_radius_m=3000.0,
        dwgat_epochs=500,
        ddpm_epochs=80,
        batches_per_epoch=50,
        batch_size=256,
        sample_temperature=0.02,
        seed=seed,
        tag="FairTraj-T2-Chengdu",
    )

    orig_idx = valid_orig_idx[cond_sub_idx]
    max_len = tr_cn.size(1)
    sv = tr_v[torch.tensor(orig_idx, dtype=torch.long, device=device)].clone()
    scd_deg = np.zeros((n_syn, max_len, 2), dtype=np.float32)
    for k, coords in enumerate(gen_coords):
        L_i = min(len(coords), max_len)
        if swap:
            scd_deg[k, :L_i, 0] = coords[:L_i, 1]
            scd_deg[k, :L_i, 1] = coords[:L_i, 0]
        else:
            scd_deg[k, :L_i] = coords[:L_i]

    # Normalize coordinates using mapper bounds
    scd_t = np.transpose(scd_deg, (0, 2, 1))  # (B, 2, L)
    sg_np = mapper.encode_grids(scd_t, sv.cpu().numpy())
    sg = torch.tensor(sg_np, dtype=torch.long, device=device)

    # Compute normalized coords matching mapper.denormalize_coords_torch inverse
    lat_min, lat_max = mapper.lat_min, mapper.lat_max
    lon_min, lon_max = mapper.lon_min, mapper.lon_max
    scn_np = np.zeros_like(scd_deg)
    if swap:
        scn_np[:, :, 0] = 2.0 * (scd_deg[:, :, 0] - lon_min) / max(1e-8, lon_max - lon_min) - 1.0
        scn_np[:, :, 1] = 2.0 * (scd_deg[:, :, 1] - lat_min) / max(1e-8, lat_max - lat_min) - 1.0
    else:
        scn_np[:, :, 0] = 2.0 * (scd_deg[:, :, 0] - lat_min) / max(1e-8, lat_max - lat_min) - 1.0
        scn_np[:, :, 1] = 2.0 * (scd_deg[:, :, 1] - lon_min) / max(1e-8, lon_max - lon_min) - 1.0
    scn = torch.tensor(scn_np, dtype=torch.float32, device=device).clamp(-1.0, 1.0) * sv.unsqueeze(-1).float()
    return sg, scn, sv, fstats


def main():
    t0 = time.time()
    gpu = GPU
    device = torch.device(f"cuda:{gpu}")
    mapper, tr_g, tr_cn, tr_cd, tr_v, val_pack, test_pack = load_chengdu(2000, 0.5, device)
    N = len(tr_g)

    sg, scn, sv, fstats = gen_fairtraj_chengdu(tr_cn, tr_v, mapper, n_syn=1000, device=device, seed=105)
    comb_g = torch.cat([tr_g, sg])
    comb_cn = torch.cat([tr_cn, scn])
    comb_v = torch.cat([tr_v, sv])
    comb_w = torch.cat([torch.ones(N, device=device), torch.full((len(sg),), 0.5, device=device)])

    set_seed(42)
    t_tb = time.time()
    m_tb = build_model("trajbert", mapper.num_vocab, device)
    m_tb, _ = train_fast_gpu(
        m_tb, mapper, comb_g, comb_cn, comb_v, comb_w,
        val_pack, device, max_epochs=200, batch_size=64, patience=15, tag="TB-fairtraj"
    )
    r_tb = evaluate_gpu_resident(m_tb, mapper, test_pack)
    r_tb["train_sec"] = round(time.time() - t_tb, 1)
    print(f"  -> TrajBERT+FairTraj: MAE={r_tb['mae_m']}m RMSE={r_tb['rmse_m']}m A1={r_tb['grid_acc@1']} ({r_tb['train_sec']}s)", flush=True)

    set_seed(42)
    t_te = time.time()
    m_te = TERI(mapper.num_vocab).to(device)
    m_te, _ = train_teri(
        m_te, mapper, comb_g, comb_cn, comb_v, comb_w,
        val_pack, device, max_epochs=200, batch_size=64, patience=15, tag="TERI-fairtraj"
    )
    r_te = evaluate_gpu_resident(m_te, mapper, test_pack)
    r_te["train_sec"] = round(time.time() - t_te, 1)
    print(f"  -> TERI+FairTraj: MAE={r_te['mae_m']}m RMSE={r_te['rmse_m']}m A1={r_te['grid_acc@1']} ({r_te['train_sec']}s)", flush=True)

    out = {
        "task": "T2_Recovery",
        "method": "FairTraj (KDD 2026)",
        "dataset": "chengdu_2k",
        "fairtraj_stats": fstats,
        "trajbert": r_tb,
        "teri": r_te,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_path = f"{ST_RSI}/outputs/paper_suite/fairtraj_t2_recovery.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[T2-FairTraj] DONE in {out['elapsed_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
