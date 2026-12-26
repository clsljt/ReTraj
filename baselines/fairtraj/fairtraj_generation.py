"""Task 4 (Trajectory Generation): FairTraj (KDD 2026) baseline on TrajGPT & VOLUNTEER (GeoLife & NYC)."""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repo root
from retraj_paths import ROOT_DIR, DATA_DIR, GPU
import json
import math
import os
import sys
import time

import numpy as np
from scipy.spatial import cKDTree
import torch

ST_RSI = ROOT_DIR

from fairtraj_engine import run_fairtraj_generate
from run_t4_generation_suite import (
    TrajGPTVisit,
    VOLUNTEER,
    build_geolife_tensors,
    evaluate_trajgpt_geolife,
    evaluate_volunteer,
    merge_gen_splits,
    set_seed,
    train_trajgpt,
    train_volunteer,
)
from run_t4_nyc_poi_gen import build_nyc_poi_tensors
from run_rotan_rsi import load_checkin_tensors


def gen_fairtraj_visit(tr, c_latlon, c_norm, n_syn, device, tag, traj_length=64, search_radius_m=3000.0, seed=405):
    reg_np = tr["reg"].cpu().numpy()
    vm_np = tr["vm"].cpu().numpy()
    lt_np = np.expm1(tr["log_trav"].cpu().numpy())
    ls_np = np.expm1(tr["log_stay"].cpu().numpy())

    raw_trajs = []
    valid_orig_idx = []
    for i in range(len(reg_np)):
        L_i = int(vm_np[i].sum())
        if L_i < 2:
            continue
        pts = []
        ts = 0.0
        for t in range(L_i):
            rid = int(reg_np[i, t])
            lat, lon = float(c_latlon[rid, 0]), float(c_latlon[rid, 1])
            ts += max(60.0, float(lt_np[i, t] + ls_np[i, t]) * 60.0)
            pts.append([lat, lon, ts])
        raw_trajs.append(pts)
        valid_orig_idx.append(i)
    valid_orig_idx = np.array(valid_orig_idx, dtype=np.int64)

    gen_coords, cond_sub_idx, fstats = run_fairtraj_generate(
        raw_trajs,
        n_syn=n_syn,
        device=device,
        traj_length=traj_length,
        search_radius_m=search_radius_m,
        dwgat_epochs=500,
        ddpm_epochs=80,
        batches_per_epoch=50,
        batch_size=256,
        sample_temperature=0.02,
        seed=seed,
        tag=tag,
    )

    tree = cKDTree(c_latlon[1:])
    orig_idx = valid_orig_idx[cond_sub_idx]
    max_len = reg_np.shape[1]
    new_reg = np.zeros((n_syn, max_len), dtype=np.int64)
    for k, coords in enumerate(gen_coords):
        L_i = min(len(coords), max_len)
        _, nn = tree.query(coords[:L_i], k=1)
        new_reg[k, :L_i] = nn + 1

    idx_t = torch.tensor(orig_idx, dtype=torch.long, device=device)
    new_reg_t = torch.tensor(new_reg, dtype=torch.long, device=device)
    new_vm_t = tr["vm"][idx_t].clone()
    new_xy_t = c_norm[new_reg_t] * new_vm_t.unsqueeze(-1).float()
    syn = {
        "reg": new_reg_t,
        "xy": new_xy_t,
        "log_trav": tr["log_trav"][idx_t].clone(),
        "log_stay": tr["log_stay"][idx_t].clone(),
        "hod": tr["hod"][idx_t].clone(),
        "vm": new_vm_t,
    }
    return syn, fstats


def run_geolife(device):
    print("\n=== [T4-Gen FairTraj] GeoLife (GPS) ===", flush=True)
    splits, num_vocab, c_m, c_norm = build_geolife_tensors(
        f"{DATA_DIR}/geolife_trajgpt", win_len=64, stride=16, device=device
    )
    tr = splits["train"]
    n_syn = int(round(len(tr["reg"]) * 0.5))

    # Convert c_m (meters relative to origin) -> approximate (lat, lon) around Beijing (39.9, 116.4)
    cm_np = c_m.cpu().numpy()
    c_latlon = np.zeros_like(cm_np, dtype=np.float64)
    c_latlon[:, 0] = 39.9 + cm_np[:, 1] / 111320.0
    c_latlon[:, 1] = 116.4 + cm_np[:, 0] / (111320.0 * math.cos(math.radians(39.9)))

    syn, fstats = gen_fairtraj_visit(
        tr, c_latlon, c_norm, n_syn, device,
        tag="FairTraj-T4-GeoLife", traj_length=64, search_radius_m=8000.0, seed=405
    )
    comb = merge_gen_splits(tr, syn, w_syn=0.5)

    set_seed(42)
    t1 = time.time()
    m1 = TrajGPTVisit(num_vocab, max_len=64).to(device)
    m1, _ = train_trajgpt(m1, comb, splits["val"], c_m, c_norm, num_vocab, device)
    r1 = evaluate_trajgpt_geolife(m1, splits["test"], c_m, c_norm, num_vocab, device, gen_eval=True, seed=777)
    r1["train_sec"] = round(time.time() - t1, 1)
    print(f"  -> TrajGPT+FairTraj (GeoLife): MeanJSD={r1['mean_jsd']:.5f} (Loc={r1['loc_jsd']:.5f} Dist={r1['dist_jsd']:.5f} Rad={r1['rad_jsd']:.5f} Dur={r1['dur_jsd']:.5f})", flush=True)

    set_seed(42)
    t2 = time.time()
    m2 = VOLUNTEER(num_vocab).to(device)
    m2, _ = train_volunteer(m2, comb, splits["val"], c_m, c_norm, num_vocab, device)
    r2 = evaluate_volunteer(m2, splits["test"], c_m, c_norm, num_vocab, device, gen_eval=True, seed=777)
    r2["train_sec"] = round(time.time() - t2, 1)
    print(f"  -> VOLUNTEER+FairTraj (GeoLife): MeanJSD={r2['mean_jsd']:.5f} (Loc={r2['loc_jsd']:.5f} Dist={r2['dist_jsd']:.5f} Rad={r2['rad_jsd']:.5f} Dur={r2['dur_jsd']:.5f})", flush=True)

    return {"dataset": "geolife", "n_train": int(len(tr["reg"])), "n_syn": n_syn, "fairtraj_stats": fstats, "trajgpt": r1, "volunteer": r2}


def run_nyc(device):
    print("\n=== [T4-Gen FairTraj] Foursquare-NYC (POI) ===", flush=True)
    tr, va, te, c_m, c_norm, num_vocab, meta = build_nyc_poi_tensors(
        f"{DATA_DIR}/nyc.pkl", win_len=32, stride=16, device=device
    )
    _, _, _, c_deg, _ = load_checkin_tensors(f"{DATA_DIR}/nyc.pkl", max_len=64, device=device)
    c_np = c_deg.cpu().numpy()
    c_latlon = c_np[:, [1, 0]] if abs(c_np[1:, 0].mean()) > 90 else c_np
    # Match vocab size (build_nyc_poi_tensors uses same POI index space, fallback to c_m if size differs)
    if len(c_latlon) != len(c_m):
        cm_np = c_m.cpu().numpy()
        c_latlon = np.zeros_like(cm_np, dtype=np.float64)
        c_latlon[:, 0] = 40.7 + cm_np[:, 1] / 111320.0
        c_latlon[:, 1] = -74.0 + cm_np[:, 0] / (111320.0 * math.cos(math.radians(40.7)))

    n_syn = int(round(tr["reg"].size(0) * 0.35))
    syn, fstats = gen_fairtraj_visit(
        tr, c_latlon, c_norm, n_syn, device,
        tag="FairTraj-T4-NYC", traj_length=32, search_radius_m=3000.0, seed=406
    )
    comb = merge_gen_splits(tr, syn, w_syn=0.5)

    set_seed(42)
    t1 = time.time()
    m1 = TrajGPTVisit(num_vocab, d_model=256, nhead=4, num_layers=4, dropout=0.15).to(device)
    m1, _ = train_trajgpt(m1, comb, va, c_m, c_norm, num_vocab, device, max_epochs=70, batch_size=128, lr=1e-3, patience=10, eval_every=2)
    r1 = evaluate_trajgpt_geolife(m1, te, c_m, c_norm, num_vocab, device, gen_eval=True, seed=777)
    r1["train_sec"] = round(time.time() - t1, 1)
    print(f"  -> TrajGPT+FairTraj (NYC): MeanJSD={r1['mean_jsd']:.5f} (Loc={r1['loc_jsd']:.5f} Dist={r1['dist_jsd']:.5f} Rad={r1['rad_jsd']:.5f} Dur={r1['dur_jsd']:.5f})", flush=True)

    set_seed(42)
    t2 = time.time()
    m2 = VOLUNTEER(num_vocab, d_model=256, d_latent=64, dropout=0.15).to(device)
    m2, _ = train_volunteer(m2, comb, va, c_m, c_norm, num_vocab, device, max_epochs=70, batch_size=128, lr=1.5e-3, patience=10, eval_every=2)
    r2 = evaluate_volunteer(m2, te, c_m, c_norm, num_vocab, device, gen_eval=True, seed=777)
    r2["train_sec"] = round(time.time() - t2, 1)
    print(f"  -> VOLUNTEER+FairTraj (NYC): MeanJSD={r2['mean_jsd']:.5f} (Loc={r2['loc_jsd']:.5f} Dist={r2['dist_jsd']:.5f} Rad={r2['rad_jsd']:.5f} Dur={r2['dur_jsd']:.5f})", flush=True)

    return {"dataset": "nyc_poi", "n_train": int(tr["reg"].size(0)), "n_syn": n_syn, "fairtraj_stats": fstats, "trajgpt": r1, "volunteer": r2}


def main():
    t0 = time.time()
    gpu = GPU
    device = torch.device(f"cuda:{gpu}")
    out = {
        "task": "T4_Generation",
        "method": "FairTraj (KDD 2026)",
        **({"geolife": run_geolife(device)} if os.path.isdir(f"{DATA_DIR}/geolife_trajgpt") else {}),
        "nyc": run_nyc(device),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_path = f"{ST_RSI}/outputs/paper_suite/fairtraj_t4_generation.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[T4-FairTraj] DONE in {out['elapsed_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
