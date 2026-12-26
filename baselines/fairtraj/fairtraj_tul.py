"""Task 1 (TUL Classification): FairTraj (KDD 2026) baseline on S2TUL & MainTUL (Sydney & NYC)."""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repo root
from retraj_paths import ROOT_DIR, DATA_DIR, GPU
import json
import os
import sys
import time

import numpy as np
from scipy.spatial import cKDTree
import torch

ST_RSI = ROOT_DIR

from fairtraj_engine import run_fairtraj_generate
from run_s2tul_rsi import S2TUL, evaluate_s2tul, load_tul_tensors, set_seed, train_s2tul
from run_maintul_and_brightkite import MainTUL, train_maintul
from run_rotan_rsi import load_checkin_tensors


def merge_tul(tr, syn, w_syn=0.5):
    return {
        "locs": torch.cat([tr["locs"], syn["locs"]]),
        "times": torch.cat([tr["times"], syn["times"]]),
        "vm": torch.cat([tr["vm"], syn["vm"]]),
        "uids": torch.cat([tr["uids"], syn["uids"]]),
        "w": torch.cat([tr["w"], torch.full((syn["uids"].size(0),), w_syn, device=tr["w"].device)]),
    }


def gen_fairtraj_tul(tr, c_deg, n_syn, device, city, seed=305):
    c_np = c_deg.cpu().numpy()  # (V, 2) [lat, lon]
    # Check lat/lon column order (Sydney lat ~ -33.8, lon ~ 151.2; NYC lat ~ 40.7, lon ~ -74.0)
    if abs(c_np[1:, 0].mean()) > 90:
        c_latlon = c_np[:, [1, 0]]
    else:
        c_latlon = c_np

    lo_np = tr["locs"].cpu().numpy()
    ti_np = tr["times"].cpu().numpy()
    vm_np = tr["vm"].cpu().numpy()

    raw_trajs = []
    valid_orig_idx = []
    for i in range(len(lo_np)):
        L_i = int(vm_np[i].sum())
        if L_i < 2:
            continue
        pts = []
        for t in range(L_i):
            pid = int(lo_np[i, t])
            lat, lon = float(c_latlon[pid, 0]), float(c_latlon[pid, 1])
            ts = float(t * 1800 + int(ti_np[i, t]) * 300)
            pts.append([lat, lon, ts])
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
        tag=f"FairTraj-T1-{city}",
    )

    tree = cKDTree(c_latlon[1:])  # exclude pad=0
    orig_idx = valid_orig_idx[cond_sub_idx]
    max_len = lo_np.shape[1]
    new_lo = np.zeros((n_syn, max_len), dtype=np.int64)
    for k, coords in enumerate(gen_coords):
        L_i = min(len(coords), max_len)
        _, nn = tree.query(coords[:L_i], k=1)
        new_lo[k, :L_i] = nn + 1

    idx_t = torch.tensor(orig_idx, dtype=torch.long, device=device)
    syn = {
        "locs": torch.tensor(new_lo, dtype=torch.long, device=device),
        "times": tr["times"][idx_t].clone(),
        "vm": tr["vm"][idx_t].clone(),
        "uids": tr["uids"][idx_t].clone(),
    }
    return syn, fstats


def run_city(city, pkl_path, device):
    print(f"\n=== [T1-TUL FairTraj] {city} ===", flush=True)
    splits, num_locs, num_users, c_norm = load_tul_tensors(pkl_path, max_len=64, device=device)
    _, _, _, c_deg, _ = load_checkin_tensors(pkl_path, max_len=64, device=device)
    tr = splits["train"]
    n_syn = int(tr["uids"].size(0) * 0.5)

    syn, fstats = gen_fairtraj_tul(tr, c_deg, n_syn, device, city, seed=305)
    comb = merge_tul(tr, syn, w_syn=0.5)

    set_seed(42)
    t_s = time.time()
    m_s = S2TUL(num_locs, num_users).to(device)
    m_s, _ = train_s2tul(m_s, comb, splits["val"], c_norm, device, tag=f"S2TUL-{city}-fairtraj")
    rs = evaluate_s2tul(m_s, splits["test"], c_norm)
    rs["train_sec"] = round(time.time() - t_s, 1)
    print(f"  -> S2TUL+FairTraj ({city}): A1={rs['acc@1']} A5={rs['acc@5']} F1={rs['macro_f1']} ({rs['train_sec']}s)", flush=True)

    set_seed(42)
    t_m = time.time()
    m_m = MainTUL(num_locs, num_users).to(device)
    m_m, _ = train_maintul(m_m, comb, splits["val"], c_norm, device, tag=f"MainTUL-{city}-fairtraj")
    rm = evaluate_s2tul(m_m, splits["test"], c_norm)
    rm["train_sec"] = round(time.time() - t_m, 1)
    print(f"  -> MainTUL+FairTraj ({city}): A1={rm['acc@1']} A5={rm['acc@5']} F1={rm['macro_f1']} ({rm['train_sec']}s)", flush=True)

    return {
        "city": city,
        "n_train": int(tr["uids"].size(0)),
        "n_syn": n_syn,
        "fairtraj_stats": fstats,
        "s2tul": rs,
        "maintul": rm,
    }


def main():
    t0 = time.time()
    gpu = GPU
    device = torch.device(f"cuda:{gpu}")
    out = {
        "task": "T1_TUL",
        "method": "FairTraj (KDD 2026)",
        "sydney": run_city("sydney", f"{DATA_DIR}/sydney.pkl", device),
        "nyc": run_city("nyc", f"{DATA_DIR}/nyc.pkl", device),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_path = f"{ST_RSI}/outputs/paper_suite/fairtraj_t1_tul.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[T1-FairTraj] DONE in {out['elapsed_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
