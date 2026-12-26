"""Task 3 (Next-Location Prediction): FairTraj (KDD 2026) baseline on ROTAN & GETNext (Sydney & NYC)."""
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
from run_rotan_rsi import ROTAN, evaluate_rotan, load_checkin_tensors, set_seed, train_rotan
from run_getnext_rsi import GETNext, build_flow_graph_sparse


def merge_splits(tr, syn, w_syn=0.5):
    return {
        "in_locs": torch.cat([tr["in_locs"], syn["in_locs"]]),
        "tgt_locs": torch.cat([tr["tgt_locs"], syn["tgt_locs"]]),
        "in_times": torch.cat([tr["in_times"], syn["in_times"]]),
        "in_th": torch.cat([tr["in_th"], syn["in_th"]]),
        "uids": torch.cat([tr["uids"], syn["uids"]]),
        "loss_mask": torch.cat([tr["loss_mask"], syn["loss_mask"] * w_syn]),
    }


def gen_fairtraj_nextloc(tr, c_deg, n_syn, device, city, seed=205):
    c_np = c_deg.cpu().numpy()
    if abs(c_np[1:, 0].mean()) > 90:
        c_latlon = c_np[:, [1, 0]]
    else:
        c_latlon = c_np

    il_np = tr["in_locs"].cpu().numpy()
    tl_np = tr["tgt_locs"].cpu().numpy()
    it_np = tr["in_times"].cpu().numpy()
    lm_np = tr["loss_mask"].cpu().numpy()

    raw_trajs = []
    valid_orig_idx = []
    for i in range(len(il_np)):
        L_i = int(lm_np[i].sum())
        if L_i < 2:
            continue
        pts = []
        for t in range(L_i):
            pid = int(il_np[i, t])
            lat, lon = float(c_latlon[pid, 0]), float(c_latlon[pid, 1])
            ts = float(t * 1800 + int(it_np[i, t]) * 300)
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
        tag=f"FairTraj-T3-{city}",
    )

    tree = cKDTree(c_latlon[1:])
    orig_idx = valid_orig_idx[cond_sub_idx]
    max_len = il_np.shape[1]
    new_il = np.zeros((n_syn, max_len), dtype=np.int64)
    idx_t = torch.tensor(orig_idx, dtype=torch.long, device=device)
    new_tl = tr["tgt_locs"][idx_t].cpu().numpy().copy()

    for k, coords in enumerate(gen_coords):
        L_i = min(len(coords), max_len)
        _, nn = tree.query(coords[:L_i], k=1)
        ids = nn + 1
        new_il[k, :L_i] = ids
        if L_i >= 2:
            new_tl[k, : L_i - 1] = ids[1:L_i]

    syn = {
        "in_locs": torch.tensor(new_il, dtype=torch.long, device=device),
        "tgt_locs": torch.tensor(new_tl, dtype=torch.long, device=device),
        "in_times": tr["in_times"][idx_t].clone(),
        "in_th": tr["in_th"][idx_t].clone(),
        "uids": tr["uids"][idx_t].clone(),
        "loss_mask": tr["loss_mask"][idx_t].clone(),
    }
    return syn, fstats


def run_city(city, pkl_path, device):
    print(f"\n=== [T3-NextLoc FairTraj] {city} ===", flush=True)
    splits, num_locs, num_users, c_deg, c_norm = load_checkin_tensors(pkl_path, max_len=64, device=device)
    tr = splits["train"]
    n_syn = int(tr["in_locs"].size(0) * 0.5)
    adj = build_flow_graph_sparse(tr["in_locs"], tr["tgt_locs"], num_locs, device)

    syn, fstats = gen_fairtraj_nextloc(tr, c_deg, n_syn, device, city, seed=205)
    comb = merge_splits(tr, syn, w_syn=0.5)

    set_seed(42)
    t_r = time.time()
    m_r = ROTAN(num_locs, num_users).to(device)
    m_r, _ = train_rotan(m_r, comb, splits["val"], c_norm, device, tag=f"ROTAN-{city}-fairtraj")
    rr = evaluate_rotan(m_r, splits["test"], c_norm)
    rr["train_sec"] = round(time.time() - t_r, 1)
    print(f"  -> ROTAN+FairTraj ({city}): A1={rr['acc@1']} A5={rr['acc@5']} MRR={rr['mrr']} ({rr['train_sec']}s)", flush=True)

    set_seed(42)
    t_g = time.time()
    m_g = GETNext(num_locs, num_users, adj).to(device)
    m_g, _ = train_rotan(m_g, comb, splits["val"], c_norm, device, tag=f"GETNext-{city}-fairtraj")
    rg = evaluate_rotan(m_g, splits["test"], c_norm)
    rg["train_sec"] = round(time.time() - t_g, 1)
    print(f"  -> GETNext+FairTraj ({city}): A1={rg['acc@1']} A5={rg['acc@5']} MRR={rg['mrr']} ({rg['train_sec']}s)", flush=True)

    return {
        "city": city,
        "n_train": int(tr["in_locs"].size(0)),
        "n_syn": n_syn,
        "fairtraj_stats": fstats,
        "rotan": rr,
        "getnext": rg,
    }


def main():
    t0 = time.time()
    gpu = GPU
    device = torch.device(f"cuda:{gpu}")
    out = {
        "task": "T3_NextLoc",
        "method": "FairTraj (KDD 2026)",
        "sydney": run_city("sydney", f"{DATA_DIR}/sydney.pkl", device),
        "nyc": run_city("nyc", f"{DATA_DIR}/nyc.pkl", device),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_path = f"{ST_RSI}/outputs/paper_suite/fairtraj_t3_nextloc.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[T3-FairTraj] DONE in {out['elapsed_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
