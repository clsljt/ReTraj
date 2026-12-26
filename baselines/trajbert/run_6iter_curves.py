import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repo root
from retraj_paths import ROOT_DIR, DATA_DIR, RAW_DIR, GPU
import copy
import json
import os
import sys
import numpy as np
import torch

from run_trajbert_rsi import SpatialGridMapper, set_seed
from run_recovery_screen import build_model
from run_recovery_fast import evaluate_gpu_resident, train_fast_gpu
from run_teri_uniform_fix import generate_uniform_post_fidelity
from run_rotan_multi_iter import run_multi as run_rotan_multi


def run_trajbert_6iter(device):
    seed = 42
    base_dir = f"{RAW_DIR}/chengdu/TrajBERT"
    tr_npz = np.load(os.path.join(base_dir, "TrajBERT_chengdu_train.npz"))
    te_npz = np.load(os.path.join(base_dir, "TrajBERT_chengdu_test.npz"))
    full_tr = tr_npz["traj"] + tr_npz["miss_label"]
    valid_tr = (tr_npz["attn_mask"] | tr_npz["miss_mask"]).astype(np.int64)
    val_start = len(full_tr) - 2000
    tr_full, tr_vm = full_tr[:2000], valid_tr[:2000]
    va_full, va_am, va_mm, va_vm = full_tr[val_start:], tr_npz["attn_mask"][val_start:], tr_npz["miss_mask"][val_start:], valid_tr[val_start:]
    te_full, te_am, te_mm = te_npz["traj"] + te_npz["miss_label"], te_npz["attn_mask"], te_npz["miss_mask"]
    te_vm = (te_am | te_mm).astype(np.int64)

    mapper = SpatialGridMapper(cell_deg=0.001); mapper.fit(tr_full, tr_vm)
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

    set_seed(seed)
    bm = build_model("trajbert", mapper.num_vocab, device)
    bm, bi = train_fast_gpu(bm, mapper, tr_g, tr_cn, tr_v, torch.ones(2000, device=device), vp, device, max_epochs=200, batch_size=64, patience=15, tag="TB6-Iter0")
    br = evaluate_gpu_resident(bm, mapper, tp)
    print(f"[TrajBERT-6Iter Iter 0 Base] {br}", flush=True)

    out_p = f"{ROOT_DIR}/outputs/paper_suite/trajbert_chengdu_6iter_s42.json"
    out = {"task": "TrajBERT_Chengdu_6Iter", "st_rsi": [{"iter": 0, "n": 2000, "test": br}], "no_fidelity": [{"iter": 0, "n": 2000, "test": br}]}
    for arm, use_f in [("st_rsi", True), ("no_fidelity", False)]:
        cm, cmae = copy.deepcopy(bm), bi["best_val_mae"]
        pg, pcn, pcd, pv, pw = tr_g.clone(), tr_cn.clone(), tr_cd.clone(), tr_v.clone(), torch.ones(2000, device=device)
        for it in range(1, 7):
            # Uniform post-fidelity sampling + matched top_k=5, +400/iter (2000 -> 4400 over 6 iters)
            sg, scn, sv, gs = generate_uniform_post_fidelity(cm, mapper, pg, pcn, pcd, pv, device, fidelity_control=use_f, tau=5, max_anchor_mae_m=max(100.0, cmae * 1.15), min_rate=0.70, top_k=5, max_count=400, seed=seed + it * 100 + (0 if use_f else 50))
            scd = mapper.denormalize_coords_torch(scn)
            pg, pcn, pcd, pv = torch.cat([pg, sg]), torch.cat([pcn, scn]), torch.cat([pcd, scd]), torch.cat([pv, sv])
            pw = torch.cat([pw, torch.full((len(sg),), 0.5, device=device)])
            set_seed(seed + it)
            nm = build_model("trajbert", mapper.num_vocab, device)
            nm, ni = train_fast_gpu(nm, mapper, pg, pcn, pv, pw, vp, device, max_epochs=200, batch_size=64, patience=15, tag=f"TB6-{arm}-It{it}")
            tr = evaluate_gpu_resident(nm, mapper, tp)
            print(f"[TrajBERT-6Iter {arm} It{it}] N={len(pg)} MAE={tr['mae_m']}m RMSE={tr['rmse_m']}m A1={tr['grid_acc@1']}", flush=True)
            out[arm].append({"iter": it, "n": len(pg), "gen": gs, "test": tr})
            cm, cmae = nm, ni["best_val_mae"]
            json.dump(out, open(out_p, "w"), indent=2)


if __name__ == "__main__":
    dev = torch.device(f"cuda:{GPU}")
    run_trajbert_6iter(dev)
    # Also run ROTAN NYC 6 iterations!
    run_rotan_multi("nyc_6iter", f"{DATA_DIR}/nyc.pkl", gpu=GPU, seed=42, iters=6)
