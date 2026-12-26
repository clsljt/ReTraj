import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repo root
from retraj_paths import ROOT_DIR, RAW_DIR
import argparse
import copy
import json
import os
import time

import numpy as np
import torch

from run_trajbert_rsi import SpatialGridMapper, TrajBERT, evaluate_trajbert, set_seed
from run_trajbert_rsi_converged import generate_trajbert_rsi_capped, train_trajbert_converged


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--city", type=str, default="chengdu")
    parser.add_argument("--n_train", type=int, default=2000)
    parser.add_argument("--cell_deg", type=float, default=0.001)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--iters", type=int, default=3)
    parser.add_argument("--per_iter_syn", type=int, default=600)
    parser.add_argument("--syn_weight", type=float, default=0.5)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--max_epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=15)
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    base_dir = f"{RAW_DIR}/{args.city}/TrajBERT"
    tr_npz = np.load(os.path.join(base_dir, f"TrajBERT_{args.city}_train.npz"))
    te_npz = np.load(os.path.join(base_dir, f"TrajBERT_{args.city}_test.npz"))

    full_tr = tr_npz["traj"] + tr_npz["miss_label"]
    valid_tr = (tr_npz["attn_mask"] | tr_npz["miss_mask"]).astype(np.int64)
    val_start = len(full_tr) - 2000
    tr_slice = slice(0, min(args.n_train, val_start))
    va_slice = slice(val_start, len(full_tr))

    tr_full, tr_vm = full_tr[tr_slice], valid_tr[tr_slice]
    va_full, va_am, va_mm, va_vm = full_tr[va_slice], tr_npz["attn_mask"][va_slice], tr_npz["miss_mask"][va_slice], valid_tr[va_slice]
    te_full, te_am, te_mm = te_npz["traj"] + te_npz["miss_label"], te_npz["attn_mask"], te_npz["miss_mask"]
    te_vm = (te_am | te_mm).astype(np.int64)

    mapper = SpatialGridMapper(cell_deg=args.cell_deg)
    mapper.fit(tr_full, tr_vm)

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

    out_path = f"{ROOT_DIR}/outputs/trajbert/{args.city}_n{args.n_train}_multi_iter_s{args.seed}.json"
    out = {"config": vars(args), "vocab": mapper.num_vocab, "st_rsi": [], "no_fidelity": []}

    print(f"\n=== [Multi-Iter] Iter 0: Base (seed={args.seed}) ===", flush=True)
    set_seed(args.seed)
    base_m = TrajBERT(mapper.num_vocab, max_len=150, d_model=256, nhead=8, num_layers=4, dropout=0.1).to(device)
    base_m, base_info = train_trajbert_converged(
        base_m, mapper, tr_g, tr_cn, tr_v, torch.ones(len(tr_g)),
        val_pack, device, max_epochs=args.max_epochs, batch_size=args.batch_size,
        lr=1e-3, patience=args.patience, lr_patience=6, tag="Iter0-Base"
    )
    base_res = evaluate_trajbert(base_m, mapper, *test_pack, device=device)
    iter0_rec = {"iter": 0, "n_total": len(tr_g), "train": base_info, "test": base_res}
    out["st_rsi"].append(iter0_rec)
    out["no_fidelity"].append(iter0_rec)
    print(f"[Iter 0 Base] val_mae={base_info['best_val_mae']:.2f}m | TEST: {base_res}", flush=True)

    for arm_name, use_fid, top_k in [("st_rsi", True, 3), ("no_fidelity", False, 5)]:
        cur_m = copy.deepcopy(base_m)
        cur_val_mae = base_info["best_val_mae"]
        pool_g, pool_cn, pool_v = tr_g.clone(), tr_cn.clone(), tr_v.clone()
        pool_cd = tr_cd.clone()
        pool_w = torch.ones(len(tr_g))

        for it in range(1, args.iters + 1):
            print(f"\n=== [{arm_name}] Iter {it}/{args.iters} (pool={len(pool_g)}) ===", flush=True)
            mae_thresh = max(100.0, cur_val_mae * 1.05)
            syn_g, syn_cn, syn_v, gen_stats = generate_trajbert_rsi_capped(
                cur_m, mapper, pool_g, pool_cn, pool_cd, pool_v, device,
                fidelity_control=use_fid, tau=3, max_anchor_mae_m=mae_thresh,
                min_anchor_top_tau_rate=0.75, top_k=top_k, trials_per_traj=2,
                max_count=args.per_iter_syn, seed=args.seed + it * 100 + (0 if use_fid else 50)
            )
            syn_cd = mapper.denormalize_coords_torch(syn_cn)
            pool_g = torch.cat([pool_g, syn_g], dim=0)
            pool_cn = torch.cat([pool_cn, syn_cn], dim=0)
            pool_cd = torch.cat([pool_cd, syn_cd], dim=0)
            pool_v = torch.cat([pool_v, syn_v], dim=0)
            pool_w = torch.cat([pool_w, torch.full((len(syn_g),), args.syn_weight)], dim=0)

            set_seed(args.seed + it)
            next_m = TrajBERT(mapper.num_vocab, max_len=150, d_model=256, nhead=8, num_layers=4, dropout=0.1).to(device)
            next_m, tr_info = train_trajbert_converged(
                next_m, mapper, pool_g, pool_cn, pool_v, pool_w,
                val_pack, device, max_epochs=args.max_epochs, batch_size=args.batch_size,
                lr=1e-3, patience=args.patience, lr_patience=6, tag=f"{arm_name}-Iter{it}"
            )
            te_res = evaluate_trajbert(next_m, mapper, *test_pack, device=device)
            print(f"[{arm_name} Iter {it}] pool={len(pool_g)} | val_mae={tr_info['best_val_mae']:.2f}m | TEST: {te_res}", flush=True)

            out[arm_name].append({
                "iter": it,
                "n_total": len(pool_g),
                "gen_stats": gen_stats,
                "train": tr_info,
                "test": te_res,
            })
            cur_m = next_m
            cur_val_mae = tr_info["best_val_mae"]
            with open(out_path, "w") as f:
                json.dump(out, f, indent=2)

    print(f"\nMulti-iter finished -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
