import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repo root
from retraj_paths import ROOT_DIR, RAW_DIR
import argparse
import copy
import json
import math
import os
import random
import time
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from run_trajbert_rsi import (
    SpatialGridMapper,
    TrajBERT,
    evaluate_trajbert,
    haversine_m_torch,
    set_seed,
)


def train_trajbert_converged(
    model: TrajBERT,
    mapper: SpatialGridMapper,
    train_grids: torch.Tensor,
    train_coords_norm: torch.Tensor,
    train_valid: torch.Tensor,
    train_weights: torch.Tensor,
    val_pack: tuple,
    device: torch.device,
    max_epochs: int = 200,
    batch_size: int = 64,
    lr: float = 1e-3,
    patience: int = 15,
    lr_patience: int = 6,
    dynamic_mask_prob: float = 0.5,
    tag: str = "",
):
    t0 = time.time()
    ds = TensorDataset(train_grids, train_coords_norm, train_valid, train_weights)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=lr_patience, min_lr=1e-5
    )

    best_mae = 1e9
    best_ep = 0
    best_state = copy.deepcopy(model.state_dict())
    bad = 0
    total_steps = 0

    for ep in range(1, max_epochs + 1):
        model.train()
        tot_loss = 0.0
        nb = 0
        for fg, fcn, vm, w in loader:
            fg = fg.to(device); fcn = fcn.to(device); vm = vm.to(device); w = w.to(device)
            B, L = fg.shape
            rand_m = (torch.rand((B, L), device=device) < dynamic_mask_prob) & (vm == 1)
            rand_m[:, 0] = False
            am = ((vm == 1) & (~rand_m)).long()
            mm = rand_m.long()

            in_g = torch.where(am == 1, fg, torch.where(mm == 1, torch.ones_like(fg), torch.zeros_like(fg)))
            in_c = fcn * am.unsqueeze(-1).float()

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                g_logits, p_cn = model(in_g, in_c, am, vm)
                g_loss_tok = F.cross_entropy(
                    g_logits.float().view(-1, model.num_vocab), fg.view(-1), ignore_index=0, reduction="none"
                ).view(B, L)
                c_loss_tok = F.smooth_l1_loss(p_cn.float(), fcn, reduction="none", beta=0.02).mean(dim=-1)

                w_mat = mm.float() * w.unsqueeze(1)
                denom = w_mat.sum().clamp(min=1.0)
                loss = ((g_loss_tok + 10.0 * c_loss_tok) * w_mat).sum() / denom

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tot_loss += float(loss.item())
            nb += 1
            total_steps += 1

        val_res = evaluate_trajbert(model, mapper, *val_pack, device=device, batch_size=256)
        val_mae = val_res["mae_m"]
        scheduler.step(val_mae)
        if val_mae < best_mae - 1e-4:
            best_mae = val_mae
            best_ep = ep
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1

        if ep == 1 or ep % 20 == 0 or (bad == 0 and ep % 5 == 0):
            cur_lr = optimizer.param_groups[0]["lr"]
            print(
                f"  [{tag}] Ep {ep:03d}/{max_epochs} | lr={cur_lr:.1e} | loss={tot_loss/max(1,nb):.4f} "
                f"| val acc@1={val_res['grid_acc@1']:.4f} mrr={val_res['grid_mrr']:.4f} mae={val_mae:.1f}m",
                flush=True,
            )
        if bad >= patience:
            print(f"  [{tag}] Early stop at ep {ep} (best_ep={best_ep}, best_val_mae={best_mae:.1f}m, steps={total_steps}, {time.time()-t0:.1f}s)", flush=True)
            break

    model.load_state_dict(best_state)
    info = {
        "best_val_mae": round(best_mae, 2),
        "best_epoch": best_ep,
        "stopped_epoch": ep,
        "total_steps": total_steps,
        "train_sec": round(time.time() - t0, 1),
    }
    return model, info


@torch.no_grad()
def generate_trajbert_rsi_capped(
    model: TrajBERT,
    mapper: SpatialGridMapper,
    real_grids: torch.Tensor,
    real_coords_norm: torch.Tensor,
    real_coords_deg: torch.Tensor,
    real_valid: torch.Tensor,
    device: torch.device,
    fidelity_control: bool = True,
    tau: int = 3,
    max_anchor_mae_m: float = 150.0,
    min_anchor_top_tau_rate: float = 0.70,
    top_k: int = 3,
    perturb_ratio: float = 0.5,
    trials_per_traj: int = 2,
    max_count: int = 1000,
    batch_size: int = 256,
    seed: int = 42,
):
    set_seed(seed)
    model.eval()
    N, L = real_grids.shape
    centers_t = torch.tensor(mapper.id_centers, dtype=torch.float32, device=device)

    syn_grids_list, syn_cn_list, syn_valid_list = [], [], []
    acc_scores = []
    tot_trials = 0
    raw_accepted = 0
    anchor_maes_all, anchor_maes_acc, changed_ratio_list = [], [], []

    for _ in range(trials_per_traj):
        for start in range(0, N, batch_size):
            end = min(N, start + batch_size)
            fg = real_grids[start:end].to(device)
            fcn = real_coords_norm[start:end].to(device)
            fcd = real_coords_deg[start:end].to(device)
            vm = real_valid[start:end].to(device)
            B = fg.size(0)
            tot_trials += B

            m1 = (torch.rand((B, L), device=device) < perturb_ratio) & (vm == 1)
            m1[:, 0] = False
            a1 = ((vm == 1) & (~m1)).long()
            in_g1 = torch.where(a1 == 1, fg, torch.where(m1, torch.ones_like(fg), torch.zeros_like(fg)))
            in_c1 = fcn * a1.unsqueeze(-1).float()

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                g_logits1, p_cn1 = model(in_g1, in_c1, a1, vm)
            g_logits1 = g_logits1.float()
            g_logits1[:, :, 0:2] = -1e9

            tv, ti = torch.topk(g_logits1, k=top_k, dim=-1)
            probs = F.softmax(tv, dim=-1)
            flat_pick = torch.multinomial(probs.view(-1, top_k), 1).view(B, L, 1)
            gen_g = ti.gather(-1, flat_pick).squeeze(-1)

            cf_grids = torch.where(m1, gen_g, fg)
            gen_deg = centers_t[gen_g]
            p_deg1 = mapper.denormalize_coords_torch(p_cn1.float())
            step_diff = haversine_m_torch(p_deg1[..., 0], p_deg1[..., 1], gen_deg[..., 0], gen_deg[..., 1])
            chosen_deg = torch.where((step_diff <= 200.0).unsqueeze(-1), p_deg1, gen_deg)
            chosen_cn = torch.stack([
                2.0 * (chosen_deg[..., 0] - mapper.lon_min) / max(1e-6, mapper.lon_max - mapper.lon_min) - 1.0,
                2.0 * (chosen_deg[..., 1] - mapper.lat_min) / max(1e-6, mapper.lat_max - mapper.lat_min) - 1.0,
            ], dim=-1)
            cf_cn = torch.where(m1.unsqueeze(-1), chosen_cn, fcn)

            if fidelity_control:
                a2 = m1.long()
                m2 = (a1 == 1)
                in_g2 = torch.where(a2 == 1, cf_grids, torch.where(m2, torch.ones_like(fg), torch.zeros_like(fg)))
                in_c2 = cf_cn * a2.unsqueeze(-1).float()

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    g_logits2, p_cn2 = model(in_g2, in_c2, a2, vm)
                g_logits2 = g_logits2.float()
                g_logits2[:, :, 0:2] = -1e9

                tgt_scores2 = g_logits2.gather(-1, fg.unsqueeze(-1))
                ranks2 = (g_logits2 > tgt_scores2).sum(dim=-1) + 1
                p_deg2 = mapper.denormalize_coords_torch(p_cn2.float())
                err_m2 = haversine_m_torch(p_deg2[..., 0], p_deg2[..., 1], fcd[..., 0], fcd[..., 1])

                m2_f = m2.float()
                denom = m2_f.sum(dim=-1).clamp(min=1.0)
                traj_anchor_mae = (err_m2 * m2_f).sum(dim=-1) / denom
                traj_top_tau = (((ranks2 <= tau) & m2).float().sum(dim=-1)) / denom

                accept_mask = (traj_anchor_mae <= max_anchor_mae_m) & (traj_top_tau >= min_anchor_top_tau_rate)
                anchor_maes_all.extend(traj_anchor_mae.cpu().tolist())
            else:
                traj_anchor_mae = torch.zeros(B, device=device)
                accept_mask = torch.ones(B, dtype=torch.bool, device=device)

            changed_frac = (((cf_grids != fg) & m1).float().sum(dim=-1)) / m1.float().sum(dim=-1).clamp(min=1.0)
            accept_mask = accept_mask & (changed_frac > 0.05)

            if accept_mask.any():
                syn_grids_list.append(cf_grids[accept_mask].cpu())
                syn_cn_list.append(cf_cn[accept_mask].cpu())
                syn_valid_list.append(vm[accept_mask].cpu())
                raw_accepted += int(accept_mask.sum().item())
                changed_ratio_list.extend(changed_frac[accept_mask].cpu().tolist())
                acc_scores.extend(traj_anchor_mae[accept_mask].cpu().tolist())
                if fidelity_control:
                    anchor_maes_acc.extend(traj_anchor_mae[accept_mask].cpu().tolist())

    syn_g = torch.cat(syn_grids_list, dim=0)
    syn_cn = torch.cat(syn_cn_list, dim=0)
    syn_v = torch.cat(syn_valid_list, dim=0)

    if len(syn_g) > max_count:
        if fidelity_control:
            # Select top-fidelity (lowest anchor MAE) trajectories up to max_count
            order = np.argsort(np.array(acc_scores))[:max_count]
        else:
            rng = np.random.default_rng(seed + 999)
            order = rng.choice(len(syn_g), size=max_count, replace=False)
        idx = torch.tensor(order, dtype=torch.long)
        syn_g = syn_g[idx]
        syn_cn = syn_cn[idx]
        syn_v = syn_v[idx]
        if fidelity_control:
            anchor_maes_acc = [anchor_maes_acc[i] for i in order]
        changed_ratio_list = [changed_ratio_list[i] for i in order]

    stats = {
        "trials": tot_trials,
        "raw_accepted": raw_accepted,
        "final_kept": len(syn_g),
        "alpha": round(len(syn_g) / max(1, N), 4),
        "changed_frac_mean": round(float(np.mean(changed_ratio_list)), 4) if changed_ratio_list else 0.0,
        "anchor_mae_all_mean": round(float(np.mean(anchor_maes_all)), 2) if anchor_maes_all else None,
        "anchor_mae_kept_mean": round(float(np.mean(anchor_maes_acc)), 2) if anchor_maes_acc else None,
    }
    return syn_g, syn_cn, syn_v, stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--city", type=str, default="chengdu")
    parser.add_argument("--n_train", type=int, default=2000)
    parser.add_argument("--cell_deg", type=float, default=0.001)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--max_epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--max_alpha", type=float, default=0.5)
    parser.add_argument("--syn_weight", type=float, default=0.5)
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

    tr_full = full_tr[tr_slice]
    tr_vm = valid_tr[tr_slice]

    va_full = full_tr[va_slice]
    va_am = tr_npz["attn_mask"][va_slice]
    va_mm = tr_npz["miss_mask"][va_slice]
    va_vm = valid_tr[va_slice]

    te_full = te_npz["traj"] + te_npz["miss_label"]
    te_am = te_npz["attn_mask"]
    te_mm = te_npz["miss_mask"]
    te_vm = (te_am | te_mm).astype(np.int64)

    mapper = SpatialGridMapper(cell_deg=args.cell_deg)
    mapper.fit(tr_full, tr_vm)
    print(f"[{args.city}] n_train={args.n_train}, n_val=2000, n_test={len(te_full)}, vocab={mapper.num_vocab}", flush=True)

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

    s = args.seed
    out_dir = f"{ROOT_DIR}/outputs/trajbert"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{args.city}_n{args.n_train}_converged_s{s}.json")

    # 1. Converged Base
    print(f"\n=== [1/4] Base (seed={s}, bs={args.batch_size}, max_ep={args.max_epochs}, patience={args.patience}) ===", flush=True)
    set_seed(s)
    base_m = TrajBERT(mapper.num_vocab, max_len=150, d_model=256, nhead=8, num_layers=4, dropout=0.1).to(device)
    base_m, base_info = train_trajbert_converged(
        base_m, mapper, tr_g, tr_cn, tr_v, torch.ones(len(tr_g)),
        val_pack, device, max_epochs=args.max_epochs, batch_size=args.batch_size,
        lr=1e-3, patience=args.patience, lr_patience=6, tag="Base"
    )
    base_res = evaluate_trajbert(base_m, mapper, *test_pack, device=device)
    base_state = copy.deepcopy(base_m.state_dict())
    print(f"[BASE] {base_info} | TEST: {base_res}", flush=True)

    # Generate ST-RSI (capped at max_alpha)
    max_syn = int(round(len(tr_g) * args.max_alpha))
    mae_thresh = max(120.0, base_info["best_val_mae"] * 1.05)
    syn_g, syn_cn, syn_v, gen_stats = generate_trajbert_rsi_capped(
        base_m, mapper, tr_g, tr_cn, tr_cd, tr_v, device,
        fidelity_control=True, tau=3, max_anchor_mae_m=mae_thresh,
        min_anchor_top_tau_rate=0.75, top_k=3, trials_per_traj=2,
        max_count=max_syn, seed=s + 100
    )
    print(f"\n[ST-RSI Gen] {gen_stats}", flush=True)

    comb_g = torch.cat([tr_g, syn_g], dim=0)
    comb_cn = torch.cat([tr_cn, syn_cn], dim=0)
    comb_v = torch.cat([tr_v, syn_v], dim=0)
    comb_w = torch.cat([torch.ones(len(tr_g)), torch.full((len(syn_g),), args.syn_weight)], dim=0)

    # 2. ST-RSI-Retrain (from scratch, same protocol)
    print(f"\n=== [2/4] ST-RSI-Retrain (alpha={gen_stats["alpha"]}, w_syn={args.syn_weight}) ===", flush=True)
    set_seed(s)
    m_ret = TrajBERT(mapper.num_vocab, max_len=150, d_model=256, nhead=8, num_layers=4, dropout=0.1).to(device)
    m_ret, ret_info = train_trajbert_converged(
        m_ret, mapper, comb_g, comb_cn, comb_v, comb_w,
        val_pack, device, max_epochs=args.max_epochs, batch_size=args.batch_size,
        lr=1e-3, patience=args.patience, lr_patience=6, tag="ST-RSI-Retrain"
    )
    ret_res = evaluate_trajbert(m_ret, mapper, *test_pack, device=device)
    print(f"[ST-RSI-Retrain] {ret_info} | TEST: {ret_res}", flush=True)

    # 3. ST-RSI-FT (from converged base, small lr)
    print(f"\n=== [3/4] ST-RSI-FT (from converged base, lr=1e-4) ===", flush=True)
    set_seed(s)
    m_ft = TrajBERT(mapper.num_vocab, max_len=150, d_model=256, nhead=8, num_layers=4, dropout=0.1).to(device)
    m_ft.load_state_dict(copy.deepcopy(base_state))
    m_ft, ft_info = train_trajbert_converged(
        m_ft, mapper, comb_g, comb_cn, comb_v, comb_w,
        val_pack, device, max_epochs=100, batch_size=args.batch_size,
        lr=1e-4, patience=args.patience, lr_patience=5, tag="ST-RSI-FT"
    )
    ft_res = evaluate_trajbert(m_ft, mapper, *test_pack, device=device)
    print(f"[ST-RSI-FT] {ft_info} | TEST: {ft_res}", flush=True)

    # 4. No-Fidelity-Retrain (exact same synthetic count, no fidelity filter, top_k=5)
    print(f"\n=== [4/4] No-Fidelity-Retrain (matched count={len(syn_g)}, top_k=5) ===", flush=True)
    nf_g, nf_cn, nf_v, nf_stats = generate_trajbert_rsi_capped(
        base_m, mapper, tr_g, tr_cn, tr_cd, tr_v, device,
        fidelity_control=False, top_k=5, trials_per_traj=2,
        max_count=len(syn_g), seed=s + 200
    )
    print(f"[No-Fidelity Gen] {nf_stats}", flush=True)
    nf_cg = torch.cat([tr_g, nf_g], dim=0)
    nf_ccn = torch.cat([tr_cn, nf_cn], dim=0)
    nf_cv = torch.cat([tr_v, nf_v], dim=0)
    nf_cw = torch.cat([torch.ones(len(tr_g)), torch.full((len(nf_g),), args.syn_weight)], dim=0)

    set_seed(s)
    m_nf = TrajBERT(mapper.num_vocab, max_len=150, d_model=256, nhead=8, num_layers=4, dropout=0.1).to(device)
    m_nf, nf_info = train_trajbert_converged(
        m_nf, mapper, nf_cg, nf_ccn, nf_cv, nf_cw,
        val_pack, device, max_epochs=args.max_epochs, batch_size=args.batch_size,
        lr=1e-3, patience=args.patience, lr_patience=6, tag="No-Fidelity-Retrain"
    )
    nf_res = evaluate_trajbert(m_nf, mapper, *test_pack, device=device)
    print(f"[No-Fidelity-Retrain] {nf_info} | TEST: {nf_res}", flush=True)

    out = {
        "config": vars(args),
        "vocab": mapper.num_vocab,
        "base": {"train": base_info, "test": base_res},
        "gen_stats": gen_stats,
        "st_rsi_retrain": {"train": ret_info, "test": ret_res},
        "st_rsi_ft": {"train": ft_info, "test": ft_res},
        "no_fidelity_retrain": {"train": nf_info, "test": nf_res, "gen_stats": nf_stats},
    }
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
