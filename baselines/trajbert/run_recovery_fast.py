import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repo root
from retraj_paths import ROOT_DIR, RAW_DIR, GPU
import argparse
import copy
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from run_trajbert_rsi import SpatialGridMapper, haversine_m_torch, set_seed
from run_recovery_screen import build_model


@torch.no_grad()
def evaluate_gpu_resident(model, mapper, pack_gpu, batch_size=512):
    """Zero-copy GPU-resident evaluation."""
    model.eval()
    fg_all, fcn_all, fcd_all, am_all, mm_all = pack_gpu
    N = fg_all.size(0)
    tot_pts = 0
    sum_acc1 = sum_acc5 = sum_acc10 = sum_mrr = 0.0
    sum_mae = sum_sq_err = 0.0

    for start in range(0, N, batch_size):
        end = min(N, start + batch_size)
        fg = fg_all[start:end]
        fcn = fcn_all[start:end]
        fcd = fcd_all[start:end]
        am = am_all[start:end]
        mm = mm_all[start:end]
        vm = (am | mm).long()

        in_g = torch.where(am == 1, fg, torch.where(mm == 1, torch.ones_like(fg), torch.zeros_like(fg)))
        in_c = fcn * am.unsqueeze(-1).float()

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            g_logits, p_cn = model(in_g, in_c, am, vm)
        g_logits = g_logits.float()
        g_logits[:, :, 0:2] = -1e9

        m_bool = (mm == 1)
        if not m_bool.any():
            continue
        logits_m = g_logits[m_bool]
        tgt_g = fg[m_bool]
        tgt_scores = logits_m.gather(1, tgt_g.unsqueeze(1))
        ranks = (logits_m > tgt_scores).sum(dim=-1) + 1
        rf = ranks.double()

        sum_acc1 += float((ranks <= 1).sum().item())
        sum_acc5 += float((ranks <= 5).sum().item())
        sum_acc10 += float((ranks <= 10).sum().item())
        sum_mrr += float((1.0 / rf).sum().item())

        p_deg = mapper.denormalize_coords_torch(p_cn.float())[m_bool]
        t_deg = fcd[m_bool]
        err_m = haversine_m_torch(p_deg[:, 0], p_deg[:, 1], t_deg[:, 0], t_deg[:, 1])
        sum_mae += float(err_m.sum().item())
        sum_sq_err += float((err_m ** 2).sum().item())
        tot_pts += int(m_bool.sum().item())

    return {
        "grid_acc@1": round(sum_acc1 / max(1, tot_pts), 4),
        "grid_acc@5": round(sum_acc5 / max(1, tot_pts), 4),
        "grid_acc@10": round(sum_acc10 / max(1, tot_pts), 4),
        "grid_mrr": round(sum_mrr / max(1, tot_pts), 4),
        "mae_m": round(sum_mae / max(1, tot_pts), 2),
        "rmse_m": round(math.sqrt(sum_sq_err / max(1, tot_pts)), 2),
        "points": tot_pts,
    }


def train_fast_gpu(
    model,
    mapper,
    tr_g_gpu,
    tr_cn_gpu,
    tr_v_gpu,
    tr_w_gpu,
    val_pack_gpu,
    device,
    max_epochs=150,
    batch_size=128,
    lr=1e-3,
    patience=12,
    lr_patience=5,
    eval_every=2,
    dynamic_mask_prob=0.5,
    tag="",
):
    t0 = time.time()
    N = tr_g_gpu.size(0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=max(2, lr_patience // eval_every), min_lr=1e-5
    )

    best_mae = 1e9
    best_ep = 0
    best_state = copy.deepcopy(model.state_dict())
    bad_evals = 0
    max_bad_evals = max(4, math.ceil(patience / eval_every))
    total_steps = 0

    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(N, device=device)
        tot_loss = 0.0
        nb = 0
        for start in range(0, N, batch_size):
            idx = perm[start : start + batch_size]
            fg = tr_g_gpu[idx]
            fcn = tr_cn_gpu[idx]
            vm = tr_v_gpu[idx]
            w = tr_w_gpu[idx]
            B, L = fg.shape

            rand_m = (torch.rand((B, L), device=device) < dynamic_mask_prob) & (vm == 1)
            rand_m[:, 0] = False
            am = ((vm == 1) & (~rand_m)).long()
            mm = rand_m.long()

            in_g = torch.where(am == 1, fg, torch.where(mm == 1, torch.ones_like(fg), torch.zeros_like(fg)))
            in_c = fcn * am.unsqueeze(-1).float()

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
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

        if ep == 1 or ep % eval_every == 0 or ep == max_epochs:
            val_res = evaluate_gpu_resident(model, mapper, val_pack_gpu, batch_size=512)
            val_mae = val_res["mae_m"]
            scheduler.step(val_mae)
            if val_mae < best_mae - 1e-4:
                best_mae = val_mae
                best_ep = ep
                best_state = copy.deepcopy(model.state_dict())
                bad_evals = 0
            else:
                bad_evals += 1
            if ep == 1 or ep % 20 == 0:
                cur_lr = optimizer.param_groups[0]["lr"]
                print(
                    f"  [{tag}] Ep {ep:03d}/{max_epochs} | lr={cur_lr:.1e} | loss={tot_loss/max(1,nb):.4f} "
                    f"| val acc@1={val_res['grid_acc@1']:.4f} mrr={val_res['grid_mrr']:.4f} mae={val_mae:.1f}m",
                    flush=True,
                )
            if bad_evals >= max_bad_evals:
                print(
                    f"  [{tag}] Early stop at ep {ep} (best_ep={best_ep}, best_val_mae={best_mae:.1f}m, steps={total_steps}, {time.time()-t0:.1f}s)",
                    flush=True,
                )
                break

    model.load_state_dict(best_state)
    return model, {
        "best_val_mae": round(best_mae, 2),
        "best_epoch": best_ep,
        "stopped_epoch": ep,
        "total_steps": total_steps,
        "train_sec": round(time.time() - t0, 1),
    }


@torch.no_grad()
def generate_fast_gpu(
    model,
    mapper,
    rg_gpu,
    rcn_gpu,
    rcd_gpu,
    rv_gpu,
    device,
    fidelity_control=True,
    tau=3,
    max_anchor_mae_m=150.0,
    min_anchor_top_tau_rate=0.70,
    top_k=3,
    perturb_ratio=0.5,
    trials_per_traj=2,
    max_count=1000,
    batch_size=512,
    seed=42,
):
    set_seed(seed)
    model.eval()
    N, L = rg_gpu.shape
    centers_t = torch.tensor(mapper.id_centers, dtype=torch.float32, device=device)

    syn_g_list, syn_cn_list, syn_v_list, acc_scores = [], [], [], []
    tot_trials = 0
    raw_accepted = 0
    anchor_maes_all, anchor_maes_acc, changed_list = [], [], []

    for _ in range(trials_per_traj):
        for start in range(0, N, batch_size):
            end = min(N, start + batch_size)
            fg = rg_gpu[start:end]
            fcn = rcn_gpu[start:end]
            fcd = rcd_gpu[start:end]
            vm = rv_gpu[start:end]
            B = fg.size(0)
            tot_trials += B

            m1 = (torch.rand((B, L), device=device) < perturb_ratio) & (vm == 1)
            m1[:, 0] = False
            a1 = ((vm == 1) & (~m1)).long()
            in_g1 = torch.where(a1 == 1, fg, torch.where(m1, torch.ones_like(fg), torch.zeros_like(fg)))
            in_c1 = fcn * a1.unsqueeze(-1).float()

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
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

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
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
                syn_g_list.append(cf_grids[accept_mask])
                syn_cn_list.append(cf_cn[accept_mask])
                syn_v_list.append(vm[accept_mask])
                raw_accepted += int(accept_mask.sum().item())
                changed_list.extend(changed_frac[accept_mask].cpu().tolist())
                acc_scores.extend(traj_anchor_mae[accept_mask].cpu().tolist())
                if fidelity_control:
                    anchor_maes_acc.extend(traj_anchor_mae[accept_mask].cpu().tolist())

    syn_g = torch.cat(syn_g_list, dim=0)
    syn_cn = torch.cat(syn_cn_list, dim=0)
    syn_v = torch.cat(syn_v_list, dim=0)

    if len(syn_g) > max_count:
        if fidelity_control:
            order = np.argsort(np.array(acc_scores))[:max_count]
        else:
            rng = np.random.default_rng(seed + 999)
            order = rng.choice(len(syn_g), size=max_count, replace=False)
        idx = torch.tensor(order, dtype=torch.long, device=device)
        syn_g = syn_g[idx]
        syn_cn = syn_cn[idx]
        syn_v = syn_v[idx]
        if fidelity_control:
            anchor_maes_acc = [anchor_maes_acc[i] for i in order]
        changed_list = [changed_list[i] for i in order]

    stats = {
        "trials": tot_trials,
        "raw_accepted": raw_accepted,
        "final_kept": len(syn_g),
        "alpha": round(len(syn_g) / max(1, N), 4),
        "changed_frac_mean": round(float(np.mean(changed_list)), 4) if changed_list else 0.0,
        "anchor_mae_all_mean": round(float(np.mean(anchor_maes_all)), 2) if anchor_maes_all else None,
        "anchor_mae_kept_mean": round(float(np.mean(anchor_maes_acc)), 2) if anchor_maes_acc else None,
    }
    return syn_g, syn_cn, syn_v, stats


def make_custom_mask(valid_mask: np.ndarray, miss_prob: float, seed: int):
    rng = np.random.default_rng(seed)
    N, L = valid_mask.shape
    mm = ((rng.random((N, L)) < miss_prob) & (valid_mask == 1)).astype(np.int64)
    mm[:, 0] = 0
    # Ensure last valid point is kept as anchor too
    for i in range(N):
        nz = np.where(valid_mask[i] == 1)[0]
        if len(nz) > 0:
            mm[i, nz[-1]] = 0
    am = ((valid_mask == 1) & (mm == 0)).astype(np.int64)
    return am, mm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--city", type=str, default="porto")
    parser.add_argument("--backbone", type=str, default="trajbert", choices=["trajbert", "bigru"])
    parser.add_argument("--n_train", type=int, default=14000)
    parser.add_argument("--cell_deg", type=float, default=0.002)
    parser.add_argument("--miss_prob", type=float, default=0.5)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--max_epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--max_alpha", type=float, default=0.3)
    parser.add_argument("--syn_weight", type=float, default=0.5)
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    base_dir = f"{RAW_DIR}/{args.city}/TrajBERT"
    tr_npz = np.load(os.path.join(base_dir, f"TrajBERT_{args.city}_train.npz"))
    te_npz = np.load(os.path.join(base_dir, f"TrajBERT_{args.city}_test.npz"))

    full_tr = tr_npz["traj"] + tr_npz["miss_label"]
    valid_tr = (tr_npz["attn_mask"] | tr_npz["miss_mask"]).astype(np.int64)
    val_start = len(full_tr) - 2000
    tr_slice = slice(0, min(args.n_train, val_start))
    va_slice = slice(val_start, len(full_tr))

    tr_full, tr_vm = full_tr[tr_slice], valid_tr[tr_slice]
    va_full, va_vm = full_tr[va_slice], valid_tr[va_slice]
    te_full = te_npz["traj"] + te_npz["miss_label"]
    te_vm = (te_npz["attn_mask"] | te_npz["miss_mask"]).astype(np.int64)

    if abs(args.miss_prob - 0.5) < 1e-6:
        va_am, va_mm = tr_npz["attn_mask"][va_slice], tr_npz["miss_mask"][va_slice]
        te_am, te_mm = te_npz["attn_mask"], te_npz["miss_mask"]
    else:
        va_am, va_mm = make_custom_mask(va_vm, args.miss_prob, seed=777)
        te_am, te_mm = make_custom_mask(te_vm, args.miss_prob, seed=888)

    mapper = SpatialGridMapper(cell_deg=args.cell_deg)
    mapper.fit(tr_full, tr_vm)
    n_tr_actual = len(tr_full)
    miss_tag = f"m{int(round(args.miss_prob*100))}"
    print(f"\n=== [FAST-GPU] {args.city.upper()} | {args.backbone} | n={n_tr_actual} | {miss_tag} | vocab={mapper.num_vocab} ===", flush=True)

    # Pre-load all tensors onto GPU once!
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

    out_dir = f"{ROOT_DIR}/outputs/trajbert"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{args.city}_n{n_tr_actual}_{args.backbone}_{miss_tag}_s{args.seed}.json")

    s = args.seed
    # 1. Base
    set_seed(s)
    base_m = build_model(args.backbone, mapper.num_vocab, device)
    base_m, base_info = train_fast_gpu(
        base_m, mapper, tr_g, tr_cn, tr_v, torch.ones(len(tr_g), device=device),
        val_pack, device, max_epochs=args.max_epochs, batch_size=args.batch_size,
        lr=1e-3, patience=args.patience, lr_patience=6, eval_every=2,
        dynamic_mask_prob=args.miss_prob, tag=f"{args.city}-{miss_tag}-Base"
    )
    base_res = evaluate_gpu_resident(base_m, mapper, test_pack)
    print(f"[{args.city}-{miss_tag} BASE] {base_info} | TEST: {base_res}", flush=True)

    # Generate ST-RSI
    max_syn = int(round(len(tr_g) * args.max_alpha))
    mae_thresh = max(100.0, base_info["best_val_mae"] * 1.15)
    syn_g, syn_cn, syn_v, gen_stats = generate_fast_gpu(
        base_m, mapper, tr_g, tr_cn, tr_cd, tr_v, device,
        fidelity_control=True, tau=5 if args.miss_prob > 0.6 else 3,
        max_anchor_mae_m=mae_thresh, min_anchor_top_tau_rate=0.60 if args.miss_prob > 0.6 else 0.70,
        top_k=3, perturb_ratio=0.5, trials_per_traj=2, max_count=max_syn, seed=s + 100
    )
    print(f"[{args.city}-{miss_tag} ST-RSI Gen] {gen_stats}", flush=True)

    comb_g = torch.cat([tr_g, syn_g], dim=0)
    comb_cn = torch.cat([tr_cn, syn_cn], dim=0)
    comb_v = torch.cat([tr_v, syn_v], dim=0)
    comb_w = torch.cat([torch.ones(len(tr_g), device=device), torch.full((len(syn_g),), args.syn_weight, device=device)], dim=0)

    # 2. ST-RSI-Retrain
    set_seed(s)
    m_ret = build_model(args.backbone, mapper.num_vocab, device)
    m_ret, ret_info = train_fast_gpu(
        m_ret, mapper, comb_g, comb_cn, comb_v, comb_w,
        val_pack, device, max_epochs=args.max_epochs, batch_size=args.batch_size,
        lr=1e-3, patience=args.patience, lr_patience=6, eval_every=2,
        dynamic_mask_prob=args.miss_prob, tag=f"{args.city}-{miss_tag}-STRSI"
    )
    ret_res = evaluate_gpu_resident(m_ret, mapper, test_pack)
    print(f"[{args.city}-{miss_tag} ST-RSI] {ret_info} | TEST: {ret_res}", flush=True)

    # 3. No-Fidelity-Retrain (matched count)
    nf_g, nf_cn, nf_v, nf_stats = generate_fast_gpu(
        base_m, mapper, tr_g, tr_cn, tr_cd, tr_v, device,
        fidelity_control=False, top_k=5, perturb_ratio=0.5, trials_per_traj=2,
        max_count=len(syn_g), seed=s + 200
    )
    nf_cg = torch.cat([tr_g, nf_g], dim=0)
    nf_ccn = torch.cat([tr_cn, nf_cn], dim=0)
    nf_cv = torch.cat([tr_v, nf_v], dim=0)
    nf_cw = torch.cat([torch.ones(len(tr_g), device=device), torch.full((len(nf_g),), args.syn_weight, device=device)], dim=0)

    set_seed(s)
    m_nf = build_model(args.backbone, mapper.num_vocab, device)
    m_nf, nf_info = train_fast_gpu(
        m_nf, mapper, nf_cg, nf_ccn, nf_cv, nf_cw,
        val_pack, device, max_epochs=args.max_epochs, batch_size=args.batch_size,
        lr=1e-3, patience=args.patience, lr_patience=6, eval_every=2,
        dynamic_mask_prob=args.miss_prob, tag=f"{args.city}-{miss_tag}-NoFid"
    )
    nf_res = evaluate_gpu_resident(m_nf, mapper, test_pack)
    print(f"[{args.city}-{miss_tag} NoFid] {nf_info} | TEST: {nf_res}", flush=True)

    out = {
        "config": vars(args),
        "vocab": mapper.num_vocab,
        "base": {"train": base_info, "test": base_res},
        "gen_stats": gen_stats,
        "st_rsi_retrain": {"train": ret_info, "test": ret_res},
        "no_fidelity_retrain": {"train": nf_info, "test": nf_res, "gen_stats": nf_stats},
    }
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
