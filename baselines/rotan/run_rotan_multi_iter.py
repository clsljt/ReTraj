import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repo root
from retraj_paths import ROOT_DIR, DATA_DIR, GPU
import argparse
import copy
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from run_rotan_rsi import ROTAN, evaluate_rotan, load_checkin_tensors, set_seed, train_rotan


@torch.no_grad()
def generate_rotan_step_rsi(
    model,
    pool_dict,
    coords_deg_gpu,
    coords_norm_gpu,
    device,
    fidelity_control=True,
    tau=30,
    top_k=10,
    v_max_kmh=60.0,
    target_add=1000,
    w_syn=0.5,
    seed=42,
):
    """2-step Causal Rollout with vocab-adaptive tau and unified physical speed guardrail."""
    set_seed(seed)
    model.eval()
    N, L = pool_dict["in_locs"].shape
    syn_il, syn_tl, syn_it, syn_th, syn_ui, syn_lm, scores_list = [], [], [], [], [], [], []

    for _ in range(2):
        for start in range(0, N, 512):
            end = min(N, start + 512)
            il = pool_dict["in_locs"][start:end]
            tl = pool_dict["tgt_locs"][start:end]
            it = pool_dict["in_times"][start:end]
            th = pool_dict["in_th"][start:end]
            ui = pool_dict["uids"][start:end]
            B = il.size(0)
            cn = coords_norm_gpu[il]

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(il, it, th, cn, ui)
            logits = logits.float()
            logits[:, :, 0] = -1e9
            probs = F.softmax(logits, dim=-1)
            pmax, _ = probs.max(dim=-1)

            seq_lens = (tl > 0).sum(dim=-1)
            # Need at least 2 steps after pivot if possible, else 1
            valid_pos = (tl > 0) & (torch.arange(L, device=device).unsqueeze(0) < (seq_lens - 1).clamp(min=1).unsqueeze(1))
            if not valid_pos.any():
                continue

            if fidelity_control:
                mid = valid_pos & (pmax >= 0.10) & (pmax < 0.75)
                cand_mask = torch.where(mid.any(dim=-1, keepdim=True), mid, valid_pos)
            else:
                cand_mask = valid_pos

            has_pos = cand_mask.any(dim=-1)
            if not has_pos.any():
                continue

            rand_w = torch.rand((B, L), device=device) * cand_mask.float()
            piv_j = rand_w.argmax(dim=-1)
            row_idx = torch.arange(B, device=device)

            # Step 1 counterfactual sampling (same top_k for both arms!)
            piv_logits = logits[row_idx, piv_j]
            tv, ti = torch.topk(piv_logits, k=top_k, dim=-1)
            pick = torch.multinomial(F.softmax(tv, dim=-1), 1).squeeze(-1)
            cf_poi1 = ti[row_idx, pick]

            cf_il = il.clone()
            cf_tl = tl.clone()
            j1 = (piv_j + 1).clamp(max=L - 1)
            cf_il[row_idx, j1] = cf_poi1
            cf_tl[row_idx, piv_j] = cf_poi1

            # Step 2 autoregressive rollout at j1
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits2 = model(cf_il, it, th, coords_norm_gpu[cf_il], ui)
            logits2 = logits2.float()
            logits2[:, :, 0] = -1e9
            l2_j1 = logits2[row_idx, j1]

            has_j2 = (j1 + 1 < seq_lens) & (j1 + 1 < L)
            j2 = (j1 + 1).clamp(max=L - 1)
            tv2, ti2 = torch.topk(l2_j1, k=top_k, dim=-1)
            pick2 = torch.multinomial(F.softmax(tv2, dim=-1), 1).squeeze(-1)
            cf_poi2 = ti2[row_idx, pick2]
            cf_il_2 = cf_il.clone()
            cf_tl_2 = cf_tl.clone()
            cf_il_2[row_idx, j2] = torch.where(has_j2, cf_poi2, cf_il[row_idx, j2])
            cf_tl_2[row_idx, j1] = torch.where(has_j2, cf_poi2, cf_tl[row_idx, j1])

            # Unified physical guardrail on step 1
            c_prev = coords_deg_gpu[il[row_idx, piv_j]]
            c_new = coords_deg_gpu[cf_poi1]
            dlat = (c_new[:, 0] - c_prev[:, 0]) * 111.0
            dlon = (c_new[:, 1] - c_prev[:, 1]) * 111.0 * torch.cos(c_prev[:, 0] * math.pi / 180.0)
            dist_km = torch.sqrt(dlat ** 2 + dlon ** 2 + 1e-8)
            dt_h = (th[row_idx, j1] - th[row_idx, piv_j]).clamp(min=0.05)
            phys_ok = dist_km <= torch.clamp(v_max_kmh * dt_h, min=2.0, max=60.0)
            changed = (cf_poi1 != tl[row_idx, piv_j]) & has_pos

            if fidelity_control:
                # Check self-consistency: real anchor after modified step(s) must rank within Top-tau!
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits3 = model(cf_il_2, it, th, coords_norm_gpu[cf_il_2], ui)
                logits3 = logits3.float()
                logits3[:, :, 0] = -1e9
                chk_pos = torch.where(has_j2, j2, j1)
                real_anchor = tl[row_idx, chk_pos]
                l_chk = logits3[row_idx, chk_pos]
                t_sc = l_chk.gather(1, real_anchor.unsqueeze(1))
                rank_anchor = (l_chk > t_sc).sum(dim=-1) + 1
                accept = changed & phys_ok & (real_anchor > 0) & (rank_anchor <= tau)
                score = rank_anchor.float()
            else:
                accept = changed
                score = torch.zeros(B, device=device)

            if accept.any():
                lm_syn = torch.zeros((B, L), dtype=torch.float32, device=device)
                lm_syn[row_idx, piv_j] = w_syn
                lm_syn[row_idx, j1] = w_syn
                lm_syn[row_idx, j2] = torch.where(has_j2, torch.full_like(lm_syn[row_idx, j2], w_syn), lm_syn[row_idx, j2])

                syn_il.append(cf_il_2[accept])
                syn_tl.append(cf_tl_2[accept])
                syn_it.append(it[accept])
                syn_th.append(th[accept])
                syn_ui.append(ui[accept])
                syn_lm.append(lm_syn[accept])
                scores_list.append(score[accept])

    if not syn_il:
        return pool_dict, {"kept": 0, "alpha": 0.0}

    s_il = torch.cat(syn_il, dim=0)
    s_tl = torch.cat(syn_tl, dim=0)
    s_it = torch.cat(syn_it, dim=0)
    s_th = torch.cat(syn_th, dim=0)
    s_ui = torch.cat(syn_ui, dim=0)
    s_lm = torch.cat(syn_lm, dim=0)
    s_sc = torch.cat(scores_list, dim=0)

    if len(s_il) > target_add:
        idx = torch.argsort(s_sc)[:target_add] if fidelity_control else torch.randperm(len(s_il), device=device)[:target_add]
        s_il, s_tl, s_it, s_th, s_ui, s_lm = s_il[idx], s_tl[idx], s_it[idx], s_th[idx], s_ui[idx], s_lm[idx]

    comb = {
        "in_locs": torch.cat([pool_dict["in_locs"], s_il], dim=0),
        "tgt_locs": torch.cat([pool_dict["tgt_locs"], s_tl], dim=0),
        "in_times": torch.cat([pool_dict["in_times"], s_it], dim=0),
        "in_th": torch.cat([pool_dict["in_th"], s_th], dim=0),
        "uids": torch.cat([pool_dict["uids"], s_ui], dim=0),
        "loss_mask": torch.cat([pool_dict["loss_mask"], s_lm], dim=0),
    }
    return comb, {"kept": int(len(s_il)), "total_pool": int(len(comb["uids"]))}


def run_multi(city: str, pkl_path: str, gpu: int, seed: int, iters: int = 3):
    device = torch.device(f"cuda:{gpu}")
    splits, num_locs, num_users, c_deg, c_norm = load_checkin_tensors(pkl_path, max_len=64, device=device)
    N0 = len(splits["train"]["uids"])
    tau = max(5, min(50, int(0.005 * num_locs)))
    per_iter_add = int(round(N0 * 0.25))
    print(f"\n=== ROTAN Multi-Iter | {city.upper()} | |V|={num_locs} -> vocab-adaptive tau={tau} | N0={N0} | +{per_iter_add}/iter ===", flush=True)

    set_seed(seed)
    base_m = ROTAN(num_locs, num_users).to(device)
    base_m, b_info = train_rotan(base_m, splits["train"], splits["val"], c_norm, device, tag=f"ROTAN-{city}-Iter0")
    b_res = evaluate_rotan(base_m, splits["test"], c_norm)
    print(f"[ROTAN-{city} Iter 0 BASE] TEST: {b_res}", flush=True)

    out = {"city": city, "vocab": num_locs, "tau": tau, "st_rsi": [{"iter": 0, "n": N0, "test": b_res}], "no_fidelity": [{"iter": 0, "n": N0, "test": b_res}]}

    for arm, use_fid in [("st_rsi", True), ("no_fidelity", False)]:
        cur_m = copy.deepcopy(base_m)
        pool = {k: v.clone() for k, v in splits["train"].items()}
        for it in range(1, iters + 1):
            pool, gstats = generate_rotan_step_rsi(
                cur_m, pool, c_deg, c_norm, device,
                fidelity_control=use_fid, tau=tau, top_k=10,
                target_add=per_iter_add, w_syn=0.5, seed=seed + it * 100 + (0 if use_fid else 50)
            )
            set_seed(seed + it)
            nm = ROTAN(num_locs, num_users).to(device)
            nm, tr_info = train_rotan(nm, pool, splits["val"], c_norm, device, tag=f"ROTAN-{city}-{arm}-It{it}")
            te_res = evaluate_rotan(nm, splits["test"], c_norm)
            print(f"[ROTAN-{city} {arm} Iter {it}] gen={gstats} | TEST: {te_res}", flush=True)
            out[arm].append({"iter": it, "n": len(pool["uids"]), "gen": gstats, "train": tr_info, "test": te_res})
            cur_m = nm

    out_p = f"{ROOT_DIR}/outputs/rotan/rotan_{city}_multi_iter_s{seed}.json"
    json.dump(out, open(out_p, "w"), indent=2)
    print(f"Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=int, default=GPU)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    run_multi("sydney", f"{DATA_DIR}/sydney.pkl", args.gpu, args.seed, iters=3)
    run_multi("nyc", f"{DATA_DIR}/nyc.pkl", args.gpu, args.seed, iters=3)
