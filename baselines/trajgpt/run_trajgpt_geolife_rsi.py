import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repo root
from retraj_paths import ROOT_DIR, DATA_DIR, GPU
import copy
import json
import math
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def jsd_from_hist(p_cnt, q_cnt, eps=1e-12):
    p = np.asarray(p_cnt, dtype=np.float64) + eps
    q = np.asarray(q_cnt, dtype=np.float64) + eps
    p /= p.sum()
    q /= q.sum()
    m = 0.5 * (p + q)
    return float(0.5 * (np.sum(p * np.log(p / m)) + np.sum(q * np.log(q / m))))


def build_geolife_tensors(data_dir, win_len=64, stride=16, device=torch.device("cuda")):
    tr_df = pd.read_csv(os.path.join(data_dir, "train.csv"))
    va_df = pd.read_csv(os.path.join(data_dir, "val.csv"))
    te_df = pd.read_csv(os.path.join(data_dir, "test.csv"))

    # Vocabulary from train ONLY (PAD=0, UNK=1, regions=2..V-1)
    uniq_regs = sorted(tr_df["region_id"].astype(str).unique().tolist())
    reg2id = {r: i + 2 for i, r in enumerate(uniq_regs)}
    num_vocab = len(uniq_regs) + 2

    # Region centroids in meters (from train ONLY)
    centroids = np.zeros((num_vocab, 2), dtype=np.float32)
    grp_c = tr_df.groupby(tr_df["region_id"].astype(str))[["x", "y"]].mean()
    for r, row in grp_c.iterrows():
        centroids[reg2id[r]] = [float(row["x"]), float(row["y"])]
    mean_xy = centroids[2:].mean(axis=0)
    std_xy = centroids[2:].std(axis=0) + 1e-6
    centroids[1] = mean_xy
    centroids_norm = (centroids - mean_xy) / std_xy
    centroids_norm[0] = 0.0

    def df_to_windows(df, do_slice=False, max_seqs=None):
        regs_l, xy_l, trv_l, sty_l, hr_l, vm_l = [], [], [], [], [], []
        for sid, g in df.groupby("sequence_id", sort=False):
            r_ids = [reg2id.get(str(r), 1) for r in g["region_id"].values]
            xs = g["x"].values.astype(np.float32)
            ys = g["y"].values.astype(np.float32)
            arr = g["arrival_time"].values.astype(np.float64)
            dep = g["departure_time"].values.astype(np.float64)

            stay_s = np.clip(dep - arr, 60.0, 86400.0 * 3)
            trav_s = np.zeros_like(stay_s)
            trav_s[1:] = np.clip(arr[1:] - dep[:-1], 10.0, 86400.0 * 3)
            trav_s[0] = 600.0

            log_stay = np.log1p(stay_s / 60.0).astype(np.float32)  # log(1 + minutes)
            log_trav = np.log1p(trav_s / 60.0).astype(np.float32)
            hod = ((arr % 86400.0) / 86400.0 * 2.0 * math.pi).astype(np.float32)
            xy_n = np.stack([(xs - mean_xy[0]) / std_xy[0], (ys - mean_xy[1]) / std_xy[1]], axis=-1).astype(np.float32)

            L = len(r_ids)
            if do_slice and L > win_len:
                starts = list(range(0, L - win_len + 1, stride))
                if starts[-1] != L - win_len:
                    starts.append(L - win_len)
            else:
                starts = [0]

            for st in starts:
                ed = min(L, st + win_len)
                seg_L = ed - st
                if seg_L < 12:
                    continue
                pad = win_len - seg_L
                regs_l.append(r_ids[st:ed] + [0] * pad)
                xy_l.append(np.vstack([xy_n[st:ed], np.zeros((pad, 2), dtype=np.float32)]))
                trv_l.append(np.concatenate([log_trav[st:ed], np.zeros(pad, dtype=np.float32)]))
                sty_l.append(np.concatenate([log_stay[st:ed], np.zeros(pad, dtype=np.float32)]))
                hr_l.append(np.concatenate([hod[st:ed], np.zeros(pad, dtype=np.float32)]))
                vm_l.append([1] * seg_L + [0] * pad)
                if max_seqs is not None and len(regs_l) >= max_seqs:
                    break
            if max_seqs is not None and len(regs_l) >= max_seqs:
                break

        return {
            "reg": torch.tensor(np.array(regs_l), dtype=torch.long, device=device),
            "xy": torch.tensor(np.array(xy_l), dtype=torch.float32, device=device),
            "log_trav": torch.tensor(np.array(trv_l), dtype=torch.float32, device=device),
            "log_stay": torch.tensor(np.array(sty_l), dtype=torch.float32, device=device),
            "hod": torch.tensor(np.array(hr_l), dtype=torch.float32, device=device),
            "vm": torch.tensor(np.array(vm_l), dtype=torch.long, device=device),
            "w": torch.ones(len(regs_l), dtype=torch.float32, device=device),
        }

    # Subsample val/test windows if huge? 1668/1709 is super fast on A100! Keep ALL of them!
    tr_sp = df_to_windows(tr_df, do_slice=True)
    va_sp = df_to_windows(va_df, do_slice=False)
    te_sp = df_to_windows(te_df, do_slice=False)

    print(f"[GeoLife-TrajGPT] vocab={num_vocab} | train_wins={len(tr_sp['reg'])} | val_wins={len(va_sp['reg'])} | test_wins={len(te_sp['reg'])}", flush=True)
    return (
        {"train": tr_sp, "val": va_sp, "test": te_sp},
        num_vocab,
        torch.tensor(centroids, dtype=torch.float32, device=device),
        torch.tensor(centroids_norm, dtype=torch.float32, device=device),
    )


class TrajGPTVisit(nn.Module):
    """TrajGPT (SIGSPATIAL 2024): Cascaded Causal Transformer predicting (next_region -> travel_time -> stay_duration)."""
    def __init__(self, num_vocab, max_len=64, d_model=256, nhead=8, num_layers=4, dropout=0.15):
        super().__init__()
        self.num_vocab = num_vocab
        self.reg_emb = nn.Embedding(num_vocab, d_model, padding_idx=0)
        self.feat_proj = nn.Linear(6, d_model)  # xy(2) + log_trav(1) + log_stay(1) + sin/cos(hod)(2)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.reg_head = nn.Linear(d_model, num_vocab)
        # Cascaded duration heads conditioned on hidden state + target region embedding
        self.trav_head = nn.Sequential(nn.Linear(d_model * 2, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))
        self.stay_head = nn.Sequential(nn.Linear(d_model * 2, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))

    def encode(self, reg, xy, log_trav, log_stay, hod, vm):
        B, L = reg.shape
        pos = torch.arange(L, device=reg.device).unsqueeze(0)
        feats = torch.cat([
            xy, log_trav.unsqueeze(-1), log_stay.unsqueeze(-1),
            torch.sin(hod).unsqueeze(-1), torch.cos(hod).unsqueeze(-1)
        ], dim=-1)
        h = self.reg_emb(reg) + self.feat_proj(feats) + self.pos_emb(pos)
        h = self.drop(self.norm(h))
        causal = torch.triu(torch.ones((L, L), device=reg.device, dtype=torch.bool), diagonal=1)
        return self.encoder(h, mask=causal, src_key_padding_mask=(vm == 0))

    def forward(self, reg, xy, log_trav, log_stay, hod, vm, tgt_reg=None):
        h = self.encode(reg, xy, log_trav, log_stay, hod, vm)
        r_logits = self.reg_head(h)
        if tgt_reg is not None:
            r_emb = self.reg_emb(tgt_reg)
            cat = torch.cat([h, r_emb], dim=-1)
            p_trav = F.softplus(self.trav_head(cat).squeeze(-1))
            p_stay = F.softplus(self.stay_head(cat).squeeze(-1))
            return r_logits, p_trav, p_stay
        return r_logits, h


def nucleus_sample(logits, top_p=0.90, temperature=1.0):
    logits = logits / max(1e-4, temperature)
    probs = F.softmax(logits, dim=-1)
    sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
    cum_p = torch.cumsum(sorted_p, dim=-1)
    mask = cum_p - sorted_p > top_p
    sorted_p[mask] = 0.0
    sorted_p = sorted_p / sorted_p.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    sampled = torch.multinomial(sorted_p, 1)
    return sorted_idx.gather(-1, sampled).squeeze(-1)


@torch.no_grad()
def evaluate_trajgpt_geolife(model, sp, centroids_m, centroids_norm, num_vocab, device, gen_eval=True, seed=777):
    model.eval()
    N = sp["reg"].size(0)
    tot_nll = tot_trav_mae = tot_stay_mae = 0.0
    s1 = s5 = tot_tok = 0

    for s in range(0, N, 256):
        e = min(N, s + 256)
        reg = sp["reg"][s:e]
        xy = sp["xy"][s:e]
        lt = sp["log_trav"][s:e]
        ls = sp["log_stay"][s:e]
        hd = sp["hod"][s:e]
        vm = sp["vm"][s:e]

        in_r, tg_r = reg[:, :-1], reg[:, 1:]
        in_xy, in_lt, in_ls, in_hd, in_v, tg_v = xy[:, :-1], lt[:, :-1], ls[:, :-1], hd[:, :-1], vm[:, :-1], vm[:, 1:]
        tg_lt, tg_ls = lt[:, 1:], ls[:, 1:]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            r_logits, p_lt, p_ls = model(in_r, in_xy, in_lt, in_ls, in_hd, in_v, tgt_reg=tg_r)
        r_logits = r_logits.float()
        r_logits[:, :, 0:2] = -1e9
        m = (tg_v == 1) & (tg_r >= 2)
        if not m.any():
            continue
        lm = r_logits[m]
        tr = tg_r[m]
        tot_nll += float(F.cross_entropy(lm, tr, reduction="sum").item())
        ts = lm.gather(1, tr.unsqueeze(1))
        ranks = (lm > ts).sum(dim=-1) + 1
        s1 += int((ranks <= 1).sum().item())
        s5 += int((ranks <= 5).sum().item())
        tot_trav_mae += float((p_lt.float()[m] - tg_lt[m]).abs().sum().item())
        tot_stay_mae += float((p_ls.float()[m] - tg_ls[m]).abs().sum().item())
        tot_tok += int(m.sum().item())

    out = {
        "nll": round(tot_nll / max(1, tot_tok), 4),
        "ppl": round(math.exp(min(20.0, tot_nll / max(1, tot_tok))), 2),
        "acc@1": round(s1 / max(1, tot_tok), 4),
        "acc@5": round(s5 / max(1, tot_tok), 4),
        "trav_log_mae": round(tot_trav_mae / max(1, tot_tok), 4),
        "stay_log_mae": round(tot_stay_mae / max(1, tot_tok), 4),
    }
    if not gen_eval:
        return out

    # Generative Distribution Evaluation (seed 8 visits -> generate 24 visits on 500 test seqs)
    set_seed(seed)
    valid_idx = torch.where(sp["vm"].sum(dim=1) >= 32)[0]
    M = min(500, len(valid_idx))
    idx = valid_idx[:M]
    pref_len, gen_steps = 8, 24
    tot_len = pref_len + gen_steps

    g_reg = sp["reg"][idx, :tot_len].clone()
    g_xy = sp["xy"][idx, :tot_len].clone()
    g_lt = sp["log_trav"][idx, :tot_len].clone()
    g_ls = sp["log_stay"][idx, :tot_len].clone()
    g_hd = sp["hod"][idx, :tot_len].clone()
    g_vm = torch.ones((M, tot_len), dtype=torch.long, device=device)

    for step in range(pref_len, tot_len):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            r_logits, h = model(g_reg[:, :step], g_xy[:, :step], g_lt[:, :step], g_ls[:, :step], g_hd[:, :step], g_vm[:, :step])
        last_logits = r_logits[:, -1, :].float()
        last_logits[:, 0:2] = -1e9
        nxt_r = nucleus_sample(last_logits, top_p=0.90, temperature=1.0)
        cat = torch.cat([h[:, -1, :].float(), model.reg_emb(nxt_r).float()], dim=-1)
        p_lt = F.softplus(model.trav_head(cat).squeeze(-1)).clamp(0.0, 8.5)
        p_ls = F.softplus(model.stay_head(cat).squeeze(-1)).clamp(0.0, 8.5)

        dt_min = torch.expm1(p_lt) + torch.expm1(g_ls[:, step - 1])
        nxt_hd = (g_hd[:, step - 1] + (dt_min / 1440.0) * 2.0 * math.pi) % (2.0 * math.pi)

        g_reg[:, step] = nxt_r
        g_xy[:, step] = centroids_norm[nxt_r]
        g_lt[:, step] = p_lt
        g_ls[:, step] = p_ls
        g_hd[:, step] = nxt_hd

    # Compare generated continuations [pref_len:tot_len] vs real test continuations [pref_len:tot_len]
    real_r = sp["reg"][idx, pref_len:tot_len].cpu().numpy()
    gen_r = g_reg[:, pref_len:tot_len].cpu().numpy()
    real_ls = sp["log_stay"][idx, pref_len:tot_len].cpu().numpy()
    gen_ls = g_ls[:, pref_len:tot_len].cpu().numpy()
    cm_np = centroids_m.cpu().numpy()

    # 1. Location JSD
    r_loc_cnt = np.bincount(real_r.ravel(), minlength=num_vocab)[2:]
    g_loc_cnt = np.bincount(gen_r.ravel(), minlength=num_vocab)[2:]
    loc_jsd = jsd_from_hist(r_loc_cnt, g_loc_cnt)

    # 2. Step Distance JSD (in meters, 30 log-spaced bins from 1m to 50km)
    def step_dists(r_arr):
        pts = cm_np[r_arr]  # (M, T, 2)
        d = np.linalg.norm(pts[:, 1:] - pts[:, :-1], axis=-1).ravel()
        return np.log1p(d)
    d_bins = np.linspace(0.0, np.log1p(50000.0), 31)
    dist_jsd = jsd_from_hist(np.histogram(step_dists(real_r), bins=d_bins)[0],
                             np.histogram(step_dists(gen_r), bins=d_bins)[0])

    # 3. Radius of Gyration JSD
    def rog(r_arr):
        pts = cm_np[r_arr]  # (M, T, 2)
        mean_p = pts.mean(axis=1, keepdims=True)
        rg = np.sqrt(((pts - mean_p) ** 2).sum(axis=-1).mean(axis=-1))
        return np.log1p(rg)
    rg_bins = np.linspace(0.0, np.log1p(50000.0), 26)
    rad_jsd = jsd_from_hist(np.histogram(rog(real_r), bins=rg_bins)[0],
                            np.histogram(rog(gen_r), bins=rg_bins)[0])

    # 4. Stay Duration JSD
    dur_bins = np.linspace(0.0, 8.5, 26)
    dur_jsd = jsd_from_hist(np.histogram(real_ls.ravel(), bins=dur_bins)[0],
                            np.histogram(gen_ls.ravel(), bins=dur_bins)[0])

    out["loc_jsd"] = round(loc_jsd, 5)
    out["dist_jsd"] = round(dist_jsd, 5)
    out["rad_jsd"] = round(rad_jsd, 5)
    out["dur_jsd"] = round(dur_jsd, 5)
    out["mean_jsd"] = round((loc_jsd + dist_jsd + rad_jsd + dur_jsd) / 4.0, 5)
    return out


def train_trajgpt(model, tr_sp, va_sp, centroids_m, centroids_norm, num_vocab, device,
                  max_epochs=100, batch_size=64, lr=1e-3, patience=12, eval_every=2, tag=""):
    t0 = time.time()
    N = tr_sp["reg"].size(0)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3, min_lr=1e-5)

    best_nll = 1e9
    best_ep = 0
    best_state = copy.deepcopy(model.state_dict())
    bad = 0
    max_bad = max(4, math.ceil(patience / eval_every))

    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(N, device=device)
        for s in range(0, N, batch_size):
            idx = perm[s : s + batch_size]
            reg = tr_sp["reg"][idx]
            xy = tr_sp["xy"][idx]
            lt = tr_sp["log_trav"][idx]
            ls = tr_sp["log_stay"][idx]
            hd = tr_sp["hod"][idx]
            vm = tr_sp["vm"][idx]
            w = tr_sp["w"][idx]

            in_r, tg_r = reg[:, :-1], reg[:, 1:]
            in_xy, in_lt, in_ls, in_hd, in_v, tg_v = xy[:, :-1], lt[:, :-1], ls[:, :-1], hd[:, :-1], vm[:, :-1], vm[:, 1:]
            tg_lt, tg_ls = lt[:, 1:], ls[:, 1:]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                r_logits, p_lt, p_ls = model(in_r, in_xy, in_lt, in_ls, in_hd, in_v, tgt_reg=tg_r)
                ce = F.cross_entropy(r_logits.float().view(-1, num_vocab), tg_r.reshape(-1), ignore_index=0, reduction="none").view_as(tg_r)
                l_trv = F.smooth_l1_loss(p_lt.float(), tg_lt, reduction="none")
                l_sty = F.smooth_l1_loss(p_ls.float(), tg_ls, reduction="none")
                w_m = ((tg_v == 1) & (tg_r >= 2)).float() * w.unsqueeze(1)
                loss = ((ce + 0.3 * l_trv + 0.3 * l_sty) * w_m).sum() / w_m.sum().clamp(min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if ep == 1 or ep % eval_every == 0 or ep == max_epochs:
            vr = evaluate_trajgpt_geolife(model, va_sp, centroids_m, centroids_norm, num_vocab, device, gen_eval=False)
            vn = vr["nll"]
            sched.step(vn)
            if vn < best_nll - 1e-4:
                best_nll = vn
                best_ep = ep
                best_state = copy.deepcopy(model.state_dict())
                bad = 0
            else:
                bad += 1
            if bad >= max_bad:
                break

    model.load_state_dict(best_state)
    return model, {"best_ep": best_ep, "best_val_nll": round(best_nll, 4), "train_sec": round(time.time() - t0, 1)}


@torch.no_grad()
def generate_trajgpt_rsi(model, pool, centroids_m, centroids_norm, device,
                         fidelity_control=True, max_alpha=0.35, w_syn=0.5,
                         v_max_kmh=120.0, tau=20, seed=100):
    """Distribution-Preserving Physics-Aware ST-RSI for Trajectory Generation."""
    set_seed(seed)
    model.eval()
    N, L = pool["reg"].shape
    target_n = int(round(N * max_alpha))

    # Sample candidate seeds (2x trials)
    n_trials = min(N * 2, target_n * 3)
    idx = torch.randint(0, N, (n_trials,), device=device)

    g_reg = pool["reg"][idx].clone()
    g_xy = pool["xy"][idx].clone()
    g_lt = pool["log_trav"][idx].clone()
    g_ls = pool["log_stay"][idx].clone()
    g_hd = pool["hod"][idx].clone()
    g_vm = pool["vm"][idx].clone()

    # Keep first half of each trajectory as prefix, autoregressively regenerate second half
    lens = g_vm.sum(dim=1)
    pref_len = 24
    gen_end = min(L, 48)
    valid_mask = (lens >= gen_end)
    if valid_mask.sum() < 10:
        pref_len = 16
        gen_end = min(L, 32)
        valid_mask = (lens >= gen_end)

    g_reg = g_reg[valid_mask]
    g_xy = g_xy[valid_mask]
    g_lt = g_lt[valid_mask]
    g_ls = g_ls[valid_mask]
    g_hd = g_hd[valid_mask]
    g_vm = g_vm[valid_mask]
    real_suffix = g_reg[:, pref_len:gen_end].clone()

    M = g_reg.size(0)
    passed = torch.ones(M, dtype=torch.bool, device=device)
    consec_same = torch.zeros(M, dtype=torch.long, device=device)
    any_future_hit = torch.zeros(M, dtype=torch.bool, device=device)

    for step in range(pref_len, gen_end):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            r_logits, h = model(g_reg[:, :step], g_xy[:, :step], g_lt[:, :step], g_ls[:, :step], g_hd[:, :step], g_vm[:, :step])
        last_logits = r_logits[:, -1, :].float()
        last_logits[:, 0:2] = -1e9
        nxt_r = nucleus_sample(last_logits, top_p=0.90, temperature=1.0)
        cat = torch.cat([h[:, -1, :].float(), model.reg_emb(nxt_r).float()], dim=-1)
        p_lt = F.softplus(model.trav_head(cat).squeeze(-1)).clamp(0.0, 8.5)
        p_ls = F.softplus(model.stay_head(cat).squeeze(-1)).clamp(0.0, 8.5)

        if fidelity_control:
            # 1. Kinematic Speed Guardrail: dist_m / travel_time_s <= v_max
            prev_c = centroids_m[g_reg[:, step - 1]]
            curr_c = centroids_m[nxt_r]
            dist_m = torch.norm(curr_c - prev_c, dim=-1)
            trav_h = (torch.expm1(p_lt).clamp(min=0.5) / 60.0)  # hours (at least 30s)
            speed_kmh = (dist_m / 1000.0) / trav_h
            # Reject impossible spatial teleports (>120 km/h AND >5km jump)
            bad_speed = (speed_kmh > v_max_kmh) & (dist_m > 5000.0)
            passed &= (~bad_speed)

            # 2. Degenerate self-loop guardrail (>6 identical regions in a row)
            same = (nxt_r == g_reg[:, step - 1])
            consec_same = torch.where(same, consec_same + 1, torch.zeros_like(consec_same))
            passed &= (consec_same <= 6)

            # 3. Loose manifold anchor check (at least one true future region in top-tau at some step)
            topk_ids = torch.topk(last_logits, k=tau, dim=-1).indices  # (M, tau)
            hit = (topk_ids.unsqueeze(2) == real_suffix.unsqueeze(1)).any(dim=2).any(dim=1)
            any_future_hit |= hit

        dt_min = torch.expm1(p_lt) + torch.expm1(g_ls[:, step - 1])
        nxt_hd = (g_hd[:, step - 1] + (dt_min / 1440.0) * 2.0 * math.pi) % (2.0 * math.pi)

        g_reg[:, step] = nxt_r
        g_xy[:, step] = centroids_norm[nxt_r]
        g_lt[:, step] = p_lt
        g_ls[:, step] = p_ls
        g_hd[:, step] = nxt_hd

    if fidelity_control:
        passed &= any_future_hit
        keep_idx = torch.where(passed)[0]
    else:
        keep_idx = torch.arange(M, device=device)

    # Uniform post-fidelity sampling (eliminates center-bias!)
    if len(keep_idx) > target_n:
        perm = torch.randperm(len(keep_idx), device=device)[:target_n]
        keep_idx = keep_idx[perm]

    new_pool = {
        "reg": torch.cat([pool["reg"], g_reg[keep_idx]]),
        "xy": torch.cat([pool["xy"], g_xy[keep_idx]]),
        "log_trav": torch.cat([pool["log_trav"], g_lt[keep_idx]]),
        "log_stay": torch.cat([pool["log_stay"], g_ls[keep_idx]]),
        "hod": torch.cat([pool["hod"], g_hd[keep_idx]]),
        "vm": torch.cat([pool["vm"], g_vm[keep_idx]]),
        "w": torch.cat([pool["w"], torch.full((len(keep_idx),), w_syn, device=device)]),
    }
    return new_pool, {"raw_trials": int(M), "passed": int(passed.sum().item()), "kept": int(len(keep_idx))}


def main():
    t0 = time.time()
    device = torch.device(f"cuda:{GPU}")
    splits, num_vocab, c_m, c_norm = build_geolife_tensors(f"{DATA_DIR}/geolife_trajgpt", win_len=64, stride=16, device=device)

    set_seed(42)
    bm = TrajGPTVisit(num_vocab, max_len=64).to(device)
    bm, b_tr = train_trajgpt(bm, splits["train"], splits["val"], c_m, c_norm, num_vocab, device, tag="Base")
    b_te = evaluate_trajgpt_geolife(bm, splits["test"], c_m, c_norm, num_vocab, device, gen_eval=True, seed=777)
    print(f"[TrajGPT-GeoLife Base] NLL={b_te['nll']} A1={b_te['acc@1']} | LocJSD={b_te['loc_jsd']} DistJSD={b_te['dist_jsd']} RadJSD={b_te['rad_jsd']} DurJSD={b_te['dur_jsd']} MeanJSD={b_te['mean_jsd']}", flush=True)

    out = {
        "dataset": "geolife_trajgpt",
        "vocab": num_vocab,
        "st_rsi": [{"iter": 0, "n": int(len(splits["train"]["reg"])), "train": b_tr, "test": b_te}],
        "no_fidelity": [{"iter": 0, "n": int(len(splits["train"]["reg"])), "train": b_tr, "test": b_te}],
    }

    for arm, use_f in [("st_rsi", True), ("no_fidelity", False)]:
        cm = copy.deepcopy(bm)
        pool = {k: v.clone() for k, v in splits["train"].items()}
        for it in range(1, 7):
            pool, gstat = generate_trajgpt_rsi(
                cm, pool, c_m, c_norm, device,
                fidelity_control=use_f, max_alpha=0.35, w_syn=0.5,
                v_max_kmh=120.0, tau=20, seed=42 + it * 100 + (0 if use_f else 50)
            )
            set_seed(42 + it)
            nm = TrajGPTVisit(num_vocab, max_len=64).to(device)
            nm, tr_i = train_trajgpt(nm, pool, splits["val"], c_m, c_norm, num_vocab, device, tag=f"{arm}-It{it}")
            te_i = evaluate_trajgpt_geolife(nm, splits["test"], c_m, c_norm, num_vocab, device, gen_eval=True, seed=777)
            out[arm].append({"iter": it, "n": int(len(pool["reg"])), "gen": gstat, "train": tr_i, "test": te_i})
            cm = nm
            print(
                f"[TrajGPT-GeoLife {arm:11s} It{it}] N={len(pool['reg']):4d} | NLL={te_i['nll']:.4f} A1={te_i['acc@1']:.4f} | "
                f"Loc={te_i['loc_jsd']:.5f} Dist={te_i['dist_jsd']:.5f} Rad={te_i['rad_jsd']:.5f} Dur={te_i['dur_jsd']:.5f} MeanJSD={te_i['mean_jsd']:.5f}",
                flush=True,
            )

    out["elapsed_sec"] = round(time.time() - t0, 1)
    out_path = f"{ROOT_DIR}/outputs/paper_suite/trajgpt_geolife_6iter_s42.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump(out, open(out_path, "w"), indent=2)
    print(f"Done in {out['elapsed_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
