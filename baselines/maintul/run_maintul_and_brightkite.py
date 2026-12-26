import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repo root
from retraj_paths import ROOT_DIR, DATA_DIR, RAW_DIR, GPU
import copy
import datetime
import json
import math
import os
import pickle
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from run_s2tul_rsi import S2TUL, evaluate_s2tul, generate_s2tul_rsi, load_tul_tensors, run_city as run_s2tul_city, set_seed


def prep_brightkite():
    out_pkl = f"{DATA_DIR}/brightkite_sparse.pkl"
    if os.path.exists(out_pkl):
        return out_pkl
    print("Preparing Brightkite sparse pkl (strict per-user 70/10/20 temporal split)...", flush=True)
    raw_path = f"{RAW_DIR}/brightkite/Checkins_Unknown.txt"
    user_recs = defaultdict(list)
    poi_coords_raw = {}
    with open(raw_path) as f:
        for idx, line in enumerate(f):
            if idx >= 1500000:
                break
            parts = line.strip().split("\t")
            if len(parts) < 5:
                continue
            try:
                uid, ts_str, lat, lon, pid = parts[0], parts[1], float(parts[2]), float(parts[3]), parts[4]
                if not (-90 <= lat <= 90 and -180 <= lon <= 180) or (abs(lat) < 1e-6 and abs(lon) < 1e-6):
                    continue
                dt = datetime.datetime.strptime(ts_str, "%Y-%m-%dT%H:%M:%SZ")
                ts = int(dt.timestamp())
                tslot = dt.hour * 2 + (1 if dt.minute >= 30 else 0)
            except Exception:
                continue
            user_recs[uid].append((pid, tslot, ts))
            if pid not in poi_coords_raw:
                poi_coords_raw[pid] = (lat, lon)

    poi_cnt = Counter(r[0] for recs in user_recs.values() for r in recs)
    valid_pois = {p for p, c in poi_cnt.items() if c >= 15}
    poi2id = {p: i + 1 for i, p in enumerate(sorted(valid_pois))}

    users_dict = {}
    uid_new = 0
    for uid, recs in user_recs.items():
        recs = [r for r in recs if r[0] in poi2id]
        if len(recs) < 15 or len(recs) > 250:
            continue
        recs.sort(key=lambda x: x[2])
        sessions, cur = [], [recs[0]]
        for r in recs[1:]:
            if r[2] - cur[-1][2] > 72 * 3600:
                if len(cur) >= 2:
                    sessions.append([(poi2id[x[0]], x[1], x[2]) for x in cur])
                cur = [r]
            else:
                cur.append(r)
        if len(cur) >= 2:
            sessions.append([(poi2id[x[0]], x[1], x[2]) for x in cur])
        if len(sessions) < 5:
            continue
        n = len(sessions)
        n_tr = max(3, int(n * 0.7))
        n_va = max(1, int(n * 0.1))
        if n_tr + n_va >= n:
            n_tr = n - 2
            n_va = 1
        users_dict[uid_new] = {"train": sessions[:n_tr], "val": sessions[n_tr : n_tr + n_va], "test": sessions[n_tr + n_va :]}
        uid_new += 1
        if uid_new >= 1500:
            break

    poi_coords = {poi2id[p]: poi_coords_raw[p] for p in poi2id}
    data = {"users": users_dict, "num_users": uid_new, "num_locs": len(poi2id) + 1, "num_times": 48, "poi_coords": poi_coords}
    pickle.dump(data, open(out_pkl, "wb"))
    print(f"Saved {out_pkl}: users={uid_new}, locs={len(poi2id)}", flush=True)
    return out_pkl


class MainTUL(nn.Module):
    """IJCAI 2022 Dual-Branch (BiGRU Local + Time-Aware Transformer Global) Mutual Distillation for TUL."""
    def __init__(self, num_locs: int, num_users: int, max_len: int = 64, d_model: int = 256, nhead: int = 8, dropout: float = 0.2):
        super().__init__()
        self.num_locs = num_locs + 1
        self.mask_id = num_locs
        self.num_users = num_users
        self.loc_emb = nn.Embedding(self.num_locs, d_model, padding_idx=0)
        self.time_emb = nn.Embedding(50, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.coord_proj = nn.Linear(2, d_model)
        self.emb_norm = nn.LayerNorm(d_model)
        self.emb_drop = nn.Dropout(dropout)

        # Branch 1: BiGRU (local short-trajectory transitions)
        self.rnn = nn.GRU(d_model, d_model // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
        self.rnn_head = nn.Linear(d_model, num_users)

        # Branch 2: Time-Aware Transformer (global long-range context)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2, dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.trans = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.attn_pool = nn.Linear(d_model, 1)
        self.trans_head = nn.Linear(d_model, num_users)
        self.mlm_head = nn.Linear(d_model, self.num_locs)

    def forward(self, locs, times, coords_norm, vm, return_branches=False):
        B, L = locs.shape
        pos = torch.arange(L, device=locs.device).unsqueeze(0)
        h = self.emb_drop(self.emb_norm(self.loc_emb(locs) + self.time_emb(times.clamp(0, 48)) + self.pos_emb(pos) + self.coord_proj(coords_norm)))
        pad_mask = (vm == 0)

        r_out, _ = self.rnn(h)
        mf = vm.unsqueeze(-1).float()
        r_pool = (r_out * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)
        r_logits = self.rnn_head(r_pool)

        t_out = self.trans(h, src_key_padding_mask=pad_mask)
        aw = F.softmax(self.attn_pool(t_out).squeeze(-1).masked_fill(pad_mask, -1e4), dim=-1).unsqueeze(-1)
        t_pool = (t_out * aw).sum(dim=1)
        t_logits = self.trans_head(t_pool)

        fused_logits = 0.5 * (r_logits + t_logits)
        mlm_logits = self.mlm_head(t_out)
        if return_branches:
            return fused_logits, r_logits, t_logits, mlm_logits
        return fused_logits, mlm_logits


def train_maintul(model, tr_dict, va_dict, c_norm, device, max_epochs=100, batch_size=256, lr=1e-3, patience=12, eval_every=2, tag=""):
    t0 = time.time()
    N = tr_dict["uids"].size(0)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3, min_lr=1e-5)
    best_sc, best_ep, best_st, bad = -1.0, 0, copy.deepcopy(model.state_dict()), 0
    max_bad = max(4, math.ceil(patience / eval_every))

    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(N, device=device)
        for st in range(0, N, batch_size):
            idx = perm[st : st + batch_size]
            lo, ti, vm, ui, wi = tr_dict["locs"][idx], tr_dict["times"][idx], tr_dict["vm"][idx], tr_dict["uids"][idx], tr_dict["w"][idx]
            B, L = lo.shape
            m = (torch.rand((B, L), device=device) < 0.25) & (vm == 1)
            in_lo = torch.where(m, torch.full_like(lo, model.mask_id), lo)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, r_lg, t_lg, mlm_lg = model(in_lo, ti, c_norm[in_lo], vm, return_branches=True)
                r_lg, t_lg = r_lg.float(), t_lg.float()
                ce_r = (F.cross_entropy(r_lg, ui, reduction="none") * wi).sum() / wi.sum().clamp(min=1.0)
                ce_t = (F.cross_entropy(t_lg, ui, reduction="none") * wi).sum() / wi.sum().clamp(min=1.0)
                # Mutual KL distillation between RNN and Transformer branches
                kl_rt = F.kl_div(F.log_softmax(r_lg, dim=-1), F.softmax(t_lg.detach(), dim=-1), reduction="batchmean")
                kl_tr = F.kl_div(F.log_softmax(t_lg, dim=-1), F.softmax(r_lg.detach(), dim=-1), reduction="batchmean")
                if m.any():
                    mlm_tok = F.cross_entropy(mlm_lg.float().view(-1, model.num_locs), lo.view(-1), ignore_index=0, reduction="none").view(B, L)
                    wm = m.float() * wi.unsqueeze(1)
                    mlm_loss = (mlm_tok * wm).sum() / wm.sum().clamp(min=1.0)
                else:
                    mlm_loss = 0.0
                loss = 0.5 * (ce_r + ce_t) + 0.2 * (kl_rt + kl_tr) + 0.3 * mlm_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if ep == 1 or ep % eval_every == 0 or ep == max_epochs:
            vr = evaluate_s2tul(model, va_dict, c_norm)
            sc = vr["acc@5"] + 0.5 * vr["acc@1"]
            sched.step(sc)
            if sc > best_sc + 1e-5:
                best_sc, best_ep, best_st, bad = sc, ep, copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
            if ep == 1 or ep % 20 == 0:
                print(f"  [{tag}] Ep {ep:03d} | val acc@1={vr['acc@1']:.4f} acc@5={vr['acc@5']:.4f} f1={vr['macro_f1']:.4f}", flush=True)
            if bad >= max_bad:
                print(f"  [{tag}] Early stop ep {ep} (best={best_ep}, {time.time()-t0:.1f}s)", flush=True)
                break
    model.load_state_dict(best_st)
    return model, {"best_epoch": best_ep, "stopped_epoch": ep, "train_sec": round(time.time() - t0, 1)}


def run_maintul_city(city: str, pkl_path: str, gpu: int, seed: int):
    device = torch.device(f"cuda:{gpu}")
    splits, num_locs, num_users, c_norm = load_tul_tensors(pkl_path, max_len=64, device=device)
    tau = max(5, min(50, int(0.005 * num_locs)))
    print(f"\n=== MainTUL (IJCAI 2022) | {city.upper()} | locs={num_locs} users={num_users} tau={tau} ===", flush=True)

    set_seed(seed)
    bm = MainTUL(num_locs, num_users).to(device)
    bm, bi = train_maintul(bm, splits["train"], splits["val"], c_norm, device, tag=f"MainTUL-{city}-Base")
    br = evaluate_s2tul(bm, splits["test"], c_norm)
    print(f"[MainTUL-{city} BASE] TEST: {br}", flush=True)

    comb_r, r_st = generate_s2tul_rsi(bm, splits["train"], c_norm, device, fidelity_control=True, tau=tau, top_k=5, max_alpha=0.5, w_syn=0.5, seed=seed + 100)
    print(f"[MainTUL-{city} ST-RSI Gen] {r_st}", flush=True)
    set_seed(seed)
    rm = MainTUL(num_locs, num_users).to(device)
    rm, ri = train_maintul(rm, comb_r, splits["val"], c_norm, device, tag=f"MainTUL-{city}-STRSI")
    rr = evaluate_s2tul(rm, splits["test"], c_norm)
    print(f"[MainTUL-{city} ST-RSI] TEST: {rr}", flush=True)

    comb_n, n_st = generate_s2tul_rsi(bm, splits["train"], c_norm, device, fidelity_control=False, top_k=5, max_alpha=r_st["alpha"], w_syn=0.5, seed=seed + 200)
    set_seed(seed)
    nm = MainTUL(num_locs, num_users).to(device)
    nm, ni = train_maintul(nm, comb_n, splits["val"], c_norm, device, tag=f"MainTUL-{city}-NoFid")
    nr = evaluate_s2tul(nm, splits["test"], c_norm)
    print(f"[MainTUL-{city} NoFid] TEST: {nr}", flush=True)

    out = {"model": "MainTUL", "city": city, "tau": tau, "base": {"train": bi, "test": br}, "st_rsi_retrain": {"train": ri, "test": rr, "gen": r_st}, "no_fidelity_retrain": {"train": ni, "test": nr, "gen": n_st}}
    json.dump(out, open(f"{ROOT_DIR}/outputs/maintul/maintul_{city}_s{seed}.json", "w"), indent=2)


if __name__ == "__main__":
    bk_pkl = prep_brightkite()
    # 1. S2TUL on Brightkite (completes S2TUL 3-dataset coverage!)
    run_s2tul_city("brightkite", bk_pkl, gpu=GPU, seed=42)
    # 2. MainTUL on Sydney, NYC, Brightkite!
    run_maintul_city("sydney", f"{DATA_DIR}/sydney.pkl", gpu=GPU, seed=42)
    run_maintul_city("nyc", f"{DATA_DIR}/nyc.pkl", gpu=GPU, seed=42)
    run_maintul_city("brightkite", bk_pkl, gpu=GPU, seed=42)
