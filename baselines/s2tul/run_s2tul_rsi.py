import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repo root
from retraj_paths import ROOT_DIR, DATA_DIR, GPU
import argparse
import copy
import json
import math
import os
import pickle
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class S2TUL(nn.Module):
    """WSDM 2023 Trajectory-User Linkage Transformer with Auxiliary Masked-POI Reconstruction."""
    def __init__(self, num_locs: int, num_users: int, num_times: int = 48, max_len: int = 64, d_model: int = 256, nhead: int = 8, num_layers: int = 3, dropout: float = 0.2):
        super().__init__()
        self.num_locs = num_locs + 1  # +1 for MASK token at index num_locs
        self.mask_id = num_locs
        self.num_users = num_users
        self.loc_emb = nn.Embedding(self.num_locs, d_model, padding_idx=0)
        self.time_emb = nn.Embedding(num_times + 2, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.coord_proj = nn.Linear(2, d_model)
        self.emb_norm = nn.LayerNorm(d_model)
        self.emb_drop = nn.Dropout(dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.attn_pool = nn.Linear(d_model, 1)
        self.user_head = nn.Linear(d_model, num_users)
        self.mlm_head = nn.Linear(d_model, self.num_locs)

    def forward(self, locs: torch.Tensor, times: torch.Tensor, coords_norm: torch.Tensor, valid_mask: torch.Tensor):
        B, L = locs.shape
        pos = torch.arange(L, device=locs.device).unsqueeze(0)
        h = self.loc_emb(locs) + self.time_emb(times.clamp(0, 48)) + self.pos_emb(pos) + self.coord_proj(coords_norm)
        h = self.emb_drop(self.emb_norm(h))
        pad_mask = (valid_mask == 0)
        h = self.encoder(h, src_key_padding_mask=pad_mask)
        mlm_logits = self.mlm_head(h)

        aw = self.attn_pool(h).squeeze(-1).masked_fill(pad_mask, -1e4)
        aw = F.softmax(aw, dim=-1).unsqueeze(-1)
        pooled = (h * aw).sum(dim=1)
        user_logits = self.user_head(pooled)
        return user_logits, mlm_logits


def load_tul_tensors(pkl_path: str, max_len: int, device: torch.device):
    d = pickle.load(open(pkl_path, "rb"))
    num_locs = d["num_locs"]
    num_users = d["num_users"]
    poi_coords = d["poi_coords"]

    coords_arr = np.zeros((num_locs + 1, 2), dtype=np.float32)
    if isinstance(poi_coords, dict):
        for k, v in poi_coords.items():
            if 0 <= int(k) < num_locs:
                coords_arr[int(k), 0], coords_arr[int(k), 1] = float(v[0]), float(v[1])
    else:
        arr = np.asarray(poi_coords, dtype=np.float32)
        coords_arr[: len(arr)] = arr[:, :2]
    valid_c = coords_arr[1:num_locs]
    c_mean, c_std = valid_c.mean(axis=0, keepdims=True), valid_c.std(axis=0, keepdims=True) + 1e-6
    coords_norm_table = (coords_arr - c_mean) / c_std
    coords_norm_table[0] = 0.0
    coords_norm_table[num_locs] = 0.0

    splits = {}
    for sp in ["train", "val", "test"]:
        locs_l, times_l, vm_l, uids_l = [], [], [], []
        for uid, udict in d["users"].items():
            for sess in udict[sp]:
                if len(sess) < 2:
                    continue
                sess = sess[-max_len:]
                L = len(sess)
                pad_n = max_len - L
                locs_l.append([x[0] for x in sess] + [0] * pad_n)
                times_l.append([x[1] for x in sess] + [0] * pad_n)
                vm_l.append([1] * L + [0] * pad_n)
                uids_l.append(int(uid))
        splits[sp] = {
            "locs": torch.tensor(locs_l, dtype=torch.long, device=device),
            "times": torch.tensor(times_l, dtype=torch.long, device=device),
            "vm": torch.tensor(vm_l, dtype=torch.long, device=device),
            "uids": torch.tensor(uids_l, dtype=torch.long, device=device),
            "w": torch.ones(len(uids_l), dtype=torch.float32, device=device),
        }
    return splits, num_locs, num_users, torch.tensor(coords_norm_table, dtype=torch.float32, device=device)


@torch.no_grad()
def evaluate_s2tul(model, sp_dict, c_norm, batch_size=512):
    model.eval()
    N = sp_dict["uids"].size(0)
    s1 = s5 = smrr = 0.0
    preds_all, tgts_all = [], []
    for start in range(0, N, batch_size):
        end = min(N, start + batch_size)
        lo, ti, vm, ui = sp_dict["locs"][start:end], sp_dict["times"][start:end], sp_dict["vm"][start:end], sp_dict["uids"][start:end]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            u_logits, _ = model(lo, ti, c_norm[lo], vm)
        u_logits = u_logits.float()
        ts = u_logits.gather(1, ui.unsqueeze(1))
        ranks = (u_logits > ts).sum(dim=-1) + 1
        s1 += float((ranks <= 1).sum().item())
        s5 += float((ranks <= 5).sum().item())
        smrr += float((1.0 / ranks.double()).sum().item())
        preds_all.append(u_logits.argmax(dim=-1).cpu().numpy())
        tgts_all.append(ui.cpu().numpy())

    # Macro-F1 over active test classes
    yp = np.concatenate(preds_all)
    yt = np.concatenate(tgts_all)
    classes = np.unique(yt)
    f1s = []
    for c in classes:
        tp = np.sum((yp == c) & (yt == c))
        fp = np.sum((yp == c) & (yt != c))
        fn = np.sum((yp != c) & (yt == c))
        denom = 2 * tp + fp + fn
        f1s.append(2 * tp / denom if denom > 0 else 0.0)
    return {
        "acc@1": round(s1 / max(1, N), 4),
        "acc@5": round(s5 / max(1, N), 4),
        "mrr": round(smrr / max(1, N), 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "n": int(N),
    }


def train_s2tul(model, tr_dict, va_dict, c_norm, device, max_epochs=100, batch_size=256, lr=1e-3, patience=12, eval_every=2, tag=""):
    t0 = time.time()
    N = tr_dict["uids"].size(0)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3, min_lr=1e-5)

    best_score = -1.0
    best_ep = 0
    best_state = copy.deepcopy(model.state_dict())
    bad = 0
    max_bad = max(4, math.ceil(patience / eval_every))

    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(N, device=device)
        for start in range(0, N, batch_size):
            idx = perm[start : start + batch_size]
            lo, ti, vm, ui, wi = tr_dict["locs"][idx], tr_dict["times"][idx], tr_dict["vm"][idx], tr_dict["uids"][idx], tr_dict["w"][idx]
            B, L = lo.shape
            m = (torch.rand((B, L), device=device) < 0.25) & (vm == 1)
            in_lo = torch.where(m, torch.full_like(lo, model.mask_id), lo)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                u_logits, mlm_logits = model(in_lo, ti, c_norm[in_lo], vm)
                u_loss = (F.cross_entropy(u_logits.float(), ui, reduction="none") * wi).sum() / wi.sum().clamp(min=1.0)
                if m.any():
                    mlm_tok = F.cross_entropy(mlm_logits.float().view(-1, model.num_locs), lo.view(-1), ignore_index=0, reduction="none").view(B, L)
                    wm = m.float() * wi.unsqueeze(1)
                    mlm_loss = (mlm_tok * wm).sum() / wm.sum().clamp(min=1.0)
                else:
                    mlm_loss = 0.0
                loss = u_loss + 0.3 * mlm_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if ep == 1 or ep % eval_every == 0 or ep == max_epochs:
            vr = evaluate_s2tul(model, va_dict, c_norm)
            score = vr["acc@5"] + 0.5 * vr["acc@1"]
            sched.step(score)
            if score > best_score + 1e-5:
                best_score = score
                best_ep = ep
                best_state = copy.deepcopy(model.state_dict())
                bad = 0
            else:
                bad += 1
            if ep == 1 or ep % 20 == 0:
                print(f"  [{tag}] Ep {ep:03d} | val acc@1={vr['acc@1']:.4f} acc@5={vr['acc@5']:.4f} f1={vr['macro_f1']:.4f}", flush=True)
            if bad >= max_bad:
                print(f"  [{tag}] Early stop ep {ep} (best={best_ep}, {time.time()-t0:.1f}s)", flush=True)
                break

    model.load_state_dict(best_state)
    return model, {"best_epoch": best_ep, "stopped_epoch": ep, "train_sec": round(time.time() - t0, 1)}


@torch.no_grad()
def generate_s2tul_rsi(model, tr_dict, c_norm, device, fidelity_control=True, tau=20, top_k=5, max_alpha=0.5, w_syn=0.5, seed=42):
    """Bidirectional Re-Mask + User-Identity Self-Consistency Fidelity for S2TUL."""
    set_seed(seed)
    model.eval()
    N, L = tr_dict["locs"].shape
    max_count = int(round(N * max_alpha))

    syn_lo, syn_ti, syn_vm, syn_ui, scores = [], [], [], [], []
    for _ in range(3):
        for start in range(0, N, 512):
            end = min(N, start + 512)
            lo, ti, vm, ui = tr_dict["locs"][start:end], tr_dict["times"][start:end], tr_dict["vm"][start:end], tr_dict["uids"][start:end]
            B = lo.size(0)

            m1 = (torch.rand((B, L), device=device) < 0.30) & (vm == 1)
            # Ensure at least 1 position masked & 1 kept
            in1 = torch.where(m1, torch.full_like(lo, model.mask_id), lo)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, mlm1 = model(in1, ti, c_norm[in1], vm)
            mlm1 = mlm1.float()
            mlm1[:, :, 0] = -1e9
            mlm1[:, :, model.mask_id] = -1e9
            tv, ti_k = torch.topk(mlm1, k=top_k, dim=-1)
            pick = torch.multinomial(F.softmax(tv, dim=-1).view(-1, top_k), 1).view(B, L, 1)
            gen_lo = ti_k.gather(-1, pick).squeeze(-1)
            cf_lo = torch.where(m1, gen_lo, lo)

            changed = (((cf_lo != lo) & m1).float().sum(dim=-1)) > 0
            if fidelity_control:
                # 1. User-Identity Fidelity: counterfactual traj must still classify to same user (Top-3 & high prob)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    u_logits_cf, _ = model(cf_lo, ti, c_norm[cf_lo], vm)
                u_logits_cf = u_logits_cf.float()
                u_probs = F.softmax(u_logits_cf, dim=-1)
                true_p = u_probs.gather(1, ui.unsqueeze(1)).squeeze(-1)
                u_ts = u_logits_cf.gather(1, ui.unsqueeze(1))
                u_rank = (u_logits_cf > u_ts).sum(dim=-1) + 1

                # 2. Reverse Re-Mask Anchor Fidelity
                m2 = (vm == 1) & (~m1)
                in2 = torch.where(m2, torch.full_like(cf_lo, model.mask_id), cf_lo)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, mlm2 = model(in2, ti, c_norm[in2], vm)
                mlm2 = mlm2.float()
                mlm2[:, :, 0] = -1e9
                mlm2[:, :, model.mask_id] = -1e9
                t_sc = mlm2.gather(-1, lo.unsqueeze(-1))
                ranks2 = (mlm2 > t_sc).sum(dim=-1) + 1
                top_tau_rate = (((ranks2 <= tau) & m2).float().sum(dim=-1)) / m2.float().sum(dim=-1).clamp(min=1.0)

                accept = changed & (u_rank <= 3) & (true_p >= 0.25) & (top_tau_rate >= 0.40)
                sc = -true_p  # higher user-confidence = better
            else:
                accept = changed
                sc = torch.zeros(B, device=device)

            if accept.any():
                syn_lo.append(cf_lo[accept])
                syn_ti.append(ti[accept])
                syn_vm.append(vm[accept])
                syn_ui.append(ui[accept])
                scores.append(sc[accept])

    s_lo = torch.cat(syn_lo, dim=0)
    s_ti = torch.cat(syn_ti, dim=0)
    s_vm = torch.cat(syn_vm, dim=0)
    s_ui = torch.cat(syn_ui, dim=0)
    s_sc = torch.cat(scores, dim=0)
    raw_acc = len(s_lo)
    if len(s_lo) > max_count:
        idx = torch.argsort(s_sc)[:max_count] if fidelity_control else torch.randperm(len(s_lo), device=device)[:max_count]
        s_lo, s_ti, s_vm, s_ui = s_lo[idx], s_ti[idx], s_vm[idx], s_ui[idx]

    comb = {
        "locs": torch.cat([tr_dict["locs"], s_lo], dim=0),
        "times": torch.cat([tr_dict["times"], s_ti], dim=0),
        "vm": torch.cat([tr_dict["vm"], s_vm], dim=0),
        "uids": torch.cat([tr_dict["uids"], s_ui], dim=0),
        "w": torch.cat([tr_dict["w"], torch.full((len(s_lo),), w_syn, device=device)], dim=0),
    }
    return comb, {"raw_accepted": raw_acc, "kept": int(len(s_lo)), "alpha": round(len(s_lo) / max(1, N), 4)}


def run_city(city: str, pkl_path: str, gpu: int, seed: int):
    device = torch.device(f"cuda:{gpu}")
    splits, num_locs, num_users, c_norm = load_tul_tensors(pkl_path, max_len=64, device=device)
    tau = max(5, min(50, int(0.005 * num_locs)))
    print(f"\n=== S2TUL (WSDM 2023) | {city.upper()} | locs={num_locs} users={num_users} tau={tau} ===", flush=True)

    set_seed(seed)
    base_m = S2TUL(num_locs, num_users).to(device)
    base_m, b_info = train_s2tul(base_m, splits["train"], splits["val"], c_norm, device, tag=f"S2TUL-{city}-Base")
    b_res = evaluate_s2tul(base_m, splits["test"], c_norm)
    print(f"[S2TUL-{city} BASE] TEST: {b_res}", flush=True)

    comb_rsi, rsi_stats = generate_s2tul_rsi(base_m, splits["train"], c_norm, device, fidelity_control=True, tau=tau, top_k=5, max_alpha=0.5, w_syn=0.5, seed=seed + 100)
    print(f"[S2TUL-{city} ST-RSI Gen] {rsi_stats}", flush=True)
    set_seed(seed)
    rsi_m = S2TUL(num_locs, num_users).to(device)
    rsi_m, r_info = train_s2tul(rsi_m, comb_rsi, splits["val"], c_norm, device, tag=f"S2TUL-{city}-STRSI")
    r_res = evaluate_s2tul(rsi_m, splits["test"], c_norm)
    print(f"[S2TUL-{city} ST-RSI] TEST: {r_res}", flush=True)

    comb_nf, nf_stats = generate_s2tul_rsi(base_m, splits["train"], c_norm, device, fidelity_control=False, top_k=5, max_alpha=rsi_stats["alpha"], w_syn=0.5, seed=seed + 200)
    set_seed(seed)
    nf_m = S2TUL(num_locs, num_users).to(device)
    nf_m, nf_info = train_s2tul(nf_m, comb_nf, splits["val"], c_norm, device, tag=f"S2TUL-{city}-NoFid")
    nf_res = evaluate_s2tul(nf_m, splits["test"], c_norm)
    print(f"[S2TUL-{city} NoFid] TEST: {nf_res}", flush=True)

    out = {"city": city, "tau": tau, "seed": seed, "base": {"train": b_info, "test": b_res}, "st_rsi_retrain": {"train": r_info, "test": r_res, "gen": rsi_stats}, "no_fidelity_retrain": {"train": nf_info, "test": nf_res, "gen": nf_stats}}
    out_p = f"{ROOT_DIR}/outputs/s2tul/s2tul_{city}_s{seed}.json"
    json.dump(out, open(out_p, "w"), indent=2)
    print(f"Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=int, default=GPU)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    run_city("sydney", f"{DATA_DIR}/sydney.pkl", args.gpu, args.seed)
    run_city("nyc", f"{DATA_DIR}/nyc.pkl", args.gpu, args.seed)
