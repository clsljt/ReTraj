"""TrajGPT for trajectory generation, with ReTraj synthesis (also used by VOLUNTEER)."""
import copy
import math
import pickle
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import set_seed


class TrajGPT(nn.Module):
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


def jsd_from_hist(p_cnt, q_cnt, eps=1e-12):
    p = np.asarray(p_cnt, dtype=np.float64) + eps
    q = np.asarray(q_cnt, dtype=np.float64) + eps
    p /= p.sum()
    q /= q.sum()
    m = 0.5 * (p + q)
    return float(0.5 * (np.sum(p * np.log(p / m)) + np.sum(q * np.log(q / m))))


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
def evaluate_trajgpt(model, sp, centroids_m, centroids_norm, num_vocab, device, gen_eval=True, seed=777):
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
            vr = evaluate_trajgpt(model, va_sp, centroids_m, centroids_norm, num_vocab, device, gen_eval=False)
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


def merge_gen_splits(tr, syn, w_syn=0.5):
    return {
        "reg": torch.cat([tr["reg"], syn["reg"]]),
        "xy": torch.cat([tr["xy"], syn["xy"]]),
        "log_trav": torch.cat([tr["log_trav"], syn["log_trav"]]),
        "log_stay": torch.cat([tr["log_stay"], syn["log_stay"]]),
        "hod": torch.cat([tr["hod"], syn["hod"]]),
        "vm": torch.cat([tr["vm"], syn["vm"]]),
        "w": torch.cat([tr["w"], torch.full((syn["reg"].size(0),), w_syn, device=tr["w"].device)]),
    }


def build_nyc_poi_tensors(pkl_path, win_len=32, stride=16, device=torch.device("cuda")):
    d = pickle.load(open(pkl_path, "rb"))
    num_locs = int(d["num_locs"])
    num_vocab = num_locs + 2  # 0=PAD, 1=UNK, 2..num_locs+1 = real POIs
    poi_coords = np.asarray(d["poi_coords"], dtype=np.float64)  # (num_locs, 2) lat, lon

    # Compute local metric coordinates (meters) centered on valid NYC POIs
    valid_pts = poi_coords[(poi_coords[:, 0] != 0) | (poi_coords[:, 1] != 0)]
    lat0, lon0 = float(valid_pts[:, 0].mean()), float(valid_pts[:, 1].mean())
    cos_lat0 = math.cos(math.radians(lat0))

    c_m = np.zeros((num_vocab, 2), dtype=np.float32)
    c_m[2:, 0] = (poi_coords[:, 1] - lon0) * 111320.0 * cos_lat0
    c_m[2:, 1] = (poi_coords[:, 0] - lat0) * 111320.0
    # Handle any zero-coord POIs cleanly
    zero_mask = (poi_coords[:, 0] == 0) & (poi_coords[:, 1] == 0)
    c_m[2:][zero_mask] = 0.0

    std_m = np.maximum(c_m[2:].std(axis=0), 1.0)
    c_norm = np.zeros((num_vocab, 2), dtype=np.float32)
    c_norm[2:] = np.clip(c_m[2:] / std_m, -5.0, 5.0)

    # Collect chronological user check-in sequences (>= win_len)
    users = []
    for u, ud in sorted(d["users"].items()):
        ev = []
        for sp_name in ["train", "val", "test"]:
            for s in ud.get(sp_name, []):
                ev.extend(s)
        ev.sort(key=lambda x: x[2])
        if len(ev) >= win_len:
            users.append((u, ev))

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(users))
    n_tr = int(len(users) * 0.70)
    n_va = int(len(users) * 0.15)
    split_users = {
        "train": [users[i] for i in perm[:n_tr]],
        "val": [users[i] for i in perm[n_tr : n_tr + n_va]],
        "test": [users[i] for i in perm[n_tr + n_va :]],
    }

    c_m_t = torch.tensor(c_m, dtype=torch.float32, device=device)
    c_norm_t = torch.tensor(c_norm, dtype=torch.float32, device=device)

    splits = {}
    for sp_name, u_list in split_users.items():
        regs, xys, lts, lss, hds, vms = [], [], [], [], [], []
        for _, ev in u_list:
            L = len(ev)
            starts = list(range(0, L - win_len + 1, stride))
            if not starts:
                starts = [0]
            for st in starts:
                seg = ev[st : st + win_len]
                r = np.array([int(x[0]) + 2 for x in seg], dtype=np.int64)
                ts = np.array([float(x[2]) for x in seg], dtype=np.float64)
                # Inter-checkin interval in minutes (log1p clamped to [0, 8.5])
                dt_prev = np.zeros(win_len, dtype=np.float64)
                dt_prev[1:] = np.maximum(0.0, (ts[1:] - ts[:-1]) / 60.0)
                # Stay/dwell proxy = time until next checkin (standard for Foursquare TPP)
                dt_next = np.zeros(win_len, dtype=np.float64)
                dt_next[:-1] = np.maximum(0.0, (ts[1:] - ts[:-1]) / 60.0)
                dt_next[-1] = np.median(dt_next[:-1]) if win_len > 1 else 60.0
                # Estimated travel time (min) from Euclidean distance at ~20 km/h (333 m/min)
                pts = c_m[r]
                dists = np.zeros(win_len, dtype=np.float64)
                dists[1:] = np.linalg.norm(pts[1:] - pts[:-1], axis=-1)
                trav_min = np.minimum(dt_prev, dists / 333.3)
                stay_min = np.maximum(1.0, dt_next - np.append(trav_min[1:], 0.0))

                # Hour-of-day angle in [0, 2pi)
                hod = ((ts % 86400.0) / 86400.0) * 2.0 * math.pi

                regs.append(r)
                xys.append(c_norm[r])
                lts.append(np.clip(np.log1p(trav_min), 0.0, 8.5).astype(np.float32))
                lss.append(np.clip(np.log1p(stay_min), 0.0, 8.5).astype(np.float32))
                hds.append(hod.astype(np.float32))
                vms.append(np.ones(win_len, dtype=np.int64))

        N = len(regs)
        splits[sp_name] = {
            "reg": torch.tensor(np.array(regs), dtype=torch.long, device=device),
            "xy": torch.tensor(np.array(xys), dtype=torch.float32, device=device),
            "log_trav": torch.tensor(np.array(lts), dtype=torch.float32, device=device),
            "log_stay": torch.tensor(np.array(lss), dtype=torch.float32, device=device),
            "hod": torch.tensor(np.array(hds), dtype=torch.float32, device=device),
            "vm": torch.tensor(np.array(vms), dtype=torch.long, device=device),
            "w": torch.ones(N, dtype=torch.float32, device=device),
        }

    meta = {
        "dataset": "Foursquare-NYC (POI Visit Sequences)",
        "num_vocab": num_vocab,
        "win_len": win_len,
        "n_train": int(splits["train"]["reg"].size(0)),
        "n_val": int(splits["val"]["reg"].size(0)),
        "n_test": int(splits["test"]["reg"].size(0)),
    }
    return splits["train"], splits["val"], splits["test"], c_m_t, c_norm_t, num_vocab, meta


@torch.no_grad()
def generate_trajgpt(model, is_volunteer, pool, c_m, c_norm, device,
                     fidelity_control=True, max_alpha=0.35, w_syn=0.5,
                     v_max_kmh=120.0, tau=50, pref_len=16, gen_end=32, seed=100):
    set_seed(seed)
    model.eval()
    N, L = pool["reg"].shape
    target_n = int(round(N * max_alpha))
    n_trials = min(N * 2, target_n * 3)
    idx = torch.randint(0, N, (n_trials,), device=device)

    g_reg = pool["reg"][idx].clone()
    g_xy = pool["xy"][idx].clone()
    g_lt = pool["log_trav"][idx].clone()
    g_ls = pool["log_stay"][idx].clone()
    g_hd = pool["hod"][idx].clone()
    g_vm = pool["vm"][idx].clone()
    real_suffix = g_reg[:, pref_len:gen_end].clone()

    M = g_reg.size(0)
    z = None
    if is_volunteer:
        mu_p, lv_p = model.encode_posterior(
            g_reg[:, :pref_len], g_xy[:, :pref_len], g_lt[:, :pref_len],
            g_ls[:, :pref_len], g_hd[:, :pref_len], g_vm[:, :pref_len],
        )
        z = mu_p + 0.5 * torch.exp(0.5 * lv_p) * torch.randn_like(mu_p)

    passed = torch.ones(M, dtype=torch.bool, device=device)
    consec_same = torch.zeros(M, dtype=torch.long, device=device)
    any_future_hit = torch.zeros(M, dtype=torch.bool, device=device)

    for step in range(pref_len, gen_end):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if is_volunteer:
                r_logits, h = model(
                    g_reg[:, :step], g_xy[:, :step], g_lt[:, :step],
                    g_ls[:, :step], g_hd[:, :step], g_vm[:, :step], z=z,
                )
            else:
                r_logits, h = model(
                    g_reg[:, :step], g_xy[:, :step], g_lt[:, :step],
                    g_ls[:, :step], g_hd[:, :step], g_vm[:, :step],
                )
        last_logits = r_logits[:, -1, :].float()
        last_logits[:, 0:2] = -1e9
        nxt_r = nucleus_sample(last_logits, top_p=0.90, temperature=1.0)
        cat = torch.cat([h[:, -1, :].float(), model.reg_emb(nxt_r).float()], dim=-1)
        p_lt = F.softplus(model.trav_head(cat).squeeze(-1)).clamp(0.0, 8.5)
        p_ls = F.softplus(model.stay_head(cat).squeeze(-1)).clamp(0.0, 8.5)

        if fidelity_control:
            # 1. Physics: urban speed guardrail
            prev_r = g_reg[:, step - 1]
            dist_km = torch.norm(c_m[nxt_r] - c_m[prev_r], dim=-1) / 1000.0
            dt_hr = (torch.expm1(p_lt) + 1.0) / 60.0
            speed_kmh = dist_km / dt_hr.clamp(min=0.05)
            passed &= (speed_kmh <= v_max_kmh)

            # 2. Anti-collapse: max 4 consecutive identical POIs
            same = (nxt_r == prev_r)
            consec_same = torch.where(same, consec_same + 1, torch.zeros_like(consec_same))
            passed &= (consec_same <= 4)

            # 3. Manifold fidelity: future-window rank <= tau
            if step < gen_end - 1:
                fut = real_suffix[:, (step - pref_len) :]
                topk_ids = last_logits.topk(k=tau, dim=-1).indices  # (M, tau)
                hit = (fut.unsqueeze(-1) == topk_ids.unsqueeze(1)).any(dim=-1).any(dim=-1)
                any_future_hit |= hit

        dt_min = torch.expm1(p_lt) + torch.expm1(g_ls[:, step - 1])
        nxt_hd = (g_hd[:, step - 1] + (dt_min / 1440.0) * 2.0 * math.pi) % (2.0 * math.pi)
        g_reg[:, step] = nxt_r
        g_xy[:, step] = c_norm[nxt_r]
        g_lt[:, step] = p_lt
        g_ls[:, step] = p_ls
        g_hd[:, step] = nxt_hd

    if fidelity_control:
        # Also verify non-trivial spatial diversity
        pts = c_m[g_reg[:, pref_len:gen_end]]
        rog = torch.sqrt(((pts - pts.mean(dim=1, keepdim=True)) ** 2).sum(dim=-1).mean(dim=-1))
        passed &= any_future_hit & (rog >= 50.0)

    pass_idx = torch.where(passed)[0]
    pass_rate = float(len(pass_idx)) / max(1, M)
    if len(pass_idx) == 0:
        pass_idx = torch.arange(min(target_n, M), device=device)
    elif len(pass_idx) > target_n:
        perm = torch.randperm(len(pass_idx), device=device)[:target_n]
        pass_idx = pass_idx[perm]

    syn = {
        "reg": g_reg[pass_idx], "xy": g_xy[pass_idx], "log_trav": g_lt[pass_idx],
        "log_stay": g_ls[pass_idx], "hod": g_hd[pass_idx], "vm": g_vm[pass_idx],
    }
    return merge_gen_splits(pool, syn, w_syn=w_syn), {
        "n_trials": M, "n_passed": int(passed.sum().item()),
        "n_selected": int(len(pass_idx)), "pass_rate": round(pass_rate, 4),
    }


@torch.no_grad()
def generate_trajgpt_ablation(model, is_volunteer, pool, c_m, c_norm, device, phys=True, self_mode="any", max_alpha=0.35, w_syn=0.5,
            v_max_kmh=120.0, tau=50, pref_len=16, gen_end=32, seed=100):
    """Copy of generate_trajgpt (fidelity_control=True) with per-layer switches."""
    set_seed(seed)
    model.eval()
    N, L = pool["reg"].shape
    target_n = int(round(N * max_alpha))
    n_trials = min(N * 2, target_n * 3)
    idx = torch.randint(0, N, (n_trials,), device=device)
    g = {k: pool[k][idx].clone() for k in ["reg", "xy", "log_trav", "log_stay", "hod", "vm"]}
    real_suffix = g["reg"][:, pref_len:gen_end].clone()
    M = g["reg"].size(0)
    z = None
    if is_volunteer:
        mu_p, lv_p = model.encode_posterior(*(g[k][:, :pref_len] for k in ["reg", "xy", "log_trav", "log_stay", "hod", "vm"]))
        z = mu_p + 0.5 * torch.exp(0.5 * lv_p) * torch.randn_like(mu_p)
    phys_ok = torch.ones(M, dtype=torch.bool, device=device)
    consec_same = torch.zeros(M, dtype=torch.long, device=device)
    any_future_hit = torch.zeros(M, dtype=torch.bool, device=device)
    step_alive = torch.ones(M, dtype=torch.bool, device=device)
    fail_step = torch.full((M,), -1, dtype=torch.long, device=device)
    for step in range(pref_len, gen_end):
        args = [g[k][:, :step] for k in ["reg", "xy", "log_trav", "log_stay", "hod", "vm"]]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            r_logits, h = model(*args, z=z) if is_volunteer else model(*args)
        last_logits = r_logits[:, -1, :].float(); last_logits[:, 0:2] = -1e9
        nxt_r = nucleus_sample(last_logits, top_p=0.90, temperature=1.0)
        cat = torch.cat([h[:, -1, :].float(), model.reg_emb(nxt_r).float()], dim=-1)
        p_lt = F.softplus(model.trav_head(cat).squeeze(-1)).clamp(0.0, 8.5)
        p_ls = F.softplus(model.stay_head(cat).squeeze(-1)).clamp(0.0, 8.5)
        prev_r = g["reg"][:, step - 1]
        dist_km = torch.norm(c_m[nxt_r] - c_m[prev_r], dim=-1) / 1000.0
        dt_hr = (torch.expm1(p_lt) + 1.0) / 60.0
        phys_ok &= (dist_km / dt_hr.clamp(min=0.05)) <= v_max_kmh
        same = nxt_r == prev_r
        consec_same = torch.where(same, consec_same + 1, torch.zeros_like(consec_same))
        phys_ok &= consec_same <= 4
        if step < gen_end - 1 and self_mode != "none":
            fut = real_suffix[:, (step - pref_len):]
            topk_ids = last_logits.topk(k=tau, dim=-1).indices
            hit = (fut.unsqueeze(-1) == topk_ids.unsqueeze(1)).any(dim=-1).any(dim=-1)
            if self_mode == "any":
                any_future_hit |= hit
            else:
                newly = step_alive & ~hit
                fail_step = torch.where(newly, torch.full_like(fail_step, step - pref_len), fail_step)
                step_alive &= hit
        dt_min = torch.expm1(p_lt) + torch.expm1(g["log_stay"][:, step - 1])
        nxt_hd = (g["hod"][:, step - 1] + (dt_min / 1440.0) * 2.0 * math.pi) % (2.0 * math.pi)
        g["reg"][:, step] = nxt_r; g["xy"][:, step] = c_norm[nxt_r]
        g["log_trav"][:, step] = p_lt; g["log_stay"][:, step] = p_ls; g["hod"][:, step] = nxt_hd
    pts = c_m[g["reg"][:, pref_len:gen_end]]
    rog = torch.sqrt(((pts - pts.mean(dim=1, keepdim=True)) ** 2).sum(dim=-1).mean(dim=-1))
    phys_ok &= rog >= 50.0
    passed = torch.ones(M, dtype=torch.bool, device=device)
    if phys:
        passed &= phys_ok
    if self_mode == "any":
        passed &= any_future_hit
    elif self_mode == "step":
        passed &= step_alive
    pass_idx = torch.where(passed)[0]
    pass_rate = float(len(pass_idx)) / max(1, M)
    fallback = False
    if len(pass_idx) == 0:  # same fallback as the original script
        pass_idx = torch.arange(min(target_n, M), device=device); fallback = True
    elif len(pass_idx) > target_n:
        pass_idx = pass_idx[torch.randperm(len(pass_idx), device=device)[:target_n]]
    syn = {k: g[k][pass_idx] for k in ["reg", "xy", "log_trav", "log_stay", "hod", "vm"]}
    st = {"n_trials": M, "n_passed": int(passed.sum().item()), "n_selected": int(len(pass_idx)), "pass_rate": round(pass_rate, 4),
          "phys_ok_rate": round(float(phys_ok.float().mean()), 4), "fallback_unfiltered": fallback}
    if self_mode == "any":
        st["self_ok_rate"] = round(float(any_future_hit.float().mean()), 4)
    if self_mode == "step":
        st["self_ok_rate"] = round(float(step_alive.float().mean()), 4)
        fs = fail_step[fail_step >= 0]
        st["mean_fail_step"] = round(float(fs.float().mean()), 2) if len(fs) else None
    return merge_gen_splits(pool, syn, w_syn=w_syn), st
