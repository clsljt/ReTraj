"""ROTAN for next-location prediction, with ReTraj synthesis (also used by GETNext)."""
import copy
import math
import pickle
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import set_seed


def apply_rotary_time(x: torch.Tensor, t_hours: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    """ROTAN complex rotational time encoding on Q/K: x [B, H, L, D], t_hours [B, L], freqs [D//2]."""
    angles = t_hours.unsqueeze(1).unsqueeze(-1) * freqs.view(1, 1, 1, -1)
    cos_a = torch.cos(angles)
    sin_a = torch.sin(angles)
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out1 = x1 * cos_a - x2 * sin_a
    out2 = x1 * sin_a + x2 * cos_a
    return torch.stack([out1, out2], dim=-1).flatten(-2)


class RotationalAttentionBlock(nn.Module):
    def __init__(self, d_model: int = 256, nhead: int = 8, dropout: float = 0.2):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        # Learnable rotational frequencies for continuous time (hours)
        init_freqs = 1.0 / (100.0 ** (torch.arange(0, self.head_dim // 2, dtype=torch.float32) / max(1, self.head_dim // 2)))
        self.time_freqs = nn.Parameter(init_freqs)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, t_hours: torch.Tensor, pad_mask: torch.Tensor):
        B, L, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, L, 3, self.nhead, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        q = apply_rotary_time(q, t_hours, self.time_freqs)
        k = apply_rotary_time(k, t_hours, self.time_freqs)

        # Causal mask + padding mask
        causal = torch.triu(torch.ones((L, L), device=x.device, dtype=torch.bool), diagonal=1)
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn_scores = attn_scores.masked_fill(causal.unsqueeze(0).unsqueeze(0), -1e4)
        attn_scores = attn_scores.masked_fill(pad_mask.unsqueeze(1).unsqueeze(2), -1e4)
        attn_w = F.softmax(attn_scores, dim=-1)
        attn_w = self.drop(attn_w)
        out = torch.matmul(attn_w, v).transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.drop(self.proj(out))
        x = x + self.ffn(self.norm2(x))
        return x


class ROTAN(nn.Module):
    """KDD 2024 Rotational Time Attention Transformer for Next-Location Prediction."""
    def __init__(self, num_locs: int, num_users: int, num_times: int = 48, d_model: int = 256, nhead: int = 8, num_layers: int = 3, dropout: float = 0.2):
        super().__init__()
        self.num_locs = num_locs
        self.loc_emb = nn.Embedding(num_locs, d_model, padding_idx=0)
        self.user_emb = nn.Embedding(num_users + 1, d_model)
        self.time_emb = nn.Embedding(num_times + 1, d_model)
        self.coord_proj = nn.Linear(2, d_model)
        self.emb_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([RotationalAttentionBlock(d_model, nhead, dropout) for _ in range(num_layers)])
        self.final_norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, locs: torch.Tensor, times: torch.Tensor, t_hours: torch.Tensor, coords_norm: torch.Tensor, uids: torch.Tensor):
        pad_mask = (locs == 0)
        h = self.loc_emb(locs) + self.time_emb(times.clamp(0, 48)) + self.coord_proj(coords_norm) + self.user_emb(uids).unsqueeze(1)
        h = self.emb_drop(h)
        for blk in self.blocks:
            h = blk(h, t_hours, pad_mask)
        h = self.final_norm(h)
        # Tied output projection with loc_emb (stronger generalization & faster)
        logits = F.linear(self.out_proj(h), self.loc_emb.weight)
        return logits


def load_checkin_tensors(pkl_path: str, max_len: int, device: torch.device):
    d = pickle.load(open(pkl_path, "rb"))
    num_locs = d["num_locs"]
    num_users = d["num_users"]
    poi_coords = d["poi_coords"]  # dict or ndarray

    coords_arr = np.zeros((num_locs, 2), dtype=np.float32)
    if isinstance(poi_coords, dict):
        for k, v in poi_coords.items():
            if 0 <= int(k) < num_locs:
                coords_arr[int(k), 0] = float(v[0])
                coords_arr[int(k), 1] = float(v[1])
    else:
        arr = np.asarray(poi_coords, dtype=np.float32)
        coords_arr[: len(arr)] = arr[:, :2]

    valid_c = coords_arr[1:]
    c_mean = valid_c.mean(axis=0, keepdims=True)
    c_std = valid_c.std(axis=0, keepdims=True) + 1e-6
    coords_norm_table = (coords_arr - c_mean) / c_std
    coords_norm_table[0] = 0.0

    splits = {}
    for sp in ["train", "val", "test"]:
        in_locs, tgt_locs, in_times, in_th, uids, mask = [], [], [], [], [], []
        for uid, udict in d["users"].items():
            for sess in udict[sp]:
                if len(sess) < 2:
                    continue
                sess = sess[- (max_len + 1) :]
                L = len(sess) - 1
                loc_in = [x[0] for x in sess[:-1]]
                loc_tg = [x[0] for x in sess[1:]]
                tim_in = [x[1] for x in sess[:-1]]
                ts0 = sess[0][2]
                th_in = [(x[2] - ts0) / 3600.0 for x in sess[:-1]]

                pad_n = max_len - L
                in_locs.append(loc_in + [0] * pad_n)
                tgt_locs.append(loc_tg + [0] * pad_n)
                in_times.append(tim_in + [0] * pad_n)
                in_th.append(th_in + [0.0] * pad_n)
                uids.append(int(uid))
                mask.append([1.0] * L + [0.0] * pad_n)

        splits[sp] = {
            "in_locs": torch.tensor(in_locs, dtype=torch.long, device=device),
            "tgt_locs": torch.tensor(tgt_locs, dtype=torch.long, device=device),
            "in_times": torch.tensor(in_times, dtype=torch.long, device=device),
            "in_th": torch.tensor(in_th, dtype=torch.float32, device=device),
            "uids": torch.tensor(uids, dtype=torch.long, device=device),
            "loss_mask": torch.tensor(mask, dtype=torch.float32, device=device),
        }

    coords_deg_gpu = torch.tensor(coords_arr, dtype=torch.float32, device=device)
    coords_norm_gpu = torch.tensor(coords_norm_table, dtype=torch.float32, device=device)
    return splits, num_locs, num_users, coords_deg_gpu, coords_norm_gpu


@torch.no_grad()
def evaluate_rotan(model, sp_dict, coords_norm_gpu, batch_size=512):
    model.eval()
    N = sp_dict["in_locs"].size(0)
    tot = 0
    s1 = s5 = s10 = smrr = sndcg = 0.0
    for start in range(0, N, batch_size):
        end = min(N, start + batch_size)
        il = sp_dict["in_locs"][start:end]
        tl = sp_dict["tgt_locs"][start:end]
        it = sp_dict["in_times"][start:end]
        th = sp_dict["in_th"][start:end]
        ui = sp_dict["uids"][start:end]
        cn = coords_norm_gpu[il]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(il, it, th, cn, ui)
        logits = logits.float()
        logits[:, :, 0] = -1e9

        valid = (tl > 0)
        if not valid.any():
            continue
        lm = logits[valid]
        tg = tl[valid]
        ts = lm.gather(1, tg.unsqueeze(1))
        ranks = (lm > ts).sum(dim=-1) + 1
        rf = ranks.double()

        s1 += float((ranks <= 1).sum().item())
        s5 += float((ranks <= 5).sum().item())
        s10 += float((ranks <= 10).sum().item())
        smrr += float((1.0 / rf).sum().item())
        in10 = (ranks <= 10).double()
        sndcg += float((in10 / torch.log2(rf + 1.0)).sum().item())
        tot += int(valid.sum().item())

    return {
        "acc@1": round(s1 / max(1, tot), 4),
        "acc@5": round(s5 / max(1, tot), 4),
        "acc@10": round(s10 / max(1, tot), 4),
        "mrr": round(smrr / max(1, tot), 4),
        "ndcg@10": round(sndcg / max(1, tot), 4),
        "steps": tot,
    }


def train_rotan(model, tr_dict, va_dict, coords_norm_gpu, device, max_epochs=80, batch_size=256, lr=1e-3, patience=10, eval_every=2, tag=""):
    t0 = time.time()
    N = tr_dict["in_locs"].size(0)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3, min_lr=1e-5)

    best_score = -1.0
    best_ep = 0
    best_state = copy.deepcopy(model.state_dict())
    bad = 0
    max_bad = max(3, math.ceil(patience / eval_every))

    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(N, device=device)
        for start in range(0, N, batch_size):
            idx = perm[start : start + batch_size]
            il = tr_dict["in_locs"][idx]
            tl = tr_dict["tgt_locs"][idx]
            it = tr_dict["in_times"][idx]
            th = tr_dict["in_th"][idx]
            ui = tr_dict["uids"][idx]
            lm = tr_dict["loss_mask"][idx]
            cn = coords_norm_gpu[il]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(il, it, th, cn, ui)
                ce = F.cross_entropy(logits.float().view(-1, model.num_locs), tl.view(-1), ignore_index=0, reduction="none").view_as(tl)
                loss = (ce * lm).sum() / lm.sum().clamp(min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if ep == 1 or ep % eval_every == 0 or ep == max_epochs:
            vr = evaluate_rotan(model, va_dict, coords_norm_gpu)
            score = vr["acc@5"] + 0.5 * vr["mrr"]
            sched.step(score)
            if score > best_score + 1e-5:
                best_score = score
                best_ep = ep
                best_state = copy.deepcopy(model.state_dict())
                bad = 0
            else:
                bad += 1
            if ep == 1 or ep % 10 == 0:
                print(f"  [{tag}] Ep {ep:03d} | val acc@1={vr['acc@1']:.4f} acc@5={vr['acc@5']:.4f} mrr={vr['mrr']:.4f}", flush=True)
            if bad >= max_bad:
                print(f"  [{tag}] Early stop ep {ep} (best={best_ep}, {time.time()-t0:.1f}s)", flush=True)
                break

    model.load_state_dict(best_state)
    return model, {"best_epoch": best_ep, "stopped_epoch": ep, "train_sec": round(time.time() - t0, 1)}


@torch.no_grad()
def generate_nextloc(
    model,
    tr_dict,
    coords_deg_gpu,
    coords_norm_gpu,
    device,
    fidelity_control=True,
    tau=5,
    top_k=5,
    v_max_kmh=60.0,
    max_alpha=0.4,
    w_syn=0.5,
    seed=42,
):
    """Static-bound Causal Rollout Primitive + Unified Physical Speed Guardrail (dist <= v_max * dt)."""
    set_seed(seed)
    model.eval()
    N, L = tr_dict["in_locs"].shape
    max_count = int(round(N * max_alpha))

    syn_il, syn_tl, syn_it, syn_th, syn_ui, syn_lm = [], [], [], [], [], []
    scores_list = []

    for start in range(0, N, 512):
        end = min(N, start + 512)
        il = tr_dict["in_locs"][start:end]
        tl = tr_dict["tgt_locs"][start:end]
        it = tr_dict["in_times"][start:end]
        th = tr_dict["in_th"][start:end]
        ui = tr_dict["uids"][start:end]
        B = il.size(0)
        cn = coords_norm_gpu[il]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(il, it, th, cn, ui)
        logits = logits.float()
        logits[:, :, 0] = -1e9
        probs = F.softmax(logits, dim=-1)
        pmax, _ = probs.max(dim=-1)

        # Pick 1 counterfactual position per session in mid-confidence band (or valid non-last pos)
        seq_lens = (tl > 0).sum(dim=-1)
        valid_pos = (tl > 0) & (torch.arange(L, device=device).unsqueeze(0) < (seq_lens - 1).unsqueeze(1))
        if not valid_pos.any():
            continue

        if fidelity_control:
            mid = valid_pos & (pmax >= 0.15) & (pmax < 0.70)
            cand_mask = torch.where(mid.any(dim=-1, keepdim=True), mid, valid_pos)
        else:
            cand_mask = valid_pos

        has_pos = cand_mask.any(dim=-1)
        if not has_pos.any():
            continue

        # Sample one pivot position j per eligible sequence
        rand_w = torch.rand((B, L), device=device) * cand_mask.float()
        piv_j = rand_w.argmax(dim=-1)  # [B]
        row_idx = torch.arange(B, device=device)

        # Sample top-k counterfactual next POI at pivot j
        piv_logits = logits[row_idx, piv_j]  # [B, V]
        tv, ti = torch.topk(piv_logits, k=top_k, dim=-1)
        tp = F.softmax(tv, dim=-1)
        pick = torch.multinomial(tp, 1).squeeze(-1)
        cf_poi = ti[row_idx, pick]  # [B]

        # Build counterfactual sequence: replace input at j+1 with cf_poi (and target at j with cf_poi)
        cf_il = il.clone()
        cf_tl = tl.clone()
        j_next = (piv_j + 1).clamp(max=L - 1)
        cf_il[row_idx, j_next] = cf_poi
        cf_tl[row_idx, piv_j] = cf_poi

        # Unified physical guardrail: dist(loc[j], cf_poi) <= max(2.0, v_max * dt)
        c_prev = coords_deg_gpu[il[row_idx, piv_j]]
        c_new = coords_deg_gpu[cf_poi]
        dlat = (c_new[:, 0] - c_prev[:, 0]) * 111.0
        dlon = (c_new[:, 1] - c_prev[:, 1]) * 111.0 * torch.cos(c_prev[:, 0] * math.pi / 180.0)
        dist_km = torch.sqrt(dlat ** 2 + dlon ** 2 + 1e-8)
        dt_h = (th[row_idx, j_next] - th[row_idx, piv_j]).clamp(min=0.05)
        phys_ok = dist_km <= torch.clamp(v_max_kmh * dt_h, min=2.0, max=50.0)
        changed = (cf_poi != tl[row_idx, piv_j]) & has_pos

        if fidelity_control:
            # Self-consistency fidelity: after inserting cf_poi at j+1, can ROTAN still predict real target at j+1 within Top-tau?
            cf_cn = coords_norm_gpu[cf_il]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits2 = model(cf_il, it, th, cf_cn, ui)
            logits2 = logits2.float()
            logits2[:, :, 0] = -1e9
            real_after = tl[row_idx, j_next]
            l2_at_next = logits2[row_idx, j_next]
            t_sc = l2_at_next.gather(1, real_after.unsqueeze(1))
            rank_after = (l2_at_next > t_sc).sum(dim=-1) + 1
            accept = changed & phys_ok & (real_after > 0) & (rank_after <= tau)
            score = rank_after.float()
        else:
            accept = changed
            score = torch.zeros(B, device=device)

        if accept.any():
            # Selective loss mask: apply synthetic loss ONLY to modified step j and bridged step j+1!
            lm_syn = torch.zeros((B, L), dtype=torch.float32, device=device)
            lm_syn[row_idx, piv_j] = w_syn
            lm_syn[row_idx, j_next] = w_syn

            syn_il.append(cf_il[accept])
            syn_tl.append(cf_tl[accept])
            syn_it.append(it[accept])
            syn_th.append(th[accept])
            syn_ui.append(ui[accept])
            syn_lm.append(lm_syn[accept])
            scores_list.append(score[accept])

    if not syn_il:
        return None, {"kept": 0, "alpha": 0.0}

    s_il = torch.cat(syn_il, dim=0)
    s_tl = torch.cat(syn_tl, dim=0)
    s_it = torch.cat(syn_it, dim=0)
    s_th = torch.cat(syn_th, dim=0)
    s_ui = torch.cat(syn_ui, dim=0)
    s_lm = torch.cat(syn_lm, dim=0)
    s_sc = torch.cat(scores_list, dim=0)

    if len(s_il) > max_count:
        if fidelity_control:
            idx = torch.argsort(s_sc)[:max_count]
        else:
            idx = torch.randperm(len(s_il), device=device)[:max_count]
        s_il, s_tl, s_it, s_th, s_ui, s_lm = s_il[idx], s_tl[idx], s_it[idx], s_th[idx], s_ui[idx], s_lm[idx]

    comb = {
        "in_locs": torch.cat([tr_dict["in_locs"], s_il], dim=0),
        "tgt_locs": torch.cat([tr_dict["tgt_locs"], s_tl], dim=0),
        "in_times": torch.cat([tr_dict["in_times"], s_it], dim=0),
        "in_th": torch.cat([tr_dict["in_th"], s_th], dim=0),
        "uids": torch.cat([tr_dict["uids"], s_ui], dim=0),
        "loss_mask": torch.cat([tr_dict["loss_mask"], s_lm], dim=0),
    }
    return comb, {"kept": int(len(s_il)), "alpha": round(len(s_il) / max(1, N), 4)}


@torch.no_grad()
def generate_rotan(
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


@torch.no_grad()
def generate_rotan_ablation(model, pool_dict, coords_deg_gpu, coords_norm_gpu, device, phys=True, use_self=True,
              tau=30, top_k=10, v_max_kmh=60.0, target_add=1000, w_syn=0.5, seed=42):
    """Copy of generate_rotan (fidelity_control=True branch) with per-layer switches."""
    set_seed(seed)
    model.eval()
    N, L = pool_dict["in_locs"].shape
    syn = {k: [] for k in ["il", "tl", "it", "th", "ui", "lm", "sc"]}
    n_cand = n_acc = 0
    for _ in range(2):
        for start in range(0, N, 512):
            end = min(N, start + 512)
            il = pool_dict["in_locs"][start:end]; tl = pool_dict["tgt_locs"][start:end]
            it = pool_dict["in_times"][start:end]; th = pool_dict["in_th"][start:end]; ui = pool_dict["uids"][start:end]
            B = il.size(0)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(il, it, th, coords_norm_gpu[il], ui)
            logits = logits.float(); logits[:, :, 0] = -1e9
            pmax, _ = F.softmax(logits, dim=-1).max(dim=-1)
            seq_lens = (tl > 0).sum(dim=-1)
            valid_pos = (tl > 0) & (torch.arange(L, device=device).unsqueeze(0) < (seq_lens - 1).clamp(min=1).unsqueeze(1))
            if not valid_pos.any():
                continue
            mid = valid_pos & (pmax >= 0.10) & (pmax < 0.75)
            cand_mask = torch.where(mid.any(dim=-1, keepdim=True), mid, valid_pos)
            has_pos = cand_mask.any(dim=-1)
            if not has_pos.any():
                continue
            rand_w = torch.rand((B, L), device=device) * cand_mask.float()
            piv_j = rand_w.argmax(dim=-1)
            row = torch.arange(B, device=device)
            tv, ti = torch.topk(logits[row, piv_j], k=top_k, dim=-1)
            cf_poi1 = ti[row, torch.multinomial(F.softmax(tv, dim=-1), 1).squeeze(-1)]
            cf_il = il.clone(); cf_tl = tl.clone()
            j1 = (piv_j + 1).clamp(max=L - 1)
            cf_il[row, j1] = cf_poi1; cf_tl[row, piv_j] = cf_poi1
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits2 = model(cf_il, it, th, coords_norm_gpu[cf_il], ui)
            logits2 = logits2.float(); logits2[:, :, 0] = -1e9
            has_j2 = (j1 + 1 < seq_lens) & (j1 + 1 < L)
            j2 = (j1 + 1).clamp(max=L - 1)
            tv2, ti2 = torch.topk(logits2[row, j1], k=top_k, dim=-1)
            cf_poi2 = ti2[row, torch.multinomial(F.softmax(tv2, dim=-1), 1).squeeze(-1)]
            cf_il_2 = cf_il.clone(); cf_tl_2 = cf_tl.clone()
            cf_il_2[row, j2] = torch.where(has_j2, cf_poi2, cf_il[row, j2])
            cf_tl_2[row, j1] = torch.where(has_j2, cf_poi2, cf_tl[row, j1])
            c_prev = coords_deg_gpu[il[row, piv_j]]; c_new = coords_deg_gpu[cf_poi1]
            dlat = (c_new[:, 0] - c_prev[:, 0]) * 111.0
            dlon = (c_new[:, 1] - c_prev[:, 1]) * 111.0 * torch.cos(c_prev[:, 0] * math.pi / 180.0)
            dist_km = torch.sqrt(dlat ** 2 + dlon ** 2 + 1e-8)
            dt_h = (th[row, j1] - th[row, piv_j]).clamp(min=0.05)
            phys_ok = dist_km <= torch.clamp(v_max_kmh * dt_h, min=2.0, max=60.0)
            changed = (cf_poi1 != tl[row, piv_j]) & has_pos
            chk_pos = torch.where(has_j2, j2, j1)
            real_anchor = tl[row, chk_pos]
            accept = changed & (real_anchor > 0)
            if phys:
                accept = accept & phys_ok
            if use_self:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits3 = model(cf_il_2, it, th, coords_norm_gpu[cf_il_2], ui)
                l_chk = logits3.float(); l_chk[:, :, 0] = -1e9
                l_chk = l_chk[row, chk_pos]
                rank_anchor = (l_chk > l_chk.gather(1, real_anchor.unsqueeze(1))).sum(dim=-1) + 1
                accept = accept & (rank_anchor <= tau)
                score = rank_anchor.float()
            else:
                score = torch.zeros(B, device=device)
            n_cand += int(has_pos.sum().item()); n_acc += int(accept.sum().item())
            if accept.any():
                lm = torch.zeros((B, L), dtype=torch.float32, device=device)
                lm[row, piv_j] = w_syn; lm[row, j1] = w_syn
                lm[row, j2] = torch.where(has_j2, torch.full_like(lm[row, j2], w_syn), lm[row, j2])
                for k, v in zip(["il", "tl", "it", "th", "ui", "lm", "sc"], [cf_il_2, cf_tl_2, it, th, ui, lm, score]):
                    syn[k].append(v[accept])
    stats = {"n_candidates": n_cand, "n_accepted": n_acc, "pass_rate": round(n_acc / max(1, n_cand), 4)}
    if not syn["il"]:
        stats.update(kept=0, total_pool=int(len(pool_dict["uids"])))
        return pool_dict, stats
    s = {k: torch.cat(v, dim=0) for k, v in syn.items()}
    if len(s["il"]) > target_add:
        idx = torch.argsort(s["sc"])[:target_add] if use_self else torch.randperm(len(s["il"]), device=device)[:target_add]
        s = {k: v[idx] for k, v in s.items()}
    comb = {
        "in_locs": torch.cat([pool_dict["in_locs"], s["il"]]), "tgt_locs": torch.cat([pool_dict["tgt_locs"], s["tl"]]),
        "in_times": torch.cat([pool_dict["in_times"], s["it"]]), "in_th": torch.cat([pool_dict["in_th"], s["th"]]),
        "uids": torch.cat([pool_dict["uids"], s["ui"]]), "loss_mask": torch.cat([pool_dict["loss_mask"], s["lm"]]),
    }
    stats.update(kept=int(len(s["il"])), total_pool=int(len(comb["uids"])))
    return comb, stats
