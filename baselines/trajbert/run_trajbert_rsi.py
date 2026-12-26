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


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def haversine_m_torch(lon1, lat1, lon2, lat2):
    rad = math.pi / 180.0
    dlon = (lon2 - lon1) * rad
    dlat = (lat2 - lat1) * rad
    a = torch.sin(dlat / 2.0) ** 2 + torch.cos(lat1 * rad) * torch.cos(lat2 * rad) * torch.sin(dlon / 2.0) ** 2
    return 6371000.0 * 2.0 * torch.asin(torch.clamp(torch.sqrt(torch.clamp(a, min=0.0)), max=1.0))


class SpatialGridMapper:
    """Maps continuous (lon, lat) <-> discrete grid IDs (0=PAD, 1=MASK, 2..V+1=active grids)."""
    def __init__(self, cell_deg: float = 0.001):
        self.cell_deg = cell_deg
        self.lon_min = 0.0
        self.lon_max = 1.0
        self.lat_min = 0.0
        self.lat_max = 1.0
        self.cell2id: Dict[Tuple[int, int], int] = {}
        self.id_centers = None

    def fit(self, full_traj: np.ndarray, valid_mask: np.ndarray):
        lons = full_traj[:, 0, :][valid_mask == 1]
        lats = full_traj[:, 1, :][valid_mask == 1]
        self.lon_min, self.lon_max = float(lons.min()), float(lons.max())
        self.lat_min, self.lat_max = float(lats.min()), float(lats.max())

        gx = np.floor((lons - self.lon_min) / self.cell_deg).astype(np.int64)
        gy = np.floor((lats - self.lat_min) / self.cell_deg).astype(np.int64)
        uniq = sorted(set(zip(gx.tolist(), gy.tolist())))
        self.cell2id = {c: idx + 2 for idx, c in enumerate(uniq)}
        self.num_vocab = len(uniq) + 2

        centers = np.zeros((self.num_vocab, 2), dtype=np.float32)
        for (cx, cy), cid in self.cell2id.items():
            centers[cid, 0] = self.lon_min + (cx + 0.5) * self.cell_deg
            centers[cid, 1] = self.lat_min + (cy + 0.5) * self.cell_deg
        self.id_centers = centers

    def normalize_coords(self, coords_deg: np.ndarray) -> np.ndarray:
        out = np.zeros_like(coords_deg, dtype=np.float32)
        out[..., 0] = 2.0 * (coords_deg[..., 0] - self.lon_min) / max(1e-6, self.lon_max - self.lon_min) - 1.0
        out[..., 1] = 2.0 * (coords_deg[..., 1] - self.lat_min) / max(1e-6, self.lat_max - self.lat_min) - 1.0
        return out

    def denormalize_coords_torch(self, norm_coords: torch.Tensor) -> torch.Tensor:
        lon = (norm_coords[..., 0] + 1.0) * 0.5 * (self.lon_max - self.lon_min) + self.lon_min
        lat = (norm_coords[..., 1] + 1.0) * 0.5 * (self.lat_max - self.lat_min) + self.lat_min
        return torch.stack([lon, lat], dim=-1)

    def encode_grids(self, full_traj: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
        from scipy.spatial import cKDTree
        N, _, L = full_traj.shape
        gids = np.zeros((N, L), dtype=np.int64)
        lons = full_traj[:, 0, :]
        lats = full_traj[:, 1, :]
        gx = np.floor((lons - self.lon_min) / self.cell_deg).astype(np.int64)
        gy = np.floor((lats - self.lat_min) / self.cell_deg).astype(np.int64)
        known_xy = np.array(list(self.cell2id.keys()), dtype=np.float64)
        known_ids = np.array(list(self.cell2id.values()), dtype=np.int64)
        tree = None
        oov_coords = []
        oov_pos = []
        valid_idx = np.argwhere(valid_mask == 1)
        for i, t in valid_idx:
            key = (int(gx[i, t]), int(gy[i, t]))
            cid = self.cell2id.get(key, -1)
            if cid != -1:
                gids[i, t] = cid
            else:
                oov_coords.append(key)
                oov_pos.append((i, t))
        if oov_coords:
            tree = cKDTree(known_xy)
            _, nn_idx = tree.query(np.array(oov_coords, dtype=np.float64), workers=-1)
            for (i, t), ni in zip(oov_pos, nn_idx):
                gids[i, t] = int(known_ids[ni])
        return gids


class TrajBERT(nn.Module):
    def __init__(self, num_vocab: int, max_len: int = 150, d_model: int = 256, nhead: int = 8, num_layers: int = 4, dropout: float = 0.1):
        super().__init__()
        self.num_vocab = num_vocab
        self.grid_emb = nn.Embedding(num_vocab, d_model, padding_idx=0)
        self.coord_proj = nn.Linear(2, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.emb_norm = nn.LayerNorm(d_model)
        self.emb_drop = nn.Dropout(dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.grid_head = nn.Linear(d_model, num_vocab)
        self.coord_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 2),
        )

    def forward(self, in_grids: torch.Tensor, in_coords_norm: torch.Tensor, attn_mask: torch.Tensor, valid_mask: torch.Tensor):
        B, L = in_grids.shape
        pos = torch.arange(L, device=in_grids.device).unsqueeze(0)
        h = self.grid_emb(in_grids) + self.pos_emb(pos)
        h = h + self.coord_proj(in_coords_norm) * attn_mask.unsqueeze(-1).float()
        h = self.emb_drop(self.emb_norm(h))

        pad_mask = (valid_mask == 0)
        h = self.encoder(h, src_key_padding_mask=pad_mask)
        grid_logits = self.grid_head(h)
        pred_coords_norm = self.coord_head(h)
        return grid_logits, pred_coords_norm


@torch.no_grad()
def evaluate_trajbert(
    model: TrajBERT,
    mapper: SpatialGridMapper,
    full_grids: torch.Tensor,
    full_coords_norm: torch.Tensor,
    full_coords_deg: torch.Tensor,
    attn_mask: torch.Tensor,
    miss_mask: torch.Tensor,
    device: torch.device,
    batch_size: int = 256,
) -> Dict[str, float]:
    model.eval()
    N = full_grids.size(0)
    tot_pts = 0
    sum_acc1 = sum_acc5 = sum_acc10 = sum_mrr = 0.0
    sum_mae = sum_sq_err = 0.0

    for start in range(0, N, batch_size):
        end = min(N, start + batch_size)
        fg = full_grids[start:end].to(device)
        fcn = full_coords_norm[start:end].to(device)
        fcd = full_coords_deg[start:end].to(device)
        am = attn_mask[start:end].to(device)
        mm = miss_mask[start:end].to(device)
        vm = (am | mm).long()

        in_g = torch.where(am == 1, fg, torch.where(mm == 1, torch.ones_like(fg), torch.zeros_like(fg)))
        in_c = fcn * am.unsqueeze(-1).float()

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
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


def train_trajbert(
    model: TrajBERT,
    mapper: SpatialGridMapper,
    train_grids: torch.Tensor,
    train_coords_norm: torch.Tensor,
    train_valid: torch.Tensor,
    train_weights: torch.Tensor,
    val_pack: tuple,
    device: torch.device,
    epochs: int = 40,
    batch_size: int = 256,
    lr: float = 1e-3,
    patience: int = 8,
    dynamic_mask_prob: float = 0.5,
):
    ds = TensorDataset(train_grids, train_coords_norm, train_valid, train_weights)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    best_mae = 1e9
    best_state = copy.deepcopy(model.state_dict())
    bad = 0

    for ep in range(1, epochs + 1):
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

        val_res = evaluate_trajbert(model, mapper, *val_pack, device=device, batch_size=batch_size)
        val_mae = val_res["mae_m"]
        scheduler.step(val_mae)
        if val_mae < best_mae:
            best_mae = val_mae
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
        if ep == 1 or ep % 10 == 0 or bad == 0:
            print(f"  Ep {ep:02d}/{epochs} | loss={tot_loss/max(1,nb):.4f} | val acc@1={val_res['grid_acc@1']:.4f} mrr={val_res['grid_mrr']:.4f} mae={val_mae:.1f}m rmse={val_res['rmse_m']:.1f}m", flush=True)
        if bad >= patience:
            print(f"  Early stop at ep {ep} (best val mae={best_mae:.1f}m)", flush=True)
            break

    model.load_state_dict(best_state)
    return model, best_mae


@torch.no_grad()
def generate_trajbert_rsi(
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
    batch_size: int = 256,
    seed: int = 42,
):
    set_seed(seed)
    model.eval()
    N, L = real_grids.shape
    centers_t = torch.tensor(mapper.id_centers, dtype=torch.float32, device=device)

    syn_grids_list, syn_cn_list, syn_valid_list = [], [], []
    tot_trials = 0
    tot_accepted = 0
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
                accept_mask = torch.ones(B, dtype=torch.bool, device=device)

            changed_frac = (((cf_grids != fg) & m1).float().sum(dim=-1)) / m1.float().sum(dim=-1).clamp(min=1.0)
            accept_mask = accept_mask & (changed_frac > 0.05)

            if accept_mask.any():
                syn_grids_list.append(cf_grids[accept_mask].cpu())
                syn_cn_list.append(cf_cn[accept_mask].cpu())
                syn_valid_list.append(vm[accept_mask].cpu())
                tot_accepted += int(accept_mask.sum().item())
                changed_ratio_list.extend(changed_frac[accept_mask].cpu().tolist())
                if fidelity_control:
                    anchor_maes_acc.extend(traj_anchor_mae[accept_mask].cpu().tolist())

    if syn_grids_list:
        syn_g = torch.cat(syn_grids_list, dim=0)
        syn_cn = torch.cat(syn_cn_list, dim=0)
        syn_v = torch.cat(syn_valid_list, dim=0)
    else:
        syn_g = torch.zeros((0, L), dtype=torch.long)
        syn_cn = torch.zeros((0, L, 2), dtype=torch.float32)
        syn_v = torch.zeros((0, L), dtype=torch.long)

    stats = {
        "trials": tot_trials,
        "accepted": tot_accepted,
        "accept_rate": round(tot_accepted / max(1, tot_trials), 4),
        "alpha": round(tot_accepted / max(1, N), 4),
        "mean_changed_frac": round(float(np.mean(changed_ratio_list)), 4) if changed_ratio_list else 0.0,
        "all_anchor_mae_m": round(float(np.mean(anchor_maes_all)), 2) if anchor_maes_all else 0.0,
        "acc_anchor_mae_m": round(float(np.mean(anchor_maes_acc)), 2) if anchor_maes_acc else 0.0,
    }
    return syn_g, syn_cn, syn_v, stats


def run_benchmark(city: str, n_train: int, cell_deg: float, gpu: int, seeds: list):
    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    base = RAW_DIR
    tr_npz = np.load(f"{base}/{city}/TrajBERT/TrajBERT_{city}_train.npz")
    te_npz = np.load(f"{base}/{city}/TrajBERT/TrajBERT_{city}_test.npz")

    full_tr = tr_npz["traj"] + tr_npz["miss_label"]
    valid_tr = (tr_npz["attn_mask"] | tr_npz["miss_mask"]).astype(np.int64)
    val_start = len(full_tr) - 2000
    tr_slice = slice(0, min(n_train, val_start))
    va_slice = slice(val_start, len(full_tr))

    mapper = SpatialGridMapper(cell_deg=cell_deg)
    mapper.fit(full_tr[tr_slice], valid_tr[tr_slice])
    print(f"\n================ {city.upper()} (n_train={n_train}, vocab={mapper.num_vocab}) ================", flush=True)

    tr_g = torch.tensor(mapper.encode_grids(full_tr[tr_slice], valid_tr[tr_slice]), dtype=torch.long)
    tr_cd = torch.tensor(np.transpose(full_tr[tr_slice], (0, 2, 1)), dtype=torch.float32)
    tr_cn = torch.tensor(mapper.normalize_coords(tr_cd.numpy()), dtype=torch.float32)
    tr_v = torch.tensor(valid_tr[tr_slice], dtype=torch.long)

    va_g = torch.tensor(mapper.encode_grids(full_tr[va_slice], valid_tr[va_slice]), dtype=torch.long)
    va_cd = torch.tensor(np.transpose(full_tr[va_slice], (0, 2, 1)), dtype=torch.float32)
    va_cn = torch.tensor(mapper.normalize_coords(va_cd.numpy()), dtype=torch.float32)
    va_am = torch.tensor(tr_npz["attn_mask"][va_slice], dtype=torch.long)
    va_mm = torch.tensor(tr_npz["miss_mask"][va_slice], dtype=torch.long)
    val_pack = (va_g, va_cn, va_cd, va_am, va_mm)

    full_te = te_npz["traj"] + te_npz["miss_label"]
    valid_te = (te_npz["attn_mask"] | te_npz["miss_mask"]).astype(np.int64)
    te_g = torch.tensor(mapper.encode_grids(full_te, valid_te), dtype=torch.long)
    te_cd = torch.tensor(np.transpose(full_te, (0, 2, 1)), dtype=torch.float32)
    te_cn = torch.tensor(mapper.normalize_coords(te_cd.numpy()), dtype=torch.float32)
    te_am = torch.tensor(te_npz["attn_mask"], dtype=torch.long)
    te_mm = torch.tensor(te_npz["miss_mask"], dtype=torch.long)
    test_pack = (te_g, te_cn, te_cd, te_am, te_mm)

    out = {"city": city, "n_train": n_train, "vocab": mapper.num_vocab, "seeds": {}}
    out_path = f"{ROOT_DIR}/outputs/trajbert/{city}_n{n_train}.json"

    for s in seeds:
        t0 = time.time()
        set_seed(s)
        base_m = TrajBERT(mapper.num_vocab, max_len=150, d_model=256, nhead=8, num_layers=4, dropout=0.1).to(device)
        base_m, base_val_mae = train_trajbert(
            base_m, mapper, tr_g, tr_cn, tr_v, torch.ones(len(tr_g)),
            val_pack, device, epochs=40, batch_size=256, lr=1e-3, patience=8
        )
        base_res = evaluate_trajbert(base_m, mapper, *test_pack, device=device)
        base_state = copy.deepcopy(base_m.state_dict())
        print(f"[seed={s} BASE] val_mae={base_val_mae:.1f}m | TEST: {base_res}", flush=True)

        mae_thresh = max(120.0, base_val_mae * 1.15)
        syn_g, syn_cn, syn_v, gen_stats = generate_trajbert_rsi(
            base_m, mapper, tr_g, tr_cn, tr_cd, tr_v, device,
            fidelity_control=True, tau=3, max_anchor_mae_m=mae_thresh,
            min_anchor_top_tau_rate=0.70, top_k=3, trials_per_traj=2, seed=s + 100
        )
        print(f"  [ST-RSI Gen] {gen_stats}", flush=True)

        comb_g = torch.cat([tr_g, syn_g], dim=0)
        comb_cn = torch.cat([tr_cn, syn_cn], dim=0)
        comb_v = torch.cat([tr_v, syn_v], dim=0)
        comb_w = torch.cat([torch.ones(len(tr_g)), torch.full((len(syn_g),), 0.3)], dim=0)

        set_seed(s + 1)
        m_ft = TrajBERT(mapper.num_vocab, max_len=150, d_model=256, nhead=8, num_layers=4, dropout=0.1).to(device)
        m_ft.load_state_dict(copy.deepcopy(base_state))
        m_ft, ft_val_mae = train_trajbert(
            m_ft, mapper, comb_g, comb_cn, comb_v, comb_w,
            val_pack, device, epochs=20, batch_size=256, lr=2e-4, patience=6
        )
        ft_res = evaluate_trajbert(m_ft, mapper, *test_pack, device=device)
        print(f"[seed={s} ST-RSI-FT] val_mae={ft_val_mae:.1f}m | TEST: {ft_res}", flush=True)

        set_seed(s + 2)
        m_ret = TrajBERT(mapper.num_vocab, max_len=150, d_model=256, nhead=8, num_layers=4, dropout=0.1).to(device)
        m_ret, ret_val_mae = train_trajbert(
            m_ret, mapper, comb_g, comb_cn, comb_v, comb_w,
            val_pack, device, epochs=40, batch_size=256, lr=1e-3, patience=8
        )
        ret_res = evaluate_trajbert(m_ret, mapper, *test_pack, device=device)
        print(f"[seed={s} ST-RSI-Retrain] val_mae={ret_val_mae:.1f}m | TEST: {ret_res}", flush=True)

        nf_g, nf_cn, nf_v, nf_stats = generate_trajbert_rsi(
            base_m, mapper, tr_g, tr_cn, tr_cd, tr_v, device,
            fidelity_control=False, top_k=5, trials_per_traj=2, seed=s + 200
        )
        nf_cg = torch.cat([tr_g, nf_g], dim=0)
        nf_ccn = torch.cat([tr_cn, nf_cn], dim=0)
        nf_cv = torch.cat([tr_v, nf_v], dim=0)
        nf_cw = torch.cat([torch.ones(len(tr_g)), torch.full((len(nf_g),), 0.3)], dim=0)
        set_seed(s + 3)
        m_nf = TrajBERT(mapper.num_vocab, max_len=150, d_model=256, nhead=8, num_layers=4, dropout=0.1).to(device)
        m_nf.load_state_dict(copy.deepcopy(base_state))
        m_nf, nf_val_mae = train_trajbert(
            m_nf, mapper, nf_cg, nf_ccn, nf_cv, nf_cw,
            val_pack, device, epochs=20, batch_size=256, lr=2e-4, patience=6
        )
        nf_res = evaluate_trajbert(m_nf, mapper, *test_pack, device=device)
        print(f"[seed={s} No-Fidelity-FT] val_mae={nf_val_mae:.1f}m | TEST: {nf_res}", flush=True)

        out["seeds"][str(s)] = {
            "base": {"val_mae": round(base_val_mae, 2), "test": base_res},
            "gen_stats": gen_stats,
            "st_rsi_ft": {"val_mae": round(ft_val_mae, 2), "test": ft_res},
            "st_rsi_retrain": {"val_mae": round(ret_val_mae, 2), "test": ret_res},
            "no_fidelity_ft": {"val_mae": round(nf_val_mae, 2), "test": nf_res, "gen_stats": nf_stats},
            "sec": round(time.time() - t0, 1),
        }
        with open(out_path, "w") as f:
            json.dump(out, f, indent=2)

    # 3-seed summary
    summary = {}
    for meth in ["base", "st_rsi_ft", "st_rsi_retrain", "no_fidelity_ft"]:
        summary[meth] = {}
        for met in ["grid_acc@1", "grid_acc@5", "grid_mrr", "mae_m", "rmse_m"]:
            vals = [out["seeds"][str(s)][meth]["test"][met] for s in seeds]
            summary[meth][met] = f"{np.mean(vals):.4f} +/- {np.std(vals, ddof=1) if len(vals)>1 else 0.0:.4f}"
    out["summary"] = summary
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print("\n=== SUMMARY ===", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--city", type=str, default="chengdu")
    parser.add_argument("--n_train", type=int, default=2000)
    parser.add_argument("--cell_deg", type=float, default=0.001)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seeds", type=str, default="42,43,44")
    args = parser.parse_args()
    seeds = [int(x) for x in args.seeds.split(",")]
    run_benchmark(args.city, args.n_train, args.cell_deg, args.gpu, seeds)
