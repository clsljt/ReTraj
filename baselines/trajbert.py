"""TrajBERT (and a BiGRU variant) for trajectory recovery, with ReTraj synthesis."""
import copy
import math
import os
import time
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from retraj_paths import RAW_DIR
from common import set_seed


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


def haversine_m_torch(lon1, lat1, lon2, lat2):
    rad = math.pi / 180.0
    dlon = (lon2 - lon1) * rad
    dlat = (lat2 - lat1) * rad
    a = torch.sin(dlat / 2.0) ** 2 + torch.cos(lat1 * rad) * torch.cos(lat2 * rad) * torch.sin(dlon / 2.0) ** 2
    return 6371000.0 * 2.0 * torch.asin(torch.clamp(torch.sqrt(torch.clamp(a, min=0.0)), max=1.0))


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
def generate_trajbert(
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


class BiGRURecovery(nn.Module):
    """2nd backbone (RNN family) for model-agnostic ST-RSI verification."""
    def __init__(self, num_vocab: int, max_len: int = 150, d_model: int = 256, num_layers: int = 3, dropout: float = 0.1):
        super().__init__()
        self.num_vocab = num_vocab
        self.grid_emb = nn.Embedding(num_vocab, d_model, padding_idx=0)
        self.coord_proj = nn.Linear(2, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.emb_norm = nn.LayerNorm(d_model)
        self.emb_drop = nn.Dropout(dropout)
        self.gru = nn.GRU(
            input_size=d_model,
            hidden_size=d_model // 2,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.out_norm = nn.LayerNorm(d_model)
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
        out, _ = self.gru(h)
        out = self.out_norm(out)
        return self.grid_head(out), self.coord_head(out)


def build_model(backbone: str, num_vocab: int, device: torch.device):
    if backbone == "trajbert":
        return TrajBERT(num_vocab, max_len=150, d_model=256, nhead=8, num_layers=4, dropout=0.1).to(device)
    elif backbone == "bigru":
        return BiGRURecovery(num_vocab, max_len=150, d_model=256, num_layers=3, dropout=0.1).to(device)
    else:
        raise ValueError(f"Unknown backbone: {backbone}")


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
def generate_recovery(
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


def load_chengdu(n_train, miss_prob, device):
    base_dir = f"{RAW_DIR}/chengdu/TrajBERT"
    tr_npz = np.load(os.path.join(base_dir, "TrajBERT_chengdu_train.npz"))
    te_npz = np.load(os.path.join(base_dir, "TrajBERT_chengdu_test.npz"))
    full_tr = tr_npz["traj"] + tr_npz["miss_label"]
    valid_tr = (tr_npz["attn_mask"] | tr_npz["miss_mask"]).astype(np.int64)
    val_start = len(full_tr) - 2000
    tr_full, tr_vm = full_tr[:n_train], valid_tr[:n_train]
    va_full, va_vm = full_tr[val_start:], valid_tr[val_start:]
    te_full = te_npz["traj"] + te_npz["miss_label"]
    te_vm = (te_npz["attn_mask"] | te_npz["miss_mask"]).astype(np.int64)

    if abs(miss_prob - 0.5) < 1e-6:
        va_am, va_mm = tr_npz["attn_mask"][val_start:], tr_npz["miss_mask"][val_start:]
        te_am, te_mm = te_npz["attn_mask"], te_npz["miss_mask"]
    else:
        va_am, va_mm = make_custom_mask(va_vm, miss_prob, seed=777)
        te_am, te_mm = make_custom_mask(te_vm, miss_prob, seed=888)

    mapper = SpatialGridMapper(cell_deg=0.001)
    mapper.fit(tr_full, tr_vm)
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
    return mapper, tr_g, tr_cn, tr_cd, tr_v, val_pack, test_pack
