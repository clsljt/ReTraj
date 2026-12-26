import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repo root
from retraj_paths import ROOT_DIR, RAW_DIR, GPU
import argparse
import copy
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from run_trajbert_rsi import SpatialGridMapper, haversine_m_torch, set_seed
from run_recovery_fast import evaluate_gpu_resident, generate_fast_gpu


class LearnableFourierST(nn.Module):
    """TERI Learnable Fourier Features for irregular spatial-temporal coordinates & step gaps."""
    def __init__(self, in_dim: int, d_model: int):
        super().__init__()
        self.B = nn.Parameter(torch.randn(in_dim, d_model // 2) * 0.5)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor):
        ang = 2.0 * math.pi * torch.matmul(x, self.B)
        return self.proj(torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1))


class TERI(nn.Module):
    """VLDB 2023 Free-Space Irregular-Interval Trajectory Recovery Transformer (Fourier + Graph + Contrastive)."""
    def __init__(self, num_vocab: int, max_len: int = 150, d_model: int = 256, nhead: int = 8, num_layers: int = 4, dropout: float = 0.1):
        super().__init__()
        self.num_vocab = num_vocab
        self.grid_emb = nn.Embedding(num_vocab, d_model, padding_idx=0)
        self.fourier_st = LearnableFourierST(in_dim=3, d_model=d_model)  # (lon_n, lat_n, pos_norm)
        self.mask_indicator = nn.Embedding(2, d_model)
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
        self.cl_proj = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 64))

    def forward(self, in_grids: torch.Tensor, in_coords_norm: torch.Tensor, attn_mask: torch.Tensor, valid_mask: torch.Tensor, return_cl: bool = False):
        B, L = in_grids.shape
        pos_norm = (torch.arange(L, device=in_grids.device, dtype=torch.float32) / float(max(1, L))).view(1, L, 1).expand(B, L, 1)
        st_in = torch.cat([in_coords_norm * attn_mask.unsqueeze(-1).float(), pos_norm], dim=-1)
        h = self.grid_emb(in_grids) + self.fourier_st(st_in) + self.mask_indicator((attn_mask == 1).long())
        h = self.emb_drop(self.emb_norm(h))
        h = self.encoder(h, src_key_padding_mask=(valid_mask == 0))
        g_logits = self.grid_head(h)
        p_cn = self.coord_head(h)
        if return_cl:
            mf = valid_mask.unsqueeze(-1).float()
            pooled = (h * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)
            z = F.normalize(self.cl_proj(pooled), dim=-1)
            return g_logits, p_cn, z
        return g_logits, p_cn


def train_teri(model, mapper, tr_g, tr_cn, tr_v, tr_w, val_pack, device, max_epochs=200, batch_size=64, lr=1e-3, patience=15, eval_every=2, tag=""):
    t0 = time.time()
    N = tr_g.size(0)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3, min_lr=1e-5)
    best_mae, best_ep, best_st, bad = 1e9, 0, copy.deepcopy(model.state_dict()), 0
    max_bad = max(4, math.ceil(patience / eval_every))

    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(N, device=device)
        for st in range(0, N, batch_size):
            idx = perm[st : st + batch_size]
            fg, fcn, vm, w = tr_g[idx], tr_cn[idx], tr_v[idx], tr_w[idx]
            B, L = fg.shape
            m1 = (torch.rand((B, L), device=device) < 0.5) & (vm == 1); m1[:, 0] = False
            am1 = ((vm == 1) & (~m1)).long()
            in_g1 = torch.where(am1 == 1, fg, torch.where(m1, torch.ones_like(fg), torch.zeros_like(fg)))
            in_c1 = fcn * am1.unsqueeze(-1).float()

            # Second view for TERI contrastive alignment
            m2 = (torch.rand((B, L), device=device) < 0.5) & (vm == 1); m2[:, 0] = False
            am2 = ((vm == 1) & (~m2)).long()
            in_g2 = torch.where(am2 == 1, fg, torch.where(m2, torch.ones_like(fg), torch.zeros_like(fg)))
            in_c2 = fcn * am2.unsqueeze(-1).float()

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                g_lg, p_cn, z1 = model(in_g1, in_c1, am1, vm, return_cl=True)
                _, _, z2 = model(in_g2, in_c2, am2, vm, return_cl=True)
                g_tok = F.cross_entropy(g_lg.float().view(-1, model.num_vocab), fg.view(-1), ignore_index=0, reduction="none").view(B, L)
                c_tok = F.smooth_l1_loss(p_cn.float(), fcn, reduction="none", beta=0.02).mean(dim=-1)
                wm = m1.float() * w.unsqueeze(1)
                rec_loss = ((g_tok + 10.0 * c_tok) * wm).sum() / wm.sum().clamp(min=1.0)
                if B >= 16:
                    sim = torch.matmul(z1.float(), z2.float().T) / 0.15
                    lbl = torch.arange(B, device=device)
                    cl_loss = 0.5 * (F.cross_entropy(sim, lbl) + F.cross_entropy(sim.T, lbl))
                else:
                    cl_loss = 0.0
                loss = rec_loss + 0.05 * cl_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if ep == 1 or ep % eval_every == 0 or ep == max_epochs:
            vr = evaluate_gpu_resident(model, mapper, val_pack)
            sched.step(vr["mae_m"])
            if vr["mae_m"] < best_mae - 1e-4:
                best_mae, best_ep, best_st, bad = vr["mae_m"], ep, copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
            if ep == 1 or ep % 20 == 0:
                print(f"  [{tag}] Ep {ep:03d} | val acc@1={vr['grid_acc@1']:.4f} mae={vr['mae_m']:.1f}m", flush=True)
            if bad >= max_bad:
                print(f"  [{tag}] Early stop ep {ep} (best={best_ep}, val_mae={best_mae:.1f}m, {time.time()-t0:.1f}s)", flush=True)
                break

    model.load_state_dict(best_st)
    return model, {"best_val_mae": round(best_mae, 2), "best_epoch": best_ep, "stopped_epoch": ep, "train_sec": round(time.time() - t0, 1)}


def run_teri_city(city: str, n_train: int, cell_deg: float, gpu: int, seed: int):
    device = torch.device(f"cuda:{gpu}")
    base_dir = f"{RAW_DIR}/{city}/TrajBERT"
    tr_npz = np.load(os.path.join(base_dir, f"TrajBERT_{city}_train.npz"))
    te_npz = np.load(os.path.join(base_dir, f"TrajBERT_{city}_test.npz"))

    full_tr = tr_npz["traj"] + tr_npz["miss_label"]
    valid_tr = (tr_npz["attn_mask"] | tr_npz["miss_mask"]).astype(np.int64)
    val_start = len(full_tr) - 2000
    tr_full, tr_vm = full_tr[:n_train], valid_tr[:n_train]
    va_full, va_am, va_mm, va_vm = full_tr[val_start:], tr_npz["attn_mask"][val_start:], tr_npz["miss_mask"][val_start:], valid_tr[val_start:]
    te_full, te_am, te_mm = te_npz["traj"] + te_npz["miss_label"], te_npz["attn_mask"], te_npz["miss_mask"]
    te_vm = (te_am | te_mm).astype(np.int64)

    mapper = SpatialGridMapper(cell_deg=cell_deg)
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

    print(f"\n=== TERI (VLDB 2023) | {city.upper()} n={n_train} vocab={mapper.num_vocab} ===", flush=True)
    set_seed(seed)
    bm = TERI(mapper.num_vocab).to(device)
    bm, bi = train_teri(bm, mapper, tr_g, tr_cn, tr_v, torch.ones(n_train, device=device), val_pack, device, tag=f"TERI-{city}-Base")
    br = evaluate_gpu_resident(bm, mapper, test_pack)
    print(f"[TERI-{city} BASE] TEST: {br}", flush=True)

    max_syn = int(round(n_train * 0.5))
    mae_th = max(120.0, bi["best_val_mae"] * 1.15)
    sg, scn, sv, gstats = generate_fast_gpu(bm, mapper, tr_g, tr_cn, tr_cd, tr_v, device, fidelity_control=True, tau=3, max_anchor_mae_m=mae_th, min_anchor_top_tau_rate=0.70, top_k=3, trials_per_traj=2, max_count=max_syn, seed=seed + 100)
    print(f"[TERI-{city} ST-RSI Gen] {gstats}", flush=True)

    set_seed(seed)
    rm = TERI(mapper.num_vocab).to(device)
    rm, ri = train_teri(rm, mapper, torch.cat([tr_g, sg]), torch.cat([tr_cn, scn]), torch.cat([tr_v, sv]), torch.cat([torch.ones(n_train, device=device), torch.full((len(sg),), 0.5, device=device)]), val_pack, device, tag=f"TERI-{city}-STRSI")
    rr = evaluate_gpu_resident(rm, mapper, test_pack)
    print(f"[TERI-{city} ST-RSI] TEST: {rr}", flush=True)

    nfg, nfcn, nfv, nfstats = generate_fast_gpu(bm, mapper, tr_g, tr_cn, tr_cd, tr_v, device, fidelity_control=False, top_k=5, trials_per_traj=2, max_count=len(sg), seed=seed + 200)
    set_seed(seed)
    nm = TERI(mapper.num_vocab).to(device)
    nm, ni = train_teri(nm, mapper, torch.cat([tr_g, nfg]), torch.cat([tr_cn, nfcn]), torch.cat([tr_v, nfv]), torch.cat([torch.ones(n_train, device=device), torch.full((len(nfg),), 0.5, device=device)]), val_pack, device, tag=f"TERI-{city}-NoFid")
    nr = evaluate_gpu_resident(nm, mapper, test_pack)
    print(f"[TERI-{city} NoFid] TEST: {nr}", flush=True)

    out = {"model": "TERI", "city": city, "n_train": n_train, "vocab": mapper.num_vocab, "base": {"train": bi, "test": br}, "st_rsi_retrain": {"train": ri, "test": rr, "gen": gstats}, "no_fidelity_retrain": {"train": ni, "test": nr, "gen": nfstats}}
    json.dump(out, open(f"{ROOT_DIR}/outputs/teri/teri_{city}_n{n_train}_s{seed}.json", "w"), indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=int, default=GPU)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    run_teri_city("chengdu", 2000, 0.001, args.gpu, args.seed)
    run_teri_city("porto", 2000, 0.002, args.gpu, args.seed)
