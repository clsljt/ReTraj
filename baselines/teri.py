"""TERI for trajectory recovery, with ReTraj synthesis."""
import copy
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import set_seed
from trajbert import evaluate_gpu_resident, haversine_m_torch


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


@torch.no_grad()
def generate_teri(model, mapper, rg, rcn, rcd, rv, device, fidelity_control=True, tau=5, max_anchor_mae_m=150.0, min_rate=0.65, top_k=5, max_count=1000, seed=42):
    """FIX: Same top_k=5 for BOTH arms + UNIFORM random sampling from fidelity-passing pool (eliminates center-bias!)."""
    set_seed(seed)
    model.eval()
    N, L = rg.shape
    centers_t = torch.tensor(mapper.id_centers, dtype=torch.float32, device=device)
    sg_l, scn_l, sv_l = [], [], []
    for _ in range(2):
        for st in range(0, N, 512):
            en = min(N, st + 512)
            fg, fcn, fcd, vm = rg[st:en], rcn[st:en], rcd[st:en], rv[st:en]
            B = fg.size(0)
            m1 = (torch.rand((B, L), device=device) < 0.5) & (vm == 1); m1[:, 0] = False
            a1 = ((vm == 1) & (~m1)).long()
            in_g1 = torch.where(a1 == 1, fg, torch.where(m1, torch.ones_like(fg), torch.zeros_like(fg)))
            in_c1 = fcn * a1.unsqueeze(-1).float()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gl1, pcn1 = model(in_g1, in_c1, a1, vm)
            gl1 = gl1.float(); gl1[:, :, 0:2] = -1e9
            tv, ti = torch.topk(gl1, k=top_k, dim=-1)
            pick = torch.multinomial(F.softmax(tv, dim=-1).view(-1, top_k), 1).view(B, L, 1)
            gen_g = ti.gather(-1, pick).squeeze(-1)
            cf_g = torch.where(m1, gen_g, fg)
            gdeg = centers_t[gen_g]
            pdeg1 = mapper.denormalize_coords_torch(pcn1.float())
            sdiff = haversine_m_torch(pdeg1[..., 0], pdeg1[..., 1], gdeg[..., 0], gdeg[..., 1])
            cdeg = torch.where((sdiff <= 250.0).unsqueeze(-1), pdeg1, gdeg)
            ccn = torch.stack([
                2.0 * (cdeg[..., 0] - mapper.lon_min) / max(1e-6, mapper.lon_max - mapper.lon_min) - 1.0,
                2.0 * (cdeg[..., 1] - mapper.lat_min) / max(1e-6, mapper.lat_max - mapper.lat_min) - 1.0,
            ], dim=-1)
            cf_cn = torch.where(m1.unsqueeze(-1), ccn, fcn)
            changed = (((cf_g != fg) & m1).float().sum(dim=-1) / m1.float().sum(dim=-1).clamp(min=1.0)) > 0.05

            if fidelity_control:
                a2 = m1.long(); m2 = (a1 == 1)
                in_g2 = torch.where(a2 == 1, cf_g, torch.where(m2, torch.ones_like(fg), torch.zeros_like(fg)))
                in_c2 = cf_cn * a2.unsqueeze(-1).float()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    gl2, pcn2 = model(in_g2, in_c2, a2, vm)
                gl2 = gl2.float(); gl2[:, :, 0:2] = -1e9
                ts2 = gl2.gather(-1, fg.unsqueeze(-1))
                rk2 = (gl2 > ts2).sum(dim=-1) + 1
                pdeg2 = mapper.denormalize_coords_torch(pcn2.float())
                err2 = haversine_m_torch(pdeg2[..., 0], pdeg2[..., 1], fcd[..., 0], fcd[..., 1])
                m2f = m2.float(); den = m2f.sum(dim=-1).clamp(min=1.0)
                amae = (err2 * m2f).sum(dim=-1) / den
                ttr = (((rk2 <= tau) & m2).float().sum(dim=-1)) / den
                acc = changed & (amae <= max_anchor_mae_m) & (ttr >= min_rate)
            else:
                acc = changed
            if acc.any():
                sg_l.append(cf_g[acc]); scn_l.append(cf_cn[acc]); sv_l.append(vm[acc])

    sg, scn, sv = torch.cat(sg_l), torch.cat(scn_l), torch.cat(sv_l)
    raw = len(sg)
    if len(sg) > max_count:
        # UNIFORM random sampling from fidelity-passing pool (preserves full spatial coverage!)
        idx = torch.randperm(len(sg), device=device)[:max_count]
        sg, scn, sv = sg[idx], scn[idx], sv[idx]
    return sg, scn, sv, {"raw_accepted": raw, "kept": int(len(sg))}
