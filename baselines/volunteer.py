"""VOLUNTEER for trajectory generation."""
import copy
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import set_seed
from trajgpt import jsd_from_hist, nucleus_sample


class VOLUNTEER(nn.Module):
    """KDD 2023 Two-Level VAE + Decoupled Travel/Stay Temporal Point Process Decoder."""
    def __init__(self, num_vocab, d_model=256, d_latent=64, dropout=0.15):
        super().__init__()
        self.num_vocab = num_vocab
        self.d_latent = d_latent
        self.reg_emb = nn.Embedding(num_vocab, d_model, padding_idx=0)
        self.feat_proj = nn.Linear(6, d_model)

        self.enc_gru = nn.GRU(d_model, d_model // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
        self.mu_head = nn.Linear(d_model, d_latent)
        self.logvar_head = nn.Linear(d_model, d_latent)

        self.z_proj = nn.Linear(d_latent, d_model)
        self.dec_gru = nn.GRU(d_model, d_model, num_layers=2, batch_first=True, dropout=dropout)
        self.norm = nn.LayerNorm(d_model)
        self.reg_head = nn.Linear(d_model, num_vocab)
        self.trav_head = nn.Sequential(nn.Linear(d_model * 2, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))
        self.stay_head = nn.Sequential(nn.Linear(d_model * 2, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))

    def _embed(self, reg, xy, lt, ls, hd):
        feats = torch.cat([
            xy, lt.unsqueeze(-1), ls.unsqueeze(-1),
            torch.sin(hd).unsqueeze(-1), torch.cos(hd).unsqueeze(-1)
        ], dim=-1)
        return self.reg_emb(reg) + self.feat_proj(feats)

    def encode_posterior(self, reg, xy, lt, ls, hd, vm):
        x = self._embed(reg, xy, lt, ls, hd)
        h, _ = self.enc_gru(x)
        m = vm.unsqueeze(-1).float()
        pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        mu = self.mu_head(pooled)
        logvar = self.logvar_head(pooled).clamp(-6.0, 2.0)
        return mu, logvar

    def forward(self, reg, xy, lt, ls, hd, vm, tgt_reg=None, z=None):
        if z is None:
            mu, logvar = self.encode_posterior(reg, xy, lt, ls, hd, vm)
            z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu) if self.training else mu
        else:
            mu = logvar = None

        x = self._embed(reg, xy, lt, ls, hd) + self.z_proj(z).unsqueeze(1)
        h, _ = self.dec_gru(x)
        h = self.norm(h)
        r_logits = self.reg_head(h)
        if tgt_reg is not None:
            cat = torch.cat([h, self.reg_emb(tgt_reg)], dim=-1)
            p_lt = F.softplus(self.trav_head(cat).squeeze(-1))
            p_ls = F.softplus(self.stay_head(cat).squeeze(-1))
            return r_logits, p_lt, p_ls, mu, logvar
        return r_logits, h


@torch.no_grad()
def evaluate_volunteer(model, sp, c_m, c_norm, num_vocab, device, gen_eval=True, seed=777):
    model.eval()
    N = sp["reg"].size(0)
    tot_nll = 0.0
    s1 = s5 = tot_tok = 0
    for s in range(0, N, 256):
        e = min(N, s + 256)
        reg, xy, lt, ls, hd, vm = sp["reg"][s:e], sp["xy"][s:e], sp["log_trav"][s:e], sp["log_stay"][s:e], sp["hod"][s:e], sp["vm"][s:e]
        in_r, tg_r = reg[:, :-1], reg[:, 1:]
        in_xy, in_lt, in_ls, in_hd, in_v, tg_v = xy[:, :-1], lt[:, :-1], ls[:, :-1], hd[:, :-1], vm[:, :-1], vm[:, 1:]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z0 = torch.zeros((in_r.size(0), model.d_latent), device=device)
            r_logits, _, _, _, _ = model(in_r, in_xy, in_lt, in_ls, in_hd, in_v, tgt_reg=tg_r, z=z0)
        r_logits = r_logits.float()
        r_logits[:, :, 0:2] = -1e9
        m = (tg_v == 1) & (tg_r >= 2)
        if not m.any():
            continue
        lm, tr = r_logits[m], tg_r[m]
        tot_nll += float(F.cross_entropy(lm, tr, reduction="sum").item())
        ts = lm.gather(1, tr.unsqueeze(1))
        ranks = (lm > ts).sum(dim=-1) + 1
        s1 += int((ranks <= 1).sum().item())
        s5 += int((ranks <= 5).sum().item())
        tot_tok += int(m.sum().item())

    out = {"nll": round(tot_nll / max(1, tot_tok), 4), "acc@1": round(s1 / max(1, tot_tok), 4), "acc@5": round(s5 / max(1, tot_tok), 4)}
    if not gen_eval:
        return out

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

    mu_p, lv_p = model.encode_posterior(g_reg[:, :pref_len], g_xy[:, :pref_len], g_lt[:, :pref_len], g_ls[:, :pref_len], g_hd[:, :pref_len], g_vm[:, :pref_len])
    z = mu_p + 0.5 * torch.exp(0.5 * lv_p) * torch.randn_like(mu_p)

    for step in range(pref_len, tot_len):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            r_logits, h = model(g_reg[:, :step], g_xy[:, :step], g_lt[:, :step], g_ls[:, :step], g_hd[:, :step], g_vm[:, :step], z=z)
        last_logits = r_logits[:, -1, :].float()
        last_logits[:, 0:2] = -1e9
        nxt_r = nucleus_sample(last_logits, top_p=0.90, temperature=1.0)
        cat = torch.cat([h[:, -1, :].float(), model.reg_emb(nxt_r).float()], dim=-1)
        p_lt = F.softplus(model.trav_head(cat).squeeze(-1)).clamp(0.0, 8.5)
        p_ls = F.softplus(model.stay_head(cat).squeeze(-1)).clamp(0.0, 8.5)
        dt_min = torch.expm1(p_lt) + torch.expm1(g_ls[:, step - 1])
        nxt_hd = (g_hd[:, step - 1] + (dt_min / 1440.0) * 2.0 * math.pi) % (2.0 * math.pi)
        g_reg[:, step], g_xy[:, step], g_lt[:, step], g_ls[:, step], g_hd[:, step] = nxt_r, c_norm[nxt_r], p_lt, p_ls, nxt_hd

    real_r = sp["reg"][idx, pref_len:tot_len].cpu().numpy()
    gen_r = g_reg[:, pref_len:tot_len].cpu().numpy()
    real_ls = sp["log_stay"][idx, pref_len:tot_len].cpu().numpy()
    gen_ls = g_ls[:, pref_len:tot_len].cpu().numpy()
    cm_np = c_m.cpu().numpy()

    loc_jsd = jsd_from_hist(np.bincount(real_r.ravel(), minlength=num_vocab)[2:], np.bincount(gen_r.ravel(), minlength=num_vocab)[2:])
    d_bins = np.linspace(0.0, np.log1p(50000.0), 31)
    dist_jsd = jsd_from_hist(
        np.histogram(np.log1p(np.linalg.norm(cm_np[real_r][:, 1:] - cm_np[real_r][:, :-1], axis=-1).ravel()), bins=d_bins)[0],
        np.histogram(np.log1p(np.linalg.norm(cm_np[gen_r][:, 1:] - cm_np[gen_r][:, :-1], axis=-1).ravel()), bins=d_bins)[0],
    )
    rg_bins = np.linspace(0.0, np.log1p(50000.0), 26)
    def rog(a):
        pts = cm_np[a]
        return np.log1p(np.sqrt(((pts - pts.mean(axis=1, keepdims=True)) ** 2).sum(axis=-1).mean(axis=-1)))
    rad_jsd = jsd_from_hist(np.histogram(rog(real_r), bins=rg_bins)[0], np.histogram(rog(gen_r), bins=rg_bins)[0])
    dur_bins = np.linspace(0.0, 8.5, 26)
    dur_jsd = jsd_from_hist(np.histogram(real_ls.ravel(), bins=dur_bins)[0], np.histogram(gen_ls.ravel(), bins=dur_bins)[0])

    out.update({
        "loc_jsd": round(loc_jsd, 5), "dist_jsd": round(dist_jsd, 5),
        "rad_jsd": round(rad_jsd, 5), "dur_jsd": round(dur_jsd, 5),
        "mean_jsd": round((loc_jsd + dist_jsd + rad_jsd + dur_jsd) / 4.0, 5),
    })
    return out


def train_volunteer(model, tr_sp, va_sp, c_m, c_norm, num_vocab, device,
                    max_epochs=100, batch_size=64, lr=1.5e-3, patience=12, eval_every=2, beta_kl=0.05):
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
            reg, xy, lt, ls, hd, vm, w = (
                tr_sp["reg"][idx], tr_sp["xy"][idx], tr_sp["log_trav"][idx],
                tr_sp["log_stay"][idx], tr_sp["hod"][idx], tr_sp["vm"][idx], tr_sp["w"][idx]
            )
            in_r, tg_r = reg[:, :-1], reg[:, 1:]
            in_xy, in_lt, in_ls, in_hd, in_v, tg_v = xy[:, :-1], lt[:, :-1], ls[:, :-1], hd[:, :-1], vm[:, :-1], vm[:, 1:]
            tg_lt, tg_ls = lt[:, 1:], ls[:, 1:]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                r_logits, p_lt, p_ls, mu, logvar = model(in_r, in_xy, in_lt, in_ls, in_hd, in_v, tgt_reg=tg_r)
                ce = F.cross_entropy(r_logits.float().view(-1, num_vocab), tg_r.reshape(-1), ignore_index=0, reduction="none").view_as(tg_r)
                l_trv = F.smooth_l1_loss(p_lt.float(), tg_lt, reduction="none")
                l_sty = F.smooth_l1_loss(p_ls.float(), tg_ls, reduction="none")
                w_m = ((tg_v == 1) & (tg_r >= 2)).float() * w.unsqueeze(1)
                rec_loss = ((ce + 0.3 * l_trv + 0.3 * l_sty) * w_m).sum() / w_m.sum().clamp(min=1.0)
                kl = -0.5 * torch.mean(1.0 + logvar.float() - mu.float().pow(2) - logvar.float().exp())
                loss = rec_loss + beta_kl * kl
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if ep == 1 or ep % eval_every == 0 or ep == max_epochs:
            vr = evaluate_volunteer(model, va_sp, c_m, c_norm, num_vocab, device, gen_eval=False)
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
