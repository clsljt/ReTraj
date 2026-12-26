import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # repo root
from retraj_paths import ROOT_DIR, DATA_DIR, GPU
import copy
import json
import math
import os
import sys
import time
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree
import torch
import torch.nn as nn
import torch.nn.functional as F

from run_trajgpt_geolife_rsi import (
    TrajGPTVisit,
    build_geolife_tensors,
    evaluate_trajgpt_geolife,
    jsd_from_hist,
    nucleus_sample,
    set_seed,
    train_trajgpt,
)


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


def gen_spatial_jitter_geo(tr, c_m, c_norm, n_syn, sub_prob=0.20, seed=401):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    cm_np = c_m.cpu().numpy()
    tree = cKDTree(cm_np[2:])
    _, nn_idx = tree.query(cm_np[2:], k=min(6, len(cm_np) - 2))
    nn_idx = nn_idx + 2

    N = tr["reg"].size(0)
    idx = torch.tensor(rng.choice(N, size=n_syn, replace=False), dtype=torch.long, device=tr["reg"].device)
    reg = tr["reg"][idx].cpu().numpy().copy()
    vm = tr["vm"][idx].cpu().numpy()
    for i in range(n_syn):
        L_i = int(vm[i].sum())
        for t in range(L_i):
            if rng.random() < sub_prob and reg[i, t] >= 2:
                cand = nn_idx[int(reg[i, t]) - 2, 1:]
                reg[i, t] = int(cand[rng.integers(0, len(cand))])
    dev = tr["reg"].device
    reg_t = torch.tensor(reg, dtype=torch.long, device=dev)
    lt = (tr["log_trav"][idx] + torch.randn_like(tr["log_trav"][idx]) * 0.15).clamp(0.0, 8.5)
    ls = (tr["log_stay"][idx] + torch.randn_like(tr["log_stay"][idx]) * 0.15).clamp(0.0, 8.5)
    return {
        "reg": reg_t, "xy": c_norm[reg_t], "log_trav": lt, "log_stay": ls,
        "hod": tr["hod"][idx].clone(), "vm": tr["vm"][idx].clone(),
    }, round(time.time() - t0, 2)


def gen_subtraj_drop_geo(tr, n_syn, drop_prob=0.20, seed=402):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    N, L = tr["reg"].shape
    idx = torch.tensor(rng.choice(N, size=n_syn, replace=False), dtype=torch.long, device=tr["reg"].device)
    reg = tr["reg"][idx].cpu().numpy().copy()
    xy = tr["xy"][idx].cpu().numpy().copy()
    lt = tr["log_trav"][idx].cpu().numpy().copy()
    ls = tr["log_stay"][idx].cpu().numpy().copy()
    hd = tr["hod"][idx].cpu().numpy().copy()
    vm = tr["vm"][idx].cpu().numpy().copy()

    for i in range(n_syn):
        L_i = int(vm[i].sum())
        if L_i < 8:
            continue
        keep = [0] + [k for k in range(1, L_i) if rng.random() > drop_prob]
        nL = len(keep)
        pad = L - nL
        reg[i] = [reg[i, k] for k in keep] + [0] * pad
        xy[i] = np.vstack([xy[i, keep], np.zeros((pad, 2), dtype=np.float32)])
        lt[i] = np.concatenate([lt[i, keep], np.zeros(pad, dtype=np.float32)])
        ls[i] = np.concatenate([ls[i, keep], np.zeros(pad, dtype=np.float32)])
        hd[i] = np.concatenate([hd[i, keep], np.zeros(pad, dtype=np.float32)])
        vm[i] = [1] * nL + [0] * pad
    dev = tr["reg"].device
    return {
        "reg": torch.tensor(reg, dtype=torch.long, device=dev),
        "xy": torch.tensor(xy, dtype=torch.float32, device=dev),
        "log_trav": torch.tensor(lt, dtype=torch.float32, device=dev),
        "log_stay": torch.tensor(ls, dtype=torch.float32, device=dev),
        "hod": torch.tensor(hd, dtype=torch.float32, device=dev),
        "vm": torch.tensor(vm, dtype=torch.long, device=dev),
    }, round(time.time() - t0, 2)


def gen_transgraph_geo(tr, c_norm, n_syn, seed=403):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    reg_all = tr["reg"].cpu().numpy()
    vm_all = tr["vm"].cpu().numpy()
    trans = defaultdict(lambda: defaultdict(int))
    for i in range(len(reg_all)):
        L_i = int(vm_all[i].sum())
        for t in range(L_i - 1):
            u, v = int(reg_all[i, t]), int(reg_all[i, t + 1])
            if u >= 2 and v >= 2:
                trans[u][v] += 1
    trans_probs = {
        u: (np.array(list(d.keys()), dtype=np.int64), np.array(list(d.values()), dtype=np.float64) / sum(d.values()))
        for u, d in trans.items()
    }

    N = len(reg_all)
    idx = torch.tensor(rng.choice(N, size=n_syn, replace=False), dtype=torch.long, device=tr["reg"].device)
    reg = tr["reg"][idx].cpu().numpy().copy()
    vm = tr["vm"][idx].cpu().numpy()
    for i in range(n_syn):
        L_i = int(vm[i].sum())
        if L_i < 16:
            continue
        pref = L_i // 2
        cur = int(reg[i, pref - 1])
        for t in range(pref, L_i):
            if cur in trans_probs:
                ks, ps = trans_probs[cur]
                nxt = int(rng.choice(ks, p=ps))
                reg[i, t] = nxt
                cur = nxt
            else:
                cur = int(reg[i, t])
    dev = tr["reg"].device
    reg_t = torch.tensor(reg, dtype=torch.long, device=dev)
    return {
        "reg": reg_t, "xy": c_norm[reg_t], "log_trav": tr["log_trav"][idx].clone(),
        "log_stay": tr["log_stay"][idx].clone(), "hod": tr["hod"][idx].clone(), "vm": tr["vm"][idx].clone(),
    }, round(time.time() - t0, 2)


class DiffTrajGeo(nn.Module):
    def __init__(self, num_vocab, d_emb=64):
        super().__init__()
        self.emb = nn.Embedding(num_vocab, d_emb, padding_idx=0)
        self.t_emb = nn.Sequential(nn.Linear(1, d_emb), nn.SiLU(), nn.Linear(d_emb, d_emb))
        self.net = nn.Sequential(
            nn.Conv1d(d_emb, d_emb * 2, 3, padding=1), nn.SiLU(),
            nn.Conv1d(d_emb * 2, d_emb * 2, 3, padding=1), nn.SiLU(),
            nn.Conv1d(d_emb * 2, d_emb, 3, padding=1),
        )

    def forward(self, x_emb, t_norm):
        te = self.t_emb(t_norm.unsqueeze(-1)).unsqueeze(1)
        return self.net((x_emb + te).transpose(1, 2)).transpose(1, 2)


def gen_difftraj_geo(tr, c_norm, num_vocab, n_syn, T=60, epochs=50, seed=404):
    t0 = time.time()
    set_seed(seed)
    dev = tr["reg"].device
    N, L = tr["reg"].shape
    betas = torch.linspace(1e-4, 0.02, T, device=dev)
    alphas = 1.0 - betas
    abar = torch.cumprod(alphas, dim=0)

    net = DiffTrajGeo(num_vocab, d_emb=64).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
    net.train()
    for _ in range(epochs):
        perm = torch.randperm(N, device=dev)
        for s in range(0, N, 128):
            idx = perm[s : s + 128]
            vm = tr["vm"][idx].unsqueeze(-1).float()
            x0 = F.normalize(net.emb(tr["reg"][idx]), dim=-1) * vm
            t = torch.randint(0, T, (len(idx),), device=dev)
            eps = torch.randn_like(x0) * vm
            a_t = abar[t].view(-1, 1, 1)
            xt = torch.sqrt(a_t) * x0 + torch.sqrt(1.0 - a_t) * eps
            pred = net(xt * vm, t.float() / T)
            loss = ((pred - eps) ** 2 * vm).sum() / vm.sum().clamp(min=1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    net.eval()
    idx = torch.randperm(N, device=dev)[:n_syn]
    vm_i = tr["vm"][idx].clone()
    vm = vm_i.unsqueeze(-1).float()
    t_start = T // 2
    with torch.no_grad():
        x0 = F.normalize(net.emb(tr["reg"][idx]), dim=-1) * vm
        x = (torch.sqrt(abar[t_start]) * x0 + torch.sqrt(1.0 - abar[t_start]) * torch.randn_like(x0)) * vm
        for step in reversed(range(t_start + 1)):
            t_in = torch.full((n_syn,), step / T, device=dev)
            eps_hat = net(x * vm, t_in)
            a_t, ab_t, b_t = alphas[step], abar[step], betas[step]
            mean = (1.0 / torch.sqrt(a_t)) * (x - ((1.0 - a_t) / torch.sqrt(1.0 - ab_t)) * eps_hat)
            x = (mean + (torch.sqrt(b_t) * torch.randn_like(x) if step > 0 else 0.0)) * vm
        table = F.normalize(net.emb.weight[2:], dim=-1)
        xb = F.normalize(x, dim=-1)
        ids = torch.matmul(xb, table.t()).argmax(dim=-1) + 2
        new_reg = ids * vm_i
    return {
        "reg": new_reg, "xy": c_norm[new_reg], "log_trav": tr["log_trav"][idx].clone(),
        "log_stay": tr["log_stay"][idx].clone(), "hod": tr["hod"][idx].clone(), "vm": vm_i,
    }, round(time.time() - t0, 2)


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


@torch.no_grad()
def generate_volunteer_rsi(model, pool, c_m, c_norm, device, fidelity_control=True, max_alpha=0.35, w_syn=0.5, v_max_kmh=120.0, tau=20, seed=100):
    set_seed(seed)
    model.eval()
    N, L = pool["reg"].shape
    target_n = int(round(N * max_alpha))
    n_trials = min(N * 2, target_n * 3)
    idx = torch.randint(0, N, (n_trials,), device=device)

    g_reg, g_xy, g_lt, g_ls, g_hd, g_vm = (
        pool["reg"][idx].clone(), pool["xy"][idx].clone(), pool["log_trav"][idx].clone(),
        pool["log_stay"][idx].clone(), pool["hod"][idx].clone(), pool["vm"][idx].clone()
    )
    pref_len, gen_end = 24, min(L, 48)
    valid_mask = (g_vm.sum(dim=1) >= gen_end)
    g_reg, g_xy, g_lt, g_ls, g_hd, g_vm = g_reg[valid_mask], g_xy[valid_mask], g_lt[valid_mask], g_ls[valid_mask], g_hd[valid_mask], g_vm[valid_mask]
    real_suffix = g_reg[:, pref_len:gen_end].clone()

    M = g_reg.size(0)
    mu_p, lv_p = model.encode_posterior(g_reg[:, :pref_len], g_xy[:, :pref_len], g_lt[:, :pref_len], g_ls[:, :pref_len], g_hd[:, :pref_len], g_vm[:, :pref_len])
    z = mu_p + 0.5 * torch.exp(0.5 * lv_p) * torch.randn_like(mu_p)

    passed = torch.ones(M, dtype=torch.bool, device=device)
    consec_same = torch.zeros(M, dtype=torch.long, device=device)
    any_future_hit = torch.zeros(M, dtype=torch.bool, device=device)

    for step in range(pref_len, gen_end):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            r_logits, h = model(g_reg[:, :step], g_xy[:, :step], g_lt[:, :step], g_ls[:, :step], g_hd[:, :step], g_vm[:, :step], z=z)
        last_logits = r_logits[:, -1, :].float()
        last_logits[:, 0:2] = -1e9
        nxt_r = nucleus_sample(last_logits, top_p=0.90, temperature=1.0)
        cat = torch.cat([h[:, -1, :].float(), model.reg_emb(nxt_r).float()], dim=-1)
        p_lt = F.softplus(model.trav_head(cat).squeeze(-1)).clamp(0.0, 8.5)
        p_ls = F.softplus(model.stay_head(cat).squeeze(-1)).clamp(0.0, 8.5)

        if fidelity_control:
            dist_m = torch.norm(c_m[nxt_r] - c_m[g_reg[:, step - 1]], dim=-1)
            trav_h = torch.expm1(p_lt).clamp(min=0.5) / 60.0
            passed &= ~(((dist_m / 1000.0) / trav_h > v_max_kmh) & (dist_m > 5000.0))
            consec_same = torch.where(nxt_r == g_reg[:, step - 1], consec_same + 1, torch.zeros_like(consec_same))
            passed &= (consec_same <= 6)
            topk_ids = torch.topk(last_logits, k=tau, dim=-1).indices
            any_future_hit |= (topk_ids.unsqueeze(2) == real_suffix.unsqueeze(1)).any(dim=2).any(dim=1)

        dt_min = torch.expm1(p_lt) + torch.expm1(g_ls[:, step - 1])
        nxt_hd = (g_hd[:, step - 1] + (dt_min / 1440.0) * 2.0 * math.pi) % (2.0 * math.pi)
        g_reg[:, step], g_xy[:, step], g_lt[:, step], g_ls[:, step], g_hd[:, step] = nxt_r, c_norm[nxt_r], p_lt, p_ls, nxt_hd

    keep_idx = torch.where(passed & any_future_hit)[0] if fidelity_control else torch.arange(M, device=device)
    if len(keep_idx) > target_n:
        keep_idx = keep_idx[torch.randperm(len(keep_idx), device=device)[:target_n]]
    return {
        "reg": torch.cat([pool["reg"], g_reg[keep_idx]]),
        "xy": torch.cat([pool["xy"], g_xy[keep_idx]]),
        "log_trav": torch.cat([pool["log_trav"], g_lt[keep_idx]]),
        "log_stay": torch.cat([pool["log_stay"], g_ls[keep_idx]]),
        "hod": torch.cat([pool["hod"], g_hd[keep_idx]]),
        "vm": torch.cat([pool["vm"], g_vm[keep_idx]]),
        "w": torch.cat([pool["w"], torch.full((len(keep_idx),), w_syn, device=device)]),
    }, {"raw_trials": int(M), "kept": int(len(keep_idx))}


def main():
    t0 = time.time()
    device = torch.device(f"cuda:{GPU}")
    splits, num_vocab, c_m, c_norm = build_geolife_tensors(f"{DATA_DIR}/geolife_trajgpt", win_len=64, stride=16, device=device)
    tr = splits["train"]
    n_syn = int(round(len(tr["reg"]) * 0.5))

    out = {"dataset": "geolife_trajgpt", "gen_time_sec": {}, "trajgpt_da": {}, "volunteer_da": {}, "volunteer_6iter": {}}

    print("\n=== [1] Generating 4 Shared GeoLife Trajectory DA Baselines ===", flush=True)
    da_sets = {
        "spatial_jitter": gen_spatial_jitter_geo(tr, c_m, c_norm, n_syn, seed=401),
        "subtraj_drop": gen_subtraj_drop_geo(tr, n_syn, seed=402),
        "transgraph_aug": gen_transgraph_geo(tr, c_norm, n_syn, seed=403),
        "difftraj_aug": gen_difftraj_geo(tr, c_norm, num_vocab, n_syn, T=60, epochs=50, seed=404),
    }

    for name, (syn, gsec) in da_sets.items():
        out["gen_time_sec"][name] = gsec
        comb = merge_gen_splits(tr, syn, w_syn=0.5)
        set_seed(42)
        m1 = TrajGPTVisit(num_vocab, max_len=64).to(device)
        m1, _ = train_trajgpt(m1, comb, splits["val"], c_m, c_norm, num_vocab, device)
        r1 = evaluate_trajgpt_geolife(m1, splits["test"], c_m, c_norm, num_vocab, device, gen_eval=True, seed=777)
        out["trajgpt_da"][name] = r1
        print(f"  [TrajGPT+{name:14s}] Loc={r1['loc_jsd']:.5f} Dist={r1['dist_jsd']:.5f} Rad={r1['rad_jsd']:.5f} Dur={r1['dur_jsd']:.5f} MeanJSD={r1['mean_jsd']:.5f}", flush=True)

        set_seed(42)
        m2 = VOLUNTEER(num_vocab).to(device)
        m2, _ = train_volunteer(m2, comb, splits["val"], c_m, c_norm, num_vocab, device)
        r2 = evaluate_volunteer(m2, splits["test"], c_m, c_norm, num_vocab, device, gen_eval=True, seed=777)
        out["volunteer_da"][name] = r2
        print(f"  [VOLUNT +{name:14s}] Loc={r2['loc_jsd']:.5f} Dist={r2['dist_jsd']:.5f} Rad={r2['rad_jsd']:.5f} Dur={r2['dur_jsd']:.5f} MeanJSD={r2['mean_jsd']:.5f}", flush=True)

    print("\n=== [2] VOLUNTEER (KDD 23) 6-Iter ST-RSI vs No-Fidelity ===", flush=True)
    set_seed(42)
    bm = VOLUNTEER(num_vocab).to(device)
    bm, _ = train_volunteer(bm, tr, splits["val"], c_m, c_norm, num_vocab, device)
    bte = evaluate_volunteer(bm, splits["test"], c_m, c_norm, num_vocab, device, gen_eval=True, seed=777)
    print(f"  [VOLUNTEER Base] Loc={bte['loc_jsd']:.5f} Dist={bte['dist_jsd']:.5f} Rad={bte['rad_jsd']:.5f} Dur={bte['dur_jsd']:.5f} MeanJSD={bte['mean_jsd']:.5f}", flush=True)
    out["volunteer_6iter"] = {
        "st_rsi": [{"iter": 0, "n": len(tr["reg"]), "test": bte}],
        "no_fidelity": [{"iter": 0, "n": len(tr["reg"]), "test": bte}],
    }
    for arm, use_f in [("st_rsi", True), ("no_fidelity", False)]:
        cm = copy.deepcopy(bm)
        pool = {k: v.clone() for k, v in tr.items()}
        for it in range(1, 7):
            pool, gst = generate_volunteer_rsi(cm, pool, c_m, c_norm, device, fidelity_control=use_f, max_alpha=0.35, w_syn=0.5, v_max_kmh=120.0, tau=20, seed=42 + it * 100 + (0 if use_f else 50))
            set_seed(42 + it)
            nm = VOLUNTEER(num_vocab).to(device)
            nm, _ = train_volunteer(nm, pool, splits["val"], c_m, c_norm, num_vocab, device)
            te_i = evaluate_volunteer(nm, splits["test"], c_m, c_norm, num_vocab, device, gen_eval=True, seed=777)
            out["volunteer_6iter"][arm].append({"iter": it, "n": len(pool["reg"]), "gen": gst, "test": te_i})
            cm = nm
            print(f"  [VOLUNTEER {arm:11s} It{it}] N={len(pool['reg']):4d} | Loc={te_i['loc_jsd']:.5f} Dist={te_i['dist_jsd']:.5f} Rad={te_i['rad_jsd']:.5f} Dur={te_i['dur_jsd']:.5f} MeanJSD={te_i['mean_jsd']:.5f}", flush=True)

    out["elapsed_sec"] = round(time.time() - t0, 1)
    out_path = f"{ROOT_DIR}/outputs/paper_suite/task4_generation_geolife_full.json"
    json.dump(out, open(out_path, "w"), indent=2)
    print(f"Saved -> {out_path} in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
