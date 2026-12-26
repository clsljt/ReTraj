"""Augmentation baselines for trajectory generation (TrajGPT, VOLUNTEER) on Foursquare-NYC:
Base, Spatial-Jitter, Subtraj-Drop, TransGraph-Aug, Diffusion-Aug."""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # repo root
from retraj_paths import ROOT_DIR, DATA_DIR, GPU
import json
import time
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree
import torch
import torch.nn as nn
import torch.nn.functional as F

from run_trajgpt_geolife_rsi import TrajGPTVisit, evaluate_trajgpt_geolife, set_seed, train_trajgpt
from run_t4_generation_suite import VOLUNTEER, evaluate_volunteer, merge_gen_splits, train_volunteer
from run_t4_nyc_poi_gen import build_nyc_poi_tensors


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


def main():
    device = torch.device(f"cuda:{GPU}")
    t_all = time.time()
    tr, va, te, c_m, c_norm, num_vocab, meta = build_nyc_poi_tensors(
        f"{DATA_DIR}/nyc.pkl", win_len=32, stride=16, device=device
    )
    print(f"[DATA] {meta}", flush=True)

    N_tr = tr["reg"].size(0)
    n_syn_da = int(round(N_tr * 0.35))
    print(f"[DA] Generating 4 shared trajectory-native DA baselines (n_syn={n_syn_da})...", flush=True)
    da_pools = {}
    da_pools["Spatial-Jitter"], t1 = gen_spatial_jitter_geo(tr, c_m, c_norm, n_syn_da, seed=401)
    da_pools["Subtraj-Drop"], t2 = gen_subtraj_drop_geo(tr, n_syn_da, seed=402)
    da_pools["TransGraph-Aug"], t3 = gen_transgraph_geo(tr, c_norm, n_syn_da, seed=403)
    da_pools["DiffTraj-Aug"], t4 = gen_difftraj_geo(tr, c_norm, num_vocab, n_syn_da, T=60, epochs=40, seed=404)
    print(f"[DA] Done in {t1}/{t2}/{t3}/{t4}s", flush=True)

    results = {"meta": meta, "models": {}}

    for mname in ["TrajGPT", "VOLUNTEER"]:
        is_vol = (mname == "VOLUNTEER")
        print(f"\n==================== {mname} on Foursquare-NYC (POI) ====================", flush=True)
        mres = {}

        def make_model():
            if is_vol:
                return VOLUNTEER(num_vocab, d_model=256, d_latent=64, dropout=0.15).to(device)
            return TrajGPTVisit(num_vocab, d_model=256, nhead=4, num_layers=4, dropout=0.15).to(device)

        def fit(mod, tr_d, lr=1e-3, max_ep=70):
            if is_vol:
                return train_volunteer(mod, tr_d, va, c_m, c_norm, num_vocab, device,
                                       max_epochs=max_ep, batch_size=128, lr=lr, patience=10, eval_every=2)
            return train_trajgpt(mod, tr_d, va, c_m, c_norm, num_vocab, device,
                                 max_epochs=max_ep, batch_size=128, lr=lr, patience=10, eval_every=2)

        def eval_fn(mod):
            if is_vol:
                return evaluate_volunteer(mod, te, c_m, c_norm, num_vocab, device, gen_eval=True, seed=777)
            return evaluate_trajgpt_geolife(mod, te, c_m, c_norm, num_vocab, device, gen_eval=True, seed=777)

        base_lr = 1.5e-3 if is_vol else 1e-3

        # 1. Base
        set_seed(42)
        base_model = make_model()
        base_model, tr_info = fit(base_model, tr, lr=base_lr, max_ep=70)
        base_ev = eval_fn(base_model)
        mres["Base"] = {**base_ev, **tr_info}
        print(f"[{mname}] Base: MeanJSD={base_ev['mean_jsd']:.5f} (Loc={base_ev['loc_jsd']:.5f}, Dist={base_ev['dist_jsd']:.5f}, Rad={base_ev['rad_jsd']:.5f}, Dur={base_ev['dur_jsd']:.5f}) NLL={base_ev['nll']:.4f}", flush=True)

        # 2. 4 DA Baselines
        for bname, syn_d in da_pools.items():
            set_seed(42)
            mod = make_model()
            aug_tr = merge_gen_splits(tr, syn_d, w_syn=0.5)
            mod, ti = fit(mod, aug_tr, lr=base_lr, max_ep=70)
            ev = eval_fn(mod)
            mres[bname] = {**ev, **ti}
            print(f"[{mname}] +{bname}: MeanJSD={ev['mean_jsd']:.5f} (Loc={ev['loc_jsd']:.5f}, Dist={ev['dist_jsd']:.5f}, Rad={ev['rad_jsd']:.5f}, Dur={ev['dur_jsd']:.5f})", flush=True)

        results["models"][mname] = mres

    out_path = f"{ROOT_DIR}/outputs/paper_suite/da_baselines_generation_nyc.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[DONE] Saved to {out_path} in {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
