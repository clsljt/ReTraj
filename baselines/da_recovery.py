import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # repo root
from retraj_paths import ROOT_DIR, GPU
import json
import math
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


from run_trajbert_rsi import SpatialGridMapper, set_seed
from run_recovery_screen import build_model
from run_recovery_fast import evaluate_gpu_resident, train_fast_gpu
from run_paper_ablations import load_chengdu
from run_teri_rsi import TERI, train_teri


def compute_apen_and_density(grids_tensor, valid_tensor, num_vocab, max_seqs=1000):
    """Approximate Entropy (ApEn' = 1/ApEn as in RSIR App. G, m=2, r=0) + transition density."""
    arr = grids_tensor[:max_seqs].cpu().numpy()
    vm = valid_tensor[:max_seqs].cpu().numpy()
    apens = []
    uniq_transitions = set()
    tot_pts = 0
    for i in range(len(arr)):
        seq = arr[i][vm[i] == 1]
        n = len(seq)
        tot_pts += n
        for t in range(n - 1):
            uniq_transitions.add((int(seq[t]), int(seq[t + 1])))
        if n < 5:
            continue
        # m=2, r=0 Chebyshev exact match
        def phi(m):
            vecs = np.lib.stride_tricks.sliding_window_view(seq, m)
            k = len(vecs)
            # pairwise exact match
            matches = (vecs[:, None, :] == vecs[None, :, :]).all(axis=-1).sum(axis=-1)
            return float(np.mean(np.log(matches / k)))
        ap = max(1e-6, phi(2) - phi(3))
        apens.append(ap)
    density = len(uniq_transitions) / max(1, num_vocab * num_vocab)
    return {
        "n_seqs": int(len(grids_tensor)),
        "total_points": int(valid_tensor.sum().item()),
        "unique_transitions": int(len(uniq_transitions)),
        "transition_density": round(float(density), 8),
        "apen_mean": round(float(np.mean(apens)) if apens else 0.0, 4),
    }


def gen_spatial_jitter(tr_g, tr_cn, tr_v, mapper, n_syn=1000, sigma=0.008, seed=101):
    t0 = time.time()
    set_seed(seed)
    N = tr_g.size(0)
    idx = torch.randperm(N, device=tr_g.device)[:n_syn]
    scn = (tr_cn[idx] + torch.randn_like(tr_cn[idx]) * sigma).clamp(-1.0, 1.0)
    sv = tr_v[idx].clone()
    scn = scn * sv.unsqueeze(-1).float()
    # Re-encode grids from perturbed coordinates
    scd_deg = mapper.denormalize_coords_torch(scn).cpu().numpy()  # (B, L, 2)
    scd_t = np.transpose(scd_deg, (0, 2, 1))
    sg_np = mapper.encode_grids(scd_t, sv.cpu().numpy())
    sg = torch.tensor(sg_np, dtype=torch.long, device=tr_g.device)
    return sg, scn, sv, round(time.time() - t0, 2)


def gen_subtraj_detour(tr_g, tr_cn, tr_v, n_syn=1000, swap_ratio=0.20, seed=102):
    t0 = time.time()
    set_seed(seed)
    N = tr_g.size(0)
    idx = torch.randperm(N, device=tr_g.device)[:n_syn]
    sg = tr_g[idx].clone()
    scn = tr_cn[idx].clone()
    sv = tr_v[idx].clone()
    for i in range(n_syn):
        L_i = int(sv[i].sum().item())
        if L_i >= 4:
            n_swaps = max(1, int((L_i - 2) * swap_ratio))
            for _ in range(n_swaps):
                p = torch.randint(1, L_i - 1, (1,)).item()
                sg[i, p], sg[i, p + 1] = sg[i, p + 1].clone(), sg[i, p].clone()
                scn[i, p], scn[i, p + 1] = scn[i, p + 1].clone(), scn[i, p].clone()
    return sg, scn, sv, round(time.time() - t0, 2)


def gen_transgraph_aug(tr_g, tr_cn, tr_v, n_syn=1000, seed=103):
    """Global first-order grid transition graph P(g_{t+1} | g_t) trajectory completion/detour."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    g_np = tr_g.cpu().numpy()
    cn_np = tr_cn.cpu().numpy()
    v_np = tr_v.cpu().numpy()

    trans = defaultdict(lambda: defaultdict(int))
    grid_coords = defaultdict(list)
    for i in range(len(g_np)):
        L_i = int(v_np[i].sum())
        for t in range(L_i):
            g0 = int(g_np[i, t])
            grid_coords[g0].append(cn_np[i, t])
            if t + 1 < L_i:
                g1 = int(g_np[i, t + 1])
                trans[g0][g1] += 1

    grid_mean = {g: np.mean(cs, axis=0) for g, cs in grid_coords.items()}
    trans_probs = {}
    for g0, nxt_dict in trans.items():
        keys = np.array(list(nxt_dict.keys()), dtype=np.int64)
        cnts = np.array(list(nxt_dict.values()), dtype=np.float64)
        trans_probs[g0] = (keys, cnts / cnts.sum())

    idx = rng.choice(len(g_np), size=n_syn, replace=False)
    sg = g_np[idx].copy()
    scn = cn_np[idx].copy()
    sv = v_np[idx].copy()
    for i in range(n_syn):
        L_i = int(sv[i].sum())
        if L_i < 4:
            continue
        # Keep prefix (first 30%) and sample rest via Markov transition graph (TAU-style)
        start_t = max(1, int(L_i * 0.3))
        cur_g = int(sg[i, start_t - 1])
        for t in range(start_t, L_i):
            if cur_g in trans_probs and rng.random() < 0.7:
                keys, probs = trans_probs[cur_g]
                nxt_g = int(rng.choice(keys, p=probs))
                sg[i, t] = nxt_g
                if nxt_g in grid_mean:
                    scn[i, t] = grid_mean[nxt_g]
                cur_g = nxt_g
            else:
                cur_g = int(sg[i, t])

    dev = tr_g.device
    return (
        torch.tensor(sg, dtype=torch.long, device=dev),
        torch.tensor(scn, dtype=torch.float32, device=dev),
        torch.tensor(sv, dtype=torch.long, device=dev),
        round(time.time() - t0, 2),
    )


class DiffTraj1D(nn.Module):
    """Lightweight 1D Trajectory Denoising Diffusion (DiffTraj NeurIPS 23 paradigm)."""
    def __init__(self, hidden=128):
        super().__init__()
        self.t_emb = nn.Sequential(nn.Linear(1, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.in_conv = nn.Conv1d(2, hidden, kernel_size=3, padding=1)
        self.block1 = nn.Sequential(nn.GroupNorm(8, hidden), nn.SiLU(), nn.Conv1d(hidden, hidden, 3, padding=1))
        self.block2 = nn.Sequential(nn.GroupNorm(8, hidden), nn.SiLU(), nn.Conv1d(hidden, hidden, 3, padding=1))
        self.block3 = nn.Sequential(nn.GroupNorm(8, hidden), nn.SiLU(), nn.Conv1d(hidden, hidden, 3, padding=1))
        self.out_conv = nn.Conv1d(hidden, 2, kernel_size=3, padding=1)

    def forward(self, x, t_norm):
        # x: (B, L, 2) -> (B, 2, L)
        h = self.in_conv(x.transpose(1, 2))
        te = self.t_emb(t_norm.unsqueeze(-1)).unsqueeze(-1)
        h = h + self.block1(h + te)
        h = h + self.block2(h + te)
        h = h + self.block3(h + te)
        return self.out_conv(h).transpose(1, 2)


def gen_difftraj_aug(tr_g, tr_cn, tr_v, mapper, n_syn=1000, T=100, epochs=60, seed=104):
    """Train standalone 1D DDPM on Chengdu trajectories and sample n_syn synthetic trajectories."""
    t0 = time.time()
    set_seed(seed)
    dev = tr_g.device
    N, L, _ = tr_cn.shape

    betas = torch.linspace(1e-4, 0.02, T, device=dev)
    alphas = 1.0 - betas
    abar = torch.cumprod(alphas, dim=0)

    net = DiffTraj1D(hidden=128).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)

    net.train()
    for ep in range(epochs):
        perm = torch.randperm(N, device=dev)
        for s in range(0, N, 128):
            idx = perm[s : s + 128]
            x0 = tr_cn[idx]
            vm = tr_v[idx].unsqueeze(-1).float()
            t = torch.randint(0, T, (x0.size(0),), device=dev)
            eps = torch.randn_like(x0) * vm
            a_t = abar[t].view(-1, 1, 1)
            xt = torch.sqrt(a_t) * x0 + torch.sqrt(1.0 - a_t) * eps
            pred = net(xt * vm, t.float() / T)
            loss = ((pred - eps) ** 2 * vm).sum() / vm.sum().clamp(min=1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    # DDPM reverse sampling (conditioned on real length masks)
    net.eval()
    idx_len = torch.randperm(N, device=dev)[:n_syn]
    sv = tr_v[idx_len].clone()
    vm = sv.unsqueeze(-1).float()
    x = torch.randn((n_syn, L, 2), device=dev) * vm
    with torch.no_grad():
        for step in reversed(range(T)):
            t_in = torch.full((n_syn,), step / T, device=dev)
            eps_hat = net(x * vm, t_in)
            a_t = alphas[step]
            ab_t = abar[step]
            b_t = betas[step]
            mean = (1.0 / torch.sqrt(a_t)) * (x - ((1.0 - a_t) / torch.sqrt(1.0 - ab_t)) * eps_hat)
            if step > 0:
                x = (mean + torch.sqrt(b_t) * torch.randn_like(x)) * vm
            else:
                x = mean * vm
    scn = x.clamp(-1.0, 1.0) * vm
    scd_deg = mapper.denormalize_coords_torch(scn).cpu().numpy()
    sg_np = mapper.encode_grids(np.transpose(scd_deg, (0, 2, 1)), sv.cpu().numpy())
    sg = torch.tensor(sg_np, dtype=torch.long, device=dev)
    return sg, scn, sv, round(time.time() - t0, 2)


def main():
    t0 = time.time()
    device = torch.device(f"cuda:{GPU}")
    mapper, tr_g, tr_cn, tr_cd, tr_v, val_pack, test_pack = load_chengdu(2000, 0.5, device)
    N = len(tr_g)
    out = {"dataset": "chengdu_2k", "seed": 42, "gen_time_sec": {}, "data_stats": {}, "trajbert": {}, "teri": {}}

    out["data_stats"]["raw"] = compute_apen_and_density(tr_g, tr_v, mapper.num_vocab)

    print("[T1] Generating 4 model-agnostic trajectory DA datasets (Chengdu 2k)...", flush=True)
    da_sets = {}
    da_sets["spatial_jitter"] = gen_spatial_jitter(tr_g, tr_cn, tr_v, mapper, n_syn=1000, seed=101)
    da_sets["subtraj_detour"] = gen_subtraj_detour(tr_g, tr_cn, tr_v, n_syn=1000, seed=102)
    da_sets["transgraph_aug"] = gen_transgraph_aug(tr_g, tr_cn, tr_v, n_syn=1000, seed=103)
    da_sets["difftraj_aug"] = gen_difftraj_aug(tr_g, tr_cn, tr_v, mapper, n_syn=1000, T=100, epochs=60, seed=104)

    for name, (sg, scn, sv, gsec) in da_sets.items():
        out["gen_time_sec"][name] = gsec
        comb_g = torch.cat([tr_g, sg])
        comb_cn = torch.cat([tr_cn, scn])
        comb_v = torch.cat([tr_v, sv])
        comb_w = torch.cat([torch.ones(N, device=device), torch.full((len(sg),), 0.5, device=device)])
        out["data_stats"][name] = compute_apen_and_density(comb_g, comb_v, mapper.num_vocab)
        print(f"  [T1-DA {name}] gen={gsec}s | stats={out['data_stats'][name]}", flush=True)

        # 1. TrajBERT
        set_seed(42)
        t_tb = time.time()
        m_tb = build_model("trajbert", mapper.num_vocab, device)
        m_tb, _ = train_fast_gpu(
            m_tb, mapper, comb_g, comb_cn, comb_v, comb_w,
            val_pack, device, max_epochs=200, batch_size=64, patience=15, tag=f"TB-{name}"
        )
        r_tb = evaluate_gpu_resident(m_tb, mapper, test_pack)
        r_tb["train_sec"] = round(time.time() - t_tb, 1)
        out["trajbert"][name] = r_tb
        print(f"    -> TrajBERT+{name}: MAE={r_tb['mae_m']}m RMSE={r_tb['rmse_m']}m A1={r_tb['grid_acc@1']} ({r_tb['train_sec']}s)", flush=True)

        # 2. TERI
        set_seed(42)
        t_te = time.time()
        m_te = TERI(mapper.num_vocab).to(device)
        m_te, _ = train_teri(
            m_te, mapper, comb_g, comb_cn, comb_v, comb_w,
            val_pack, device, max_epochs=200, batch_size=64, patience=15, tag=f"TERI-{name}"
        )
        r_te = evaluate_gpu_resident(m_te, mapper, test_pack)
        r_te["train_sec"] = round(time.time() - t_te, 1)
        out["teri"][name] = r_te
        print(f"    -> TERI+{name}: MAE={r_te['mae_m']}m RMSE={r_te['rmse_m']}m A1={r_te['grid_acc@1']} ({r_te['train_sec']}s)", flush=True)

    out["elapsed_sec"] = round(time.time() - t0, 1)
    out_path = f"{ROOT_DIR}/outputs/paper_suite/da_baselines_task1_recovery.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump(out, open(out_path, "w"), indent=2)
    print(f"[T1] Done in {out['elapsed_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
