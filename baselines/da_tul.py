import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # repo root
from retraj_paths import ROOT_DIR, DATA_DIR, GPU
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree
import torch
import torch.nn as nn
import torch.nn.functional as F


from run_s2tul_rsi import S2TUL, evaluate_s2tul, load_tul_tensors, set_seed, train_s2tul
from run_maintul_and_brightkite import MainTUL, train_maintul


def merge_tul(tr, syn, w_syn=0.5):
    return {
        "locs": torch.cat([tr["locs"], syn["locs"]]),
        "times": torch.cat([tr["times"], syn["times"]]),
        "vm": torch.cat([tr["vm"], syn["vm"]]),
        "uids": torch.cat([tr["uids"], syn["uids"]]),
        "w": torch.cat([tr["w"], torch.full((syn["uids"].size(0),), w_syn, device=tr["w"].device)]),
    }


def gen_spatial_jitter_tul(tr, c_norm, n_syn, sub_prob=0.20, seed=301):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    c_np = c_norm.cpu().numpy()
    tree = cKDTree(c_np[1:])
    _, nn_idx = tree.query(c_np[1:], k=min(6, len(c_np) - 1))
    nn_idx = nn_idx + 1

    N = tr["uids"].size(0)
    idx = torch.tensor(rng.choice(N, size=n_syn, replace=False), dtype=torch.long, device=tr["locs"].device)
    lo = tr["locs"][idx].cpu().numpy().copy()
    vm = tr["vm"][idx].cpu().numpy()
    for i in range(n_syn):
        L_i = int(vm[i].sum())
        for t in range(L_i):
            if rng.random() < sub_prob and lo[i, t] > 0:
                cand = nn_idx[int(lo[i, t]) - 1, 1:]
                lo[i, t] = int(cand[rng.integers(0, len(cand))])
    dev = tr["locs"].device
    return {
        "locs": torch.tensor(lo, dtype=torch.long, device=dev),
        "times": tr["times"][idx].clone(),
        "vm": tr["vm"][idx].clone(),
        "uids": tr["uids"][idx].clone(),
    }, round(time.time() - t0, 2)


def gen_subtraj_drop_tul(tr, n_syn, drop_prob=0.20, seed=302):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    N = tr["uids"].size(0)
    idx = torch.tensor(rng.choice(N, size=n_syn, replace=False), dtype=torch.long, device=tr["locs"].device)
    lo = tr["locs"][idx].cpu().numpy().copy()
    ti = tr["times"][idx].cpu().numpy().copy()
    vm = tr["vm"][idx].cpu().numpy().copy()
    max_len = lo.shape[1]
    for i in range(n_syn):
        L_i = int(vm[i].sum())
        if L_i < 4:
            continue
        keep = [0] + [k for k in range(1, L_i) if rng.random() > drop_prob]
        if len(keep) < 2:
            keep = [0, L_i - 1]
        nL = len(keep)
        lo[i] = [lo[i, k] for k in keep] + [0] * (max_len - nL)
        ti[i] = [ti[i, k] for k in keep] + [0] * (max_len - nL)
        vm[i] = [1] * nL + [0] * (max_len - nL)
    dev = tr["locs"].device
    return {
        "locs": torch.tensor(lo, dtype=torch.long, device=dev),
        "times": torch.tensor(ti, dtype=torch.long, device=dev),
        "vm": torch.tensor(vm, dtype=torch.long, device=dev),
        "uids": tr["uids"][idx].clone(),
    }, round(time.time() - t0, 2)


def gen_transgraph_tul(tr, n_syn, rep_prob=0.25, seed=303):
    """Global POI transition graph replacement (TAU-style) for TUL."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    lo_all = tr["locs"].cpu().numpy()
    vm_all = tr["vm"].cpu().numpy()
    trans = defaultdict(lambda: defaultdict(int))
    for i in range(len(lo_all)):
        L_i = int(vm_all[i].sum())
        for t in range(L_i - 1):
            u, v = int(lo_all[i, t]), int(lo_all[i, t + 1])
            if u > 0 and v > 0:
                trans[u][v] += 1
    trans_probs = {}
    for u, d in trans.items():
        ks = np.array(list(d.keys()), dtype=np.int64)
        vs = np.array(list(d.values()), dtype=np.float64)
        trans_probs[u] = (ks, vs / vs.sum())

    N = len(lo_all)
    idx = torch.tensor(rng.choice(N, size=n_syn, replace=False), dtype=torch.long, device=tr["locs"].device)
    lo = tr["locs"][idx].cpu().numpy().copy()
    vm = tr["vm"][idx].cpu().numpy()
    for i in range(n_syn):
        L_i = int(vm[i].sum())
        for t in range(1, L_i):
            prev = int(lo[i, t - 1])
            if prev in trans_probs and rng.random() < rep_prob:
                ks, ps = trans_probs[prev]
                lo[i, t] = int(rng.choice(ks, p=ps))
    dev = tr["locs"].device
    return {
        "locs": torch.tensor(lo, dtype=torch.long, device=dev),
        "times": tr["times"][idx].clone(),
        "vm": tr["vm"][idx].clone(),
        "uids": tr["uids"][idx].clone(),
    }, round(time.time() - t0, 2)


class DiffTrajTUL(nn.Module):
    """User-Conditioned 1D Embedding-Space Diffusion Model for TUL (DiffTraj/TrajGDM paradigm)."""
    def __init__(self, num_locs, num_users, d_emb=64):
        super().__init__()
        self.emb = nn.Embedding(num_locs, d_emb, padding_idx=0)
        self.u_emb = nn.Embedding(num_users, d_emb)
        self.t_emb = nn.Sequential(nn.Linear(1, d_emb), nn.SiLU(), nn.Linear(d_emb, d_emb))
        self.net = nn.Sequential(
            nn.Conv1d(d_emb, d_emb * 2, 3, padding=1), nn.SiLU(),
            nn.Conv1d(d_emb * 2, d_emb * 2, 3, padding=1), nn.SiLU(),
            nn.Conv1d(d_emb * 2, d_emb, 3, padding=1),
        )

    def forward(self, x_emb, uids, t_norm):
        cond = (self.u_emb(uids) + self.t_emb(t_norm.unsqueeze(-1))).unsqueeze(1)
        h = (x_emb + cond).transpose(1, 2)
        return self.net(h).transpose(1, 2)


def gen_difftraj_tul(tr, num_locs, num_users, n_syn, T=60, epochs=40, seed=304):
    t0 = time.time()
    set_seed(seed)
    dev = tr["locs"].device
    N, L = tr["locs"].shape

    betas = torch.linspace(1e-4, 0.02, T, device=dev)
    alphas = 1.0 - betas
    abar = torch.cumprod(alphas, dim=0)

    model = DiffTrajTUL(num_locs, num_users, d_emb=64).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)

    model.train()
    for ep in range(epochs):
        perm = torch.randperm(N, device=dev)
        for s in range(0, N, 512):
            idx = perm[s : s + 512]
            lo, ui = tr["locs"][idx], tr["uids"][idx]
            vm = tr["vm"][idx].unsqueeze(-1).float()
            x0 = F.normalize(model.emb(lo), dim=-1) * vm
            t = torch.randint(0, T, (lo.size(0),), device=dev)
            eps = torch.randn_like(x0) * vm
            a_t = abar[t].view(-1, 1, 1)
            xt = torch.sqrt(a_t) * x0 + torch.sqrt(1.0 - a_t) * eps
            pred = model(xt * vm, ui, t.float() / T)
            loss = ((pred - eps) ** 2 * vm).sum() / vm.sum().clamp(min=1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    model.eval()
    idx = torch.randperm(N, device=dev)[:n_syn]
    vm_i = tr["vm"][idx].clone()
    vm = vm_i.unsqueeze(-1).float()
    ui = tr["uids"][idx].clone()
    t_start = T // 2
    with torch.no_grad():
        x0 = F.normalize(model.emb(tr["locs"][idx]), dim=-1) * vm
        x = (torch.sqrt(abar[t_start]) * x0 + torch.sqrt(1.0 - abar[t_start]) * torch.randn_like(x0)) * vm
        for step in reversed(range(t_start + 1)):
            t_in = torch.full((n_syn,), step / T, device=dev)
            eps_hat = model(x * vm, ui, t_in)
            a_t, ab_t, b_t = alphas[step], abar[step], betas[step]
            mean = (1.0 / torch.sqrt(a_t)) * (x - ((1.0 - a_t) / torch.sqrt(1.0 - ab_t)) * eps_hat)
            x = (mean + (torch.sqrt(b_t) * torch.randn_like(x) if step > 0 else 0.0)) * vm
        table = F.normalize(model.emb.weight[1:], dim=-1)
        new_lo = torch.zeros_like(tr["locs"][idx])
        for s in range(0, n_syn, 512):
            xb = F.normalize(x[s : s + 512], dim=-1)
            ids = torch.matmul(xb, table.t()).argmax(dim=-1) + 1
            new_lo[s : s + 512] = ids * vm_i[s : s + 512]

    return {
        "locs": new_lo,
        "times": tr["times"][idx].clone(),
        "vm": vm_i,
        "uids": ui,
    }, round(time.time() - t0, 2)


def run_city_tul(city, pkl_path, device):
    print(f"\n=== [T3] TUL Classification DA Baselines ({city}) ===", flush=True)
    splits, num_locs, num_users, c_norm = load_tul_tensors(pkl_path, max_len=64, device=device)
    tr = splits["train"]
    n_syn = int(tr["uids"].size(0) * 0.5)
    res = {"city": city, "n_train": int(tr["uids"].size(0)), "n_syn": n_syn, "gen_time_sec": {}, "s2tul": {}, "maintul": {}}

    da_sets = {}
    da_sets["spatial_jitter"] = gen_spatial_jitter_tul(tr, c_norm, n_syn, seed=301)
    da_sets["subtraj_drop"] = gen_subtraj_drop_tul(tr, n_syn, seed=302)
    da_sets["transgraph_aug"] = gen_transgraph_tul(tr, n_syn, seed=303)
    da_sets["difftraj_aug"] = gen_difftraj_tul(tr, num_locs, num_users, n_syn, T=60, epochs=40, seed=304)

    for name, (syn, gsec) in da_sets.items():
        res["gen_time_sec"][name] = gsec
        comb = merge_tul(tr, syn, w_syn=0.5)
        print(f"  [T3-{city} {name}] gen={gsec}s", flush=True)

        # 1. S2TUL
        set_seed(42)
        t_s = time.time()
        m_s = S2TUL(num_locs, num_users).to(device)
        m_s, _ = train_s2tul(m_s, comb, splits["val"], c_norm, device, tag=f"S2TUL-{city}-{name}")
        rs = evaluate_s2tul(m_s, splits["test"], c_norm)
        rs["train_sec"] = round(time.time() - t_s, 1)
        res["s2tul"][name] = rs
        print(f"    -> S2TUL+{name}: A1={rs['acc@1']} A5={rs['acc@5']} F1={rs['macro_f1']} ({rs['train_sec']}s)", flush=True)

        # 2. MainTUL
        set_seed(42)
        t_m = time.time()
        m_m = MainTUL(num_locs, num_users).to(device)
        m_m, _ = train_maintul(m_m, comb, splits["val"], c_norm, device, tag=f"MainTUL-{city}-{name}")
        rm = evaluate_s2tul(m_m, splits["test"], c_norm)
        rm["train_sec"] = round(time.time() - t_m, 1)
        res["maintul"][name] = rm
        print(f"    -> MainTUL+{name}: A1={rm['acc@1']} A5={rm['acc@5']} F1={rm['macro_f1']} ({rm['train_sec']}s)", flush=True)
    return res


def main():
    t0 = time.time()
    device = torch.device(f"cuda:{GPU}")
    out = {
        "sydney": run_city_tul("sydney", f"{DATA_DIR}/sydney.pkl", device),
        "nyc": run_city_tul("nyc", f"{DATA_DIR}/nyc.pkl", device),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_path = f"{ROOT_DIR}/outputs/paper_suite/da_baselines_task3_tul.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump(out, open(out_path, "w"), indent=2)
    print(f"[T3] Done in {out['elapsed_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
