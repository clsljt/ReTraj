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


from run_rotan_rsi import ROTAN, evaluate_rotan, load_checkin_tensors, set_seed, train_rotan
from run_getnext_rsi import GETNext, build_flow_graph_sparse


def merge_splits(tr, syn, w_syn=0.5):
    return {
        "in_locs": torch.cat([tr["in_locs"], syn["in_locs"]]),
        "tgt_locs": torch.cat([tr["tgt_locs"], syn["tgt_locs"]]),
        "in_times": torch.cat([tr["in_times"], syn["in_times"]]),
        "in_th": torch.cat([tr["in_th"], syn["in_th"]]),
        "uids": torch.cat([tr["uids"], syn["uids"]]),
        "loss_mask": torch.cat([tr["loss_mask"], syn["loss_mask"] * w_syn]),
    }


def gen_spatial_jitter_poi(tr, coords_deg, n_syn, sub_prob=0.20, seed=201):
    """Spatial k-NN POI substitution (replace 20% of POIs with top-5 spatially nearest POIs)."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    c_np = coords_deg.cpu().numpy()
    tree = cKDTree(c_np[1:])  # exclude pad=0
    _, nn_idx = tree.query(c_np[1:], k=min(6, len(c_np) - 1))
    nn_idx = nn_idx + 1  # shift back to 1-indexed POI IDs

    N = tr["in_locs"].size(0)
    idx = torch.tensor(rng.choice(N, size=n_syn, replace=False), dtype=torch.long, device=tr["in_locs"].device)
    il = tr["in_locs"][idx].cpu().numpy().copy()
    tl = tr["tgt_locs"][idx].cpu().numpy().copy()
    lm = tr["loss_mask"][idx].cpu().numpy()
    for i in range(n_syn):
        L_i = int(lm[i].sum())
        for t in range(L_i):
            if rng.random() < sub_prob and il[i, t] > 0:
                p_id = int(il[i, t]) - 1
                cand = nn_idx[p_id, 1:]
                new_p = int(cand[rng.integers(0, len(cand))])
                il[i, t] = new_p
                if t > 0:
                    tl[i, t - 1] = new_p
    dev = tr["in_locs"].device
    syn = {
        "in_locs": torch.tensor(il, dtype=torch.long, device=dev),
        "tgt_locs": torch.tensor(tl, dtype=torch.long, device=dev),
        "in_times": tr["in_times"][idx].clone(),
        "in_th": tr["in_th"][idx].clone(),
        "uids": tr["uids"][idx].clone(),
        "loss_mask": tr["loss_mask"][idx].clone(),
    }
    return syn, round(time.time() - t0, 2)


def gen_subtraj_drop_poi(tr, n_syn, drop_prob=0.20, seed=202):
    """Sub-trajectory random point drop / local reorder (TrajCL/MainTUL heuristic)."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    N = tr["in_locs"].size(0)
    idx = torch.tensor(rng.choice(N, size=n_syn, replace=False), dtype=torch.long, device=tr["in_locs"].device)
    il = tr["in_locs"][idx].cpu().numpy().copy()
    tl = tr["tgt_locs"][idx].cpu().numpy().copy()
    it = tr["in_times"][idx].cpu().numpy().copy()
    ith = tr["in_th"][idx].cpu().numpy().copy()
    lm = tr["loss_mask"][idx].cpu().numpy().copy()
    max_len = il.shape[1]

    for i in range(n_syn):
        L_i = int(lm[i].sum())
        if L_i < 4:
            continue
        # Reconstruct full sequence of length L_i + 1
        seq_l = list(il[i, :L_i]) + [int(tl[i, L_i - 1])]
        seq_t = list(it[i, :L_i])
        seq_th = list(ith[i, :L_i])
        keep = [0] + [k for k in range(1, L_i) if rng.random() > drop_prob]
        if len(keep) < 2:
            keep = [0, L_i - 1]
        new_in = [seq_l[k] for k in keep]
        new_tg = [seq_l[k] for k in keep[1:]] + [seq_l[-1]]
        new_t = [seq_t[k] for k in keep]
        new_th = [seq_th[k] for k in keep]
        nL = len(new_in)
        il[i] = new_in + [0] * (max_len - nL)
        tl[i] = new_tg + [0] * (max_len - nL)
        it[i] = new_t + [0] * (max_len - nL)
        ith[i] = new_th + [0.0] * (max_len - nL)
        lm[i] = [1.0] * nL + [0.0] * (max_len - nL)

    dev = tr["in_locs"].device
    syn = {
        "in_locs": torch.tensor(il, dtype=torch.long, device=dev),
        "tgt_locs": torch.tensor(tl, dtype=torch.long, device=dev),
        "in_times": torch.tensor(it, dtype=torch.long, device=dev),
        "in_th": torch.tensor(ith, dtype=torch.float32, device=dev),
        "uids": tr["uids"][idx].clone(),
        "loss_mask": torch.tensor(lm, dtype=torch.float32, device=dev),
    }
    return syn, round(time.time() - t0, 2)


def gen_transgraph_poi(tr, n_syn, seed=203):
    """Global first-order POI transition graph P(v_{t+1} | v_t) rollout augmentation (TAU-style)."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    il_all = tr["in_locs"].cpu().numpy()
    tl_all = tr["tgt_locs"].cpu().numpy()
    lm_all = tr["loss_mask"].cpu().numpy()

    trans = defaultdict(lambda: defaultdict(int))
    for i in range(len(il_all)):
        L_i = int(lm_all[i].sum())
        for t in range(L_i):
            u, v = int(il_all[i, t]), int(tl_all[i, t])
            if u > 0 and v > 0:
                trans[u][v] += 1
    trans_probs = {}
    for u, d in trans.items():
        ks = np.array(list(d.keys()), dtype=np.int64)
        vs = np.array(list(d.values()), dtype=np.float64)
        trans_probs[u] = (ks, vs / vs.sum())

    N = len(il_all)
    idx = torch.tensor(rng.choice(N, size=n_syn, replace=False), dtype=torch.long, device=tr["in_locs"].device)
    il = tr["in_locs"][idx].cpu().numpy().copy()
    tl = tr["tgt_locs"][idx].cpu().numpy().copy()
    lm = tr["loss_mask"][idx].cpu().numpy().copy()
    max_len = il.shape[1]

    for i in range(n_syn):
        L_i = int(lm[i].sum())
        if L_i < 2 or L_i >= max_len - 2:
            continue
        # Roll out 2 steps from last target via global transition graph
        cur = int(tl[i, L_i - 1])
        for step in range(2):
            if cur in trans_probs and L_i < max_len:
                ks, ps = trans_probs[cur]
                nxt = int(rng.choice(ks, p=ps))
                il[i, L_i] = cur
                tl[i, L_i] = nxt
                lm[i, L_i] = 1.0
                cur = nxt
                L_i += 1
    dev = tr["in_locs"].device
    syn = {
        "in_locs": torch.tensor(il, dtype=torch.long, device=dev),
        "tgt_locs": torch.tensor(tl, dtype=torch.long, device=dev),
        "in_times": tr["in_times"][idx].clone(),
        "in_th": tr["in_th"][idx].clone(),
        "uids": tr["uids"][idx].clone(),
        "loss_mask": torch.tensor(lm, dtype=torch.float32, device=dev),
    }
    return syn, round(time.time() - t0, 2)


class DiffTrajEmb(nn.Module):
    """Standalone 1D Embedding-Space Diffusion Model for Discrete POI Trajectories (DiffTraj/TrajGDM paradigm)."""
    def __init__(self, num_locs, d_emb=64):
        super().__init__()
        self.emb = nn.Embedding(num_locs, d_emb, padding_idx=0)
        self.t_emb = nn.Sequential(nn.Linear(1, d_emb), nn.SiLU(), nn.Linear(d_emb, d_emb))
        self.net = nn.Sequential(
            nn.Conv1d(d_emb, d_emb * 2, 3, padding=1), nn.SiLU(),
            nn.Conv1d(d_emb * 2, d_emb * 2, 3, padding=1), nn.SiLU(),
            nn.Conv1d(d_emb * 2, d_emb, 3, padding=1),
        )

    def forward(self, x_emb, t_norm):
        te = self.t_emb(t_norm.unsqueeze(-1)).unsqueeze(1)
        h = (x_emb + te).transpose(1, 2)
        return self.net(h).transpose(1, 2)


def gen_difftraj_poi(tr, num_locs, n_syn, T=60, epochs=35, seed=204):
    """Train standalone embedding-space DDPM on real POI trajectories, sample & round to nearest POIs."""
    t0 = time.time()
    set_seed(seed)
    dev = tr["in_locs"].device
    N, L = tr["in_locs"].shape

    betas = torch.linspace(1e-4, 0.02, T, device=dev)
    alphas = 1.0 - betas
    abar = torch.cumprod(alphas, dim=0)

    model = DiffTrajEmb(num_locs, d_emb=64).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)

    model.train()
    for ep in range(epochs):
        perm = torch.randperm(N, device=dev)
        for s in range(0, N, 512):
            idx = perm[s : s + 512]
            il = tr["in_locs"][idx]
            vm = (tr["loss_mask"][idx] > 0).unsqueeze(-1).float()
            x0 = F.normalize(model.emb(il), dim=-1) * vm
            t = torch.randint(0, T, (il.size(0),), device=dev)
            eps = torch.randn_like(x0) * vm
            a_t = abar[t].view(-1, 1, 1)
            xt = torch.sqrt(a_t) * x0 + torch.sqrt(1.0 - a_t) * eps
            pred = model(xt * vm, t.float() / T)
            loss = ((pred - eps) ** 2 * vm).sum() / vm.sum().clamp(min=1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    model.eval()
    idx = torch.randperm(N, device=dev)[:n_syn]
    lm = tr["loss_mask"][idx].clone()
    vm = (lm > 0).unsqueeze(-1).float()
    # Partial-noise diffusion regeneration (start from t=T//2 of real trajectory -> realistic denoising)
    t_start = T // 2
    with torch.no_grad():
        x0 = F.normalize(model.emb(tr["in_locs"][idx]), dim=-1) * vm
        x = (torch.sqrt(abar[t_start]) * x0 + torch.sqrt(1.0 - abar[t_start]) * torch.randn_like(x0)) * vm
        for step in reversed(range(t_start + 1)):
            t_in = torch.full((n_syn,), step / T, device=dev)
            eps_hat = model(x * vm, t_in)
            a_t, ab_t, b_t = alphas[step], abar[step], betas[step]
            mean = (1.0 / torch.sqrt(a_t)) * (x - ((1.0 - a_t) / torch.sqrt(1.0 - ab_t)) * eps_hat)
            x = (mean + (torch.sqrt(b_t) * torch.randn_like(x) if step > 0 else 0.0)) * vm
        # Project denoised embeddings back to nearest valid POI (1..num_locs-1)
        table = F.normalize(model.emb.weight[1:], dim=-1)  # (V-1, d)
        new_il = torch.zeros_like(tr["in_locs"][idx])
        for s in range(0, n_syn, 512):
            xb = F.normalize(x[s : s + 512], dim=-1)
            sims = torch.matmul(xb, table.t())
            ids = sims.argmax(dim=-1) + 1
            new_il[s : s + 512] = ids * (lm[s : s + 512] > 0).long()

        # Construct shifted targets consistent with regenerated inputs (keep last true target)
        new_tl = tr["tgt_locs"][idx].clone()
        for i in range(n_syn):
            L_i = int(lm[i].sum().item())
            if L_i >= 2:
                new_tl[i, : L_i - 1] = new_il[i, 1:L_i]

    syn = {
        "in_locs": new_il,
        "tgt_locs": new_tl,
        "in_times": tr["in_times"][idx].clone(),
        "in_th": tr["in_th"][idx].clone(),
        "uids": tr["uids"][idx].clone(),
        "loss_mask": lm,
    }
    return syn, round(time.time() - t0, 2)


def run_city_da(city, pkl_path, device):
    print(f"\n=== [T2] Next-Loc DA Baselines ({city}) ===", flush=True)
    splits, num_locs, num_users, c_deg, c_norm = load_checkin_tensors(pkl_path, max_len=64, device=device)
    tr = splits["train"]
    n_syn = int(tr["in_locs"].size(0) * 0.5)

    adj = build_flow_graph_sparse(tr["in_locs"], tr["tgt_locs"], num_locs, device)
    res = {"city": city, "n_train": int(tr["in_locs"].size(0)), "n_syn": n_syn, "gen_time_sec": {}, "rotan": {}, "getnext": {}}

    da_sets = {}
    da_sets["spatial_jitter"] = gen_spatial_jitter_poi(tr, c_deg, n_syn, seed=201)
    da_sets["subtraj_drop"] = gen_subtraj_drop_poi(tr, n_syn, seed=202)
    da_sets["transgraph_aug"] = gen_transgraph_poi(tr, n_syn, seed=203)
    da_sets["difftraj_aug"] = gen_difftraj_poi(tr, num_locs, n_syn, T=60, epochs=35, seed=204)

    for name, (syn, gsec) in da_sets.items():
        res["gen_time_sec"][name] = gsec
        comb = merge_splits(tr, syn, w_syn=0.5)
        print(f"  [T2-{city} {name}] gen={gsec}s", flush=True)

        # 1. ROTAN
        set_seed(42)
        t_r = time.time()
        m_r = ROTAN(num_locs, num_users).to(device)
        m_r, _ = train_rotan(m_r, comb, splits["val"], c_norm, device, tag=f"ROTAN-{city}-{name}")
        rr = evaluate_rotan(m_r, splits["test"], c_norm)
        rr["train_sec"] = round(time.time() - t_r, 1)
        res["rotan"][name] = rr
        print(f"    -> ROTAN+{name}: A1={rr['acc@1']} A5={rr['acc@5']} MRR={rr['mrr']} ({rr['train_sec']}s)", flush=True)

        # 2. GETNext
        set_seed(42)
        t_g = time.time()
        m_g = GETNext(num_locs, num_users, adj).to(device)
        m_g, _ = train_rotan(m_g, comb, splits["val"], c_norm, device, tag=f"GETNext-{city}-{name}")
        rg = evaluate_rotan(m_g, splits["test"], c_norm)
        rg["train_sec"] = round(time.time() - t_g, 1)
        res["getnext"][name] = rg
        print(f"    -> GETNext+{name}: A1={rg['acc@1']} A5={rg['acc@5']} MRR={rg['mrr']} ({rg['train_sec']}s)", flush=True)
    return res


def main():
    t0 = time.time()
    device = torch.device(f"cuda:{GPU}")
    out = {
        "sydney": run_city_da("sydney", f"{DATA_DIR}/sydney.pkl", device),
        "nyc": run_city_da("nyc", f"{DATA_DIR}/nyc.pkl", device),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_path = f"{ROOT_DIR}/outputs/paper_suite/da_baselines_task2_nextloc.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump(out, open(out_path, "w"), indent=2)
    print(f"[T2] Done in {out['elapsed_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
