import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # repo root
from retraj_paths import ROOT_DIR, DATA_DIR, GPU
import copy
import json
import math
import os
import pickle
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from run_trajgpt_geolife_rsi import (
    TrajGPTVisit,
    evaluate_trajgpt_geolife,
    nucleus_sample,
    set_seed,
    train_trajgpt,
)
from run_t4_generation_suite import (
    VOLUNTEER,
    evaluate_volunteer,
    gen_difftraj_geo,
    gen_spatial_jitter_geo,
    gen_subtraj_drop_geo,
    gen_transgraph_geo,
    merge_gen_splits,
    train_volunteer,
)


def build_nyc_poi_tensors(pkl_path, win_len=32, stride=16, device=torch.device("cuda")):
    d = pickle.load(open(pkl_path, "rb"))
    num_locs = int(d["num_locs"])
    num_vocab = num_locs + 2  # 0=PAD, 1=UNK, 2..num_locs+1 = real POIs
    poi_coords = np.asarray(d["poi_coords"], dtype=np.float64)  # (num_locs, 2) lat, lon

    # Compute local metric coordinates (meters) centered on valid NYC POIs
    valid_pts = poi_coords[(poi_coords[:, 0] != 0) | (poi_coords[:, 1] != 0)]
    lat0, lon0 = float(valid_pts[:, 0].mean()), float(valid_pts[:, 1].mean())
    cos_lat0 = math.cos(math.radians(lat0))

    c_m = np.zeros((num_vocab, 2), dtype=np.float32)
    c_m[2:, 0] = (poi_coords[:, 1] - lon0) * 111320.0 * cos_lat0
    c_m[2:, 1] = (poi_coords[:, 0] - lat0) * 111320.0
    # Handle any zero-coord POIs cleanly
    zero_mask = (poi_coords[:, 0] == 0) & (poi_coords[:, 1] == 0)
    c_m[2:][zero_mask] = 0.0

    std_m = np.maximum(c_m[2:].std(axis=0), 1.0)
    c_norm = np.zeros((num_vocab, 2), dtype=np.float32)
    c_norm[2:] = np.clip(c_m[2:] / std_m, -5.0, 5.0)

    # Collect chronological user check-in sequences (>= win_len)
    users = []
    for u, ud in sorted(d["users"].items()):
        ev = []
        for sp_name in ["train", "val", "test"]:
            for s in ud.get(sp_name, []):
                ev.extend(s)
        ev.sort(key=lambda x: x[2])
        if len(ev) >= win_len:
            users.append((u, ev))

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(users))
    n_tr = int(len(users) * 0.70)
    n_va = int(len(users) * 0.15)
    split_users = {
        "train": [users[i] for i in perm[:n_tr]],
        "val": [users[i] for i in perm[n_tr : n_tr + n_va]],
        "test": [users[i] for i in perm[n_tr + n_va :]],
    }

    c_m_t = torch.tensor(c_m, dtype=torch.float32, device=device)
    c_norm_t = torch.tensor(c_norm, dtype=torch.float32, device=device)

    splits = {}
    for sp_name, u_list in split_users.items():
        regs, xys, lts, lss, hds, vms = [], [], [], [], [], []
        for _, ev in u_list:
            L = len(ev)
            starts = list(range(0, L - win_len + 1, stride))
            if not starts:
                starts = [0]
            for st in starts:
                seg = ev[st : st + win_len]
                r = np.array([int(x[0]) + 2 for x in seg], dtype=np.int64)
                ts = np.array([float(x[2]) for x in seg], dtype=np.float64)
                # Inter-checkin interval in minutes (log1p clamped to [0, 8.5])
                dt_prev = np.zeros(win_len, dtype=np.float64)
                dt_prev[1:] = np.maximum(0.0, (ts[1:] - ts[:-1]) / 60.0)
                # Stay/dwell proxy = time until next checkin (standard for Foursquare TPP)
                dt_next = np.zeros(win_len, dtype=np.float64)
                dt_next[:-1] = np.maximum(0.0, (ts[1:] - ts[:-1]) / 60.0)
                dt_next[-1] = np.median(dt_next[:-1]) if win_len > 1 else 60.0
                # Estimated travel time (min) from Euclidean distance at ~20 km/h (333 m/min)
                pts = c_m[r]
                dists = np.zeros(win_len, dtype=np.float64)
                dists[1:] = np.linalg.norm(pts[1:] - pts[:-1], axis=-1)
                trav_min = np.minimum(dt_prev, dists / 333.3)
                stay_min = np.maximum(1.0, dt_next - np.append(trav_min[1:], 0.0))

                # Hour-of-day angle in [0, 2pi)
                hod = ((ts % 86400.0) / 86400.0) * 2.0 * math.pi

                regs.append(r)
                xys.append(c_norm[r])
                lts.append(np.clip(np.log1p(trav_min), 0.0, 8.5).astype(np.float32))
                lss.append(np.clip(np.log1p(stay_min), 0.0, 8.5).astype(np.float32))
                hds.append(hod.astype(np.float32))
                vms.append(np.ones(win_len, dtype=np.int64))

        N = len(regs)
        splits[sp_name] = {
            "reg": torch.tensor(np.array(regs), dtype=torch.long, device=device),
            "xy": torch.tensor(np.array(xys), dtype=torch.float32, device=device),
            "log_trav": torch.tensor(np.array(lts), dtype=torch.float32, device=device),
            "log_stay": torch.tensor(np.array(lss), dtype=torch.float32, device=device),
            "hod": torch.tensor(np.array(hds), dtype=torch.float32, device=device),
            "vm": torch.tensor(np.array(vms), dtype=torch.long, device=device),
            "w": torch.ones(N, dtype=torch.float32, device=device),
        }

    meta = {
        "dataset": "Foursquare-NYC (POI Visit Sequences)",
        "num_vocab": num_vocab,
        "win_len": win_len,
        "n_train": int(splits["train"]["reg"].size(0)),
        "n_val": int(splits["val"]["reg"].size(0)),
        "n_test": int(splits["test"]["reg"].size(0)),
    }
    return splits["train"], splits["val"], splits["test"], c_m_t, c_norm_t, num_vocab, meta


@torch.no_grad()
def generate_rsi_nyc(model, is_volunteer, pool, c_m, c_norm, device,
                     fidelity_control=True, max_alpha=0.35, w_syn=0.5,
                     v_max_kmh=120.0, tau=50, pref_len=16, gen_end=32, seed=100):
    set_seed(seed)
    model.eval()
    N, L = pool["reg"].shape
    target_n = int(round(N * max_alpha))
    n_trials = min(N * 2, target_n * 3)
    idx = torch.randint(0, N, (n_trials,), device=device)

    g_reg = pool["reg"][idx].clone()
    g_xy = pool["xy"][idx].clone()
    g_lt = pool["log_trav"][idx].clone()
    g_ls = pool["log_stay"][idx].clone()
    g_hd = pool["hod"][idx].clone()
    g_vm = pool["vm"][idx].clone()
    real_suffix = g_reg[:, pref_len:gen_end].clone()

    M = g_reg.size(0)
    z = None
    if is_volunteer:
        mu_p, lv_p = model.encode_posterior(
            g_reg[:, :pref_len], g_xy[:, :pref_len], g_lt[:, :pref_len],
            g_ls[:, :pref_len], g_hd[:, :pref_len], g_vm[:, :pref_len],
        )
        z = mu_p + 0.5 * torch.exp(0.5 * lv_p) * torch.randn_like(mu_p)

    passed = torch.ones(M, dtype=torch.bool, device=device)
    consec_same = torch.zeros(M, dtype=torch.long, device=device)
    any_future_hit = torch.zeros(M, dtype=torch.bool, device=device)

    for step in range(pref_len, gen_end):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if is_volunteer:
                r_logits, h = model(
                    g_reg[:, :step], g_xy[:, :step], g_lt[:, :step],
                    g_ls[:, :step], g_hd[:, :step], g_vm[:, :step], z=z,
                )
            else:
                r_logits, h = model(
                    g_reg[:, :step], g_xy[:, :step], g_lt[:, :step],
                    g_ls[:, :step], g_hd[:, :step], g_vm[:, :step],
                )
        last_logits = r_logits[:, -1, :].float()
        last_logits[:, 0:2] = -1e9
        nxt_r = nucleus_sample(last_logits, top_p=0.90, temperature=1.0)
        cat = torch.cat([h[:, -1, :].float(), model.reg_emb(nxt_r).float()], dim=-1)
        p_lt = F.softplus(model.trav_head(cat).squeeze(-1)).clamp(0.0, 8.5)
        p_ls = F.softplus(model.stay_head(cat).squeeze(-1)).clamp(0.0, 8.5)

        if fidelity_control:
            # 1. Physics: urban speed guardrail
            prev_r = g_reg[:, step - 1]
            dist_km = torch.norm(c_m[nxt_r] - c_m[prev_r], dim=-1) / 1000.0
            dt_hr = (torch.expm1(p_lt) + 1.0) / 60.0
            speed_kmh = dist_km / dt_hr.clamp(min=0.05)
            passed &= (speed_kmh <= v_max_kmh)

            # 2. Anti-collapse: max 4 consecutive identical POIs
            same = (nxt_r == prev_r)
            consec_same = torch.where(same, consec_same + 1, torch.zeros_like(consec_same))
            passed &= (consec_same <= 4)

            # 3. Manifold fidelity: future-window rank <= tau
            if step < gen_end - 1:
                fut = real_suffix[:, (step - pref_len) :]
                topk_ids = last_logits.topk(k=tau, dim=-1).indices  # (M, tau)
                hit = (fut.unsqueeze(-1) == topk_ids.unsqueeze(1)).any(dim=-1).any(dim=-1)
                any_future_hit |= hit

        dt_min = torch.expm1(p_lt) + torch.expm1(g_ls[:, step - 1])
        nxt_hd = (g_hd[:, step - 1] + (dt_min / 1440.0) * 2.0 * math.pi) % (2.0 * math.pi)
        g_reg[:, step] = nxt_r
        g_xy[:, step] = c_norm[nxt_r]
        g_lt[:, step] = p_lt
        g_ls[:, step] = p_ls
        g_hd[:, step] = nxt_hd

    if fidelity_control:
        # Also verify non-trivial spatial diversity
        pts = c_m[g_reg[:, pref_len:gen_end]]
        rog = torch.sqrt(((pts - pts.mean(dim=1, keepdim=True)) ** 2).sum(dim=-1).mean(dim=-1))
        passed &= any_future_hit & (rog >= 50.0)

    pass_idx = torch.where(passed)[0]
    pass_rate = float(len(pass_idx)) / max(1, M)
    if len(pass_idx) == 0:
        pass_idx = torch.arange(min(target_n, M), device=device)
    elif len(pass_idx) > target_n:
        perm = torch.randperm(len(pass_idx), device=device)[:target_n]
        pass_idx = pass_idx[perm]

    syn = {
        "reg": g_reg[pass_idx], "xy": g_xy[pass_idx], "log_trav": g_lt[pass_idx],
        "log_stay": g_ls[pass_idx], "hod": g_hd[pass_idx], "vm": g_vm[pass_idx],
    }
    return merge_gen_splits(pool, syn, w_syn=w_syn), {
        "n_trials": M, "n_passed": int(passed.sum().item()),
        "n_selected": int(len(pass_idx)), "pass_rate": round(pass_rate, 4),
    }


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
        base_state = copy.deepcopy(base_model.state_dict())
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

        # 3. No-Fidelity (3 iters, Retrain)
        cur_mod = copy.deepcopy(base_model)
        nf_iters = []
        for it in range(1, 4):
            aug_tr, ginfo = generate_rsi_nyc(cur_mod, is_vol, tr, c_m, c_norm, device,
                                             fidelity_control=False, max_alpha=0.35, w_syn=0.5, seed=200 + it)
            set_seed(42 + it)
            nxt_mod = make_model()
            nxt_mod, ti = fit(nxt_mod, aug_tr, lr=base_lr, max_ep=70)
            ev = eval_fn(nxt_mod)
            nf_iters.append({"iter": it, **ev, **ti, **ginfo})
            print(f"[{mname}] No-Fidelity It{it}: MeanJSD={ev['mean_jsd']:.5f} (Loc={ev['loc_jsd']:.5f}, Dur={ev['dur_jsd']:.5f})", flush=True)
            cur_mod = nxt_mod
        mres["No-Fidelity"] = nf_iters

        # 4. +ST-RSI (Retrain, 3 iters)
        cur_mod = copy.deepcopy(base_model)
        rsi_iters = []
        for it in range(1, 4):
            aug_tr, ginfo = generate_rsi_nyc(cur_mod, is_vol, tr, c_m, c_norm, device,
                                             fidelity_control=True, max_alpha=0.35, w_syn=0.5,
                                             v_max_kmh=120.0, tau=50, seed=300 + it)
            set_seed(42 + it)
            nxt_mod = make_model()
            nxt_mod, ti = fit(nxt_mod, aug_tr, lr=base_lr, max_ep=70)
            ev = eval_fn(nxt_mod)
            rsi_iters.append({"iter": it, **ev, **ti, **ginfo})
            print(f"[{mname}] +ST-RSI (Retrain) It{it}: MeanJSD={ev['mean_jsd']:.5f} (Loc={ev['loc_jsd']:.5f}, Dist={ev['dist_jsd']:.5f}, Rad={ev['rad_jsd']:.5f}, Dur={ev['dur_jsd']:.5f}) pass={ginfo['pass_rate']:.2%}", flush=True)
            cur_mod = nxt_mod
        mres["ST-RSI"] = rsi_iters

        # 5. +ST-RSI-FT (Fine-Tune from Base, 3 iters)
        cur_mod = make_model()
        cur_mod.load_state_dict(copy.deepcopy(base_state))
        ft_iters = []
        ft_lr = 3e-4 if is_vol else 2e-4
        for it in range(1, 4):
            aug_tr, ginfo = generate_rsi_nyc(cur_mod, is_vol, tr, c_m, c_norm, device,
                                             fidelity_control=True, max_alpha=0.35, w_syn=0.5,
                                             v_max_kmh=120.0, tau=50, seed=500 + it)
            set_seed(142 + it)
            nxt_mod = make_model()
            nxt_mod.load_state_dict(copy.deepcopy(cur_mod.state_dict()))
            nxt_mod, ti = fit(nxt_mod, aug_tr, lr=ft_lr, max_ep=30)
            ev = eval_fn(nxt_mod)
            ft_iters.append({"iter": it, **ev, **ti, **ginfo})
            print(f"[{mname}] +ST-RSI-FT It{it}: MeanJSD={ev['mean_jsd']:.5f} (Loc={ev['loc_jsd']:.5f}, Dist={ev['dist_jsd']:.5f}, Rad={ev['rad_jsd']:.5f}, Dur={ev['dur_jsd']:.5f}) pass={ginfo['pass_rate']:.2%}", flush=True)
            cur_mod = nxt_mod
        mres["ST-RSI-FT"] = ft_iters

        results["models"][mname] = mres

    out_path = f"{ROOT_DIR}/outputs/exp37_t4_nyc_poi_gen_s42.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[DONE] Saved to {out_path} in {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
