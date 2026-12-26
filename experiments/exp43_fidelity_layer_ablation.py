"""EXP-43: layer-wise ablation of fidelity control (seed 42).

Layers: Phi_phys = physical constraints, Phi_self = local self-consistency (rank <= tau type checks).
Variants (fidelity_control otherwise identical to the original scripts):
  full      : original acceptance rule
  no_phys   : drop Phi_phys
  no_self   : drop Phi_self
  rsir_step : (T4 only) replace "any step hits" with RSIR step-wise check: at every checked step, at least one
              position of the REMAINING real suffix must be in the current step's top-tau; the first failing step
              terminates the sample and the WHOLE sample is discarded (no truncated prefix kept).

Combos (protocol copied from the scripts that produced the main-table +ReTraj rows):
  rotan_nyc      : baselines/rotan/run_rotan_multi_iter.py (city nyc_6iter): 6 rounds, retrain from scratch, cumulative pool,
                   target_add = 0.25*N0 per round, top_k=10, tau=clip(0.005|V|,5,50), w_syn=0.5, gen seed 42+100*it.
                   Phi_phys = phys_ok (speed), Phi_self = rank_anchor<=tau. Kept samples are the top-ranked by
                   rank_anchor when Phi_self is on; without Phi_self there is no rank, so kept = uniform random.
  trajgpt_geolife: baselines/trajgpt/run_trajgpt_geolife_rsi.py main(): 6 rounds, retrain, cumulative pool, max_alpha=0.35,
                   tau=20, v_max=120. Phi_phys = speed + consecutive-repeat (<=6); Phi_self = any_future_hit.
  volunteer_nyc  : baselines/trajgpt/run_t4_nyc_poi_gen.py ST-RSI-FT arm: 3 rounds FT from previous weights (lr 3e-4, 30 ep,
                   bs 128, patience 10), pool = original train set each round (as in the original script),
                   max_alpha=0.35, tau=50, v_max=120, gen seed 500+it, train seed 142+it.
                   Phi_phys = speed + consecutive-repeat (<=4) + rog>=50m; Phi_self = any_future_hit.
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # repo root
from retraj_paths import ROOT_DIR, DATA_DIR
import argparse
import copy
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

ROOT = ROOT_DIR


def dump(obj, path):
    tmp = path + ".tmp"
    json.dump(obj, open(tmp, "w"), indent=2)
    os.replace(tmp, path)


FLAGS = {
    "full": dict(phys=True, self_mode="any"),
    "no_phys": dict(phys=False, self_mode="any"),
    "no_self": dict(phys=True, self_mode="none"),
    "rsir_step": dict(phys=True, self_mode="step"),
}


# ----------------------------------------------------------------------------------------- ROTAN
@torch.no_grad()
def gen_rotan(model, pool_dict, coords_deg_gpu, coords_norm_gpu, device, phys=True, use_self=True,
              tau=30, top_k=10, v_max_kmh=60.0, target_add=1000, w_syn=0.5, seed=42):
    """Copy of run_rotan_multi_iter.generate_rotan_step_rsi (fidelity_control=True branch) with per-layer switches."""
    from run_rotan_rsi import set_seed
    set_seed(seed)
    model.eval()
    N, L = pool_dict["in_locs"].shape
    syn = {k: [] for k in ["il", "tl", "it", "th", "ui", "lm", "sc"]}
    n_cand = n_acc = 0
    for _ in range(2):
        for start in range(0, N, 512):
            end = min(N, start + 512)
            il = pool_dict["in_locs"][start:end]; tl = pool_dict["tgt_locs"][start:end]
            it = pool_dict["in_times"][start:end]; th = pool_dict["in_th"][start:end]; ui = pool_dict["uids"][start:end]
            B = il.size(0)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(il, it, th, coords_norm_gpu[il], ui)
            logits = logits.float(); logits[:, :, 0] = -1e9
            pmax, _ = F.softmax(logits, dim=-1).max(dim=-1)
            seq_lens = (tl > 0).sum(dim=-1)
            valid_pos = (tl > 0) & (torch.arange(L, device=device).unsqueeze(0) < (seq_lens - 1).clamp(min=1).unsqueeze(1))
            if not valid_pos.any():
                continue
            mid = valid_pos & (pmax >= 0.10) & (pmax < 0.75)
            cand_mask = torch.where(mid.any(dim=-1, keepdim=True), mid, valid_pos)
            has_pos = cand_mask.any(dim=-1)
            if not has_pos.any():
                continue
            rand_w = torch.rand((B, L), device=device) * cand_mask.float()
            piv_j = rand_w.argmax(dim=-1)
            row = torch.arange(B, device=device)
            tv, ti = torch.topk(logits[row, piv_j], k=top_k, dim=-1)
            cf_poi1 = ti[row, torch.multinomial(F.softmax(tv, dim=-1), 1).squeeze(-1)]
            cf_il = il.clone(); cf_tl = tl.clone()
            j1 = (piv_j + 1).clamp(max=L - 1)
            cf_il[row, j1] = cf_poi1; cf_tl[row, piv_j] = cf_poi1
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits2 = model(cf_il, it, th, coords_norm_gpu[cf_il], ui)
            logits2 = logits2.float(); logits2[:, :, 0] = -1e9
            has_j2 = (j1 + 1 < seq_lens) & (j1 + 1 < L)
            j2 = (j1 + 1).clamp(max=L - 1)
            tv2, ti2 = torch.topk(logits2[row, j1], k=top_k, dim=-1)
            cf_poi2 = ti2[row, torch.multinomial(F.softmax(tv2, dim=-1), 1).squeeze(-1)]
            cf_il_2 = cf_il.clone(); cf_tl_2 = cf_tl.clone()
            cf_il_2[row, j2] = torch.where(has_j2, cf_poi2, cf_il[row, j2])
            cf_tl_2[row, j1] = torch.where(has_j2, cf_poi2, cf_tl[row, j1])
            c_prev = coords_deg_gpu[il[row, piv_j]]; c_new = coords_deg_gpu[cf_poi1]
            dlat = (c_new[:, 0] - c_prev[:, 0]) * 111.0
            dlon = (c_new[:, 1] - c_prev[:, 1]) * 111.0 * torch.cos(c_prev[:, 0] * math.pi / 180.0)
            dist_km = torch.sqrt(dlat ** 2 + dlon ** 2 + 1e-8)
            dt_h = (th[row, j1] - th[row, piv_j]).clamp(min=0.05)
            phys_ok = dist_km <= torch.clamp(v_max_kmh * dt_h, min=2.0, max=60.0)
            changed = (cf_poi1 != tl[row, piv_j]) & has_pos
            chk_pos = torch.where(has_j2, j2, j1)
            real_anchor = tl[row, chk_pos]
            accept = changed & (real_anchor > 0)
            if phys:
                accept = accept & phys_ok
            if use_self:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits3 = model(cf_il_2, it, th, coords_norm_gpu[cf_il_2], ui)
                l_chk = logits3.float(); l_chk[:, :, 0] = -1e9
                l_chk = l_chk[row, chk_pos]
                rank_anchor = (l_chk > l_chk.gather(1, real_anchor.unsqueeze(1))).sum(dim=-1) + 1
                accept = accept & (rank_anchor <= tau)
                score = rank_anchor.float()
            else:
                score = torch.zeros(B, device=device)
            n_cand += int(has_pos.sum().item()); n_acc += int(accept.sum().item())
            if accept.any():
                lm = torch.zeros((B, L), dtype=torch.float32, device=device)
                lm[row, piv_j] = w_syn; lm[row, j1] = w_syn
                lm[row, j2] = torch.where(has_j2, torch.full_like(lm[row, j2], w_syn), lm[row, j2])
                for k, v in zip(["il", "tl", "it", "th", "ui", "lm", "sc"], [cf_il_2, cf_tl_2, it, th, ui, lm, score]):
                    syn[k].append(v[accept])
    stats = {"n_candidates": n_cand, "n_accepted": n_acc, "pass_rate": round(n_acc / max(1, n_cand), 4)}
    if not syn["il"]:
        stats.update(kept=0, total_pool=int(len(pool_dict["uids"])))
        return pool_dict, stats
    s = {k: torch.cat(v, dim=0) for k, v in syn.items()}
    if len(s["il"]) > target_add:
        idx = torch.argsort(s["sc"])[:target_add] if use_self else torch.randperm(len(s["il"]), device=device)[:target_add]
        s = {k: v[idx] for k, v in s.items()}
    comb = {
        "in_locs": torch.cat([pool_dict["in_locs"], s["il"]]), "tgt_locs": torch.cat([pool_dict["tgt_locs"], s["tl"]]),
        "in_times": torch.cat([pool_dict["in_times"], s["it"]]), "in_th": torch.cat([pool_dict["in_th"], s["th"]]),
        "uids": torch.cat([pool_dict["uids"], s["ui"]]), "loss_mask": torch.cat([pool_dict["loss_mask"], s["lm"]]),
    }
    stats.update(kept=int(len(s["il"])), total_pool=int(len(comb["uids"])))
    return comb, stats


# ------------------------------------------------------------------------------- TrajGPT GeoLife
@torch.no_grad()
def gen_trajgpt_geolife(model, pool, centroids_m, centroids_norm, device, phys=True, self_mode="any",
                        max_alpha=0.35, w_syn=0.5, v_max_kmh=120.0, tau=20, seed=100):
    """Copy of run_trajgpt_geolife_rsi.generate_trajgpt_rsi (fidelity_control=True) with per-layer switches."""
    from run_trajgpt_geolife_rsi import nucleus_sample, set_seed
    set_seed(seed)
    model.eval()
    N, L = pool["reg"].shape
    target_n = int(round(N * max_alpha))
    n_trials = min(N * 2, target_n * 3)
    idx = torch.randint(0, N, (n_trials,), device=device)
    g = {k: pool[k][idx].clone() for k in ["reg", "xy", "log_trav", "log_stay", "hod", "vm"]}
    lens = g["vm"].sum(dim=1)
    pref_len, gen_end = 24, min(L, 48)
    valid_mask = lens >= gen_end
    if valid_mask.sum() < 10:
        pref_len, gen_end = 16, min(L, 32)
        valid_mask = lens >= gen_end
    g = {k: v[valid_mask] for k, v in g.items()}
    real_suffix = g["reg"][:, pref_len:gen_end].clone()
    M = g["reg"].size(0)
    passed = torch.ones(M, dtype=torch.bool, device=device)
    phys_ok = torch.ones(M, dtype=torch.bool, device=device)
    consec_same = torch.zeros(M, dtype=torch.long, device=device)
    any_future_hit = torch.zeros(M, dtype=torch.bool, device=device)
    step_alive = torch.ones(M, dtype=torch.bool, device=device)
    fail_step = torch.full((M,), -1, dtype=torch.long, device=device)
    for step in range(pref_len, gen_end):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            r_logits, h = model(g["reg"][:, :step], g["xy"][:, :step], g["log_trav"][:, :step], g["log_stay"][:, :step], g["hod"][:, :step], g["vm"][:, :step])
        last_logits = r_logits[:, -1, :].float(); last_logits[:, 0:2] = -1e9
        nxt_r = nucleus_sample(last_logits, top_p=0.90, temperature=1.0)
        cat = torch.cat([h[:, -1, :].float(), model.reg_emb(nxt_r).float()], dim=-1)
        p_lt = F.softplus(model.trav_head(cat).squeeze(-1)).clamp(0.0, 8.5)
        p_ls = F.softplus(model.stay_head(cat).squeeze(-1)).clamp(0.0, 8.5)
        # Phi_phys
        dist_m = torch.norm(centroids_m[nxt_r] - centroids_m[g["reg"][:, step - 1]], dim=-1)
        trav_h = torch.expm1(p_lt).clamp(min=0.5) / 60.0
        bad_speed = ((dist_m / 1000.0) / trav_h > v_max_kmh) & (dist_m > 5000.0)
        same = nxt_r == g["reg"][:, step - 1]
        consec_same = torch.where(same, consec_same + 1, torch.zeros_like(consec_same))
        phys_ok &= (~bad_speed) & (consec_same <= 6)
        # Phi_self
        topk_ids = torch.topk(last_logits, k=tau, dim=-1).indices
        if self_mode == "any":
            any_future_hit |= (topk_ids.unsqueeze(2) == real_suffix.unsqueeze(1)).any(dim=2).any(dim=1)
        elif self_mode == "step":
            fut = real_suffix[:, step - pref_len:]
            hit = (fut.unsqueeze(-1) == topk_ids.unsqueeze(1)).any(dim=-1).any(dim=-1)
            newly = step_alive & ~hit
            fail_step = torch.where(newly, torch.full_like(fail_step, step - pref_len), fail_step)
            step_alive &= hit
        dt_min = torch.expm1(p_lt) + torch.expm1(g["log_stay"][:, step - 1])
        nxt_hd = (g["hod"][:, step - 1] + (dt_min / 1440.0) * 2.0 * math.pi) % (2.0 * math.pi)
        g["reg"][:, step] = nxt_r; g["xy"][:, step] = centroids_norm[nxt_r]
        g["log_trav"][:, step] = p_lt; g["log_stay"][:, step] = p_ls; g["hod"][:, step] = nxt_hd
    if phys:
        passed &= phys_ok
    if self_mode == "any":
        passed &= any_future_hit
    elif self_mode == "step":
        passed &= step_alive
    keep_idx = torch.where(passed)[0]
    n_pass = int(len(keep_idx))
    if len(keep_idx) > target_n:
        keep_idx = keep_idx[torch.randperm(len(keep_idx), device=device)[:target_n]]
    new_pool = {k: torch.cat([pool[k], g[k][keep_idx]]) for k in ["reg", "xy", "log_trav", "log_stay", "hod", "vm"]}
    new_pool["w"] = torch.cat([pool["w"], torch.full((len(keep_idx),), w_syn, device=device)])
    st = {"raw_trials": int(M), "passed": n_pass, "pass_rate": round(n_pass / max(1, M), 4), "kept": int(len(keep_idx)),
          "phys_ok_rate": round(float(phys_ok.float().mean()), 4)}
    if self_mode == "any":
        st["self_ok_rate"] = round(float(any_future_hit.float().mean()), 4)
    if self_mode == "step":
        st["self_ok_rate"] = round(float(step_alive.float().mean()), 4)
        fs = fail_step[fail_step >= 0]
        st["mean_fail_step"] = round(float(fs.float().mean()), 2) if len(fs) else None
    return new_pool, st


# --------------------------------------------------------------------------------- VOLUNTEER NYC
@torch.no_grad()
def gen_nyc(model, is_volunteer, pool, c_m, c_norm, device, phys=True, self_mode="any", max_alpha=0.35, w_syn=0.5,
            v_max_kmh=120.0, tau=50, pref_len=16, gen_end=32, seed=100):
    """Copy of run_t4_nyc_poi_gen.generate_rsi_nyc (fidelity_control=True) with per-layer switches."""
    from run_trajgpt_geolife_rsi import nucleus_sample, set_seed
    from run_t4_generation_suite import merge_gen_splits
    set_seed(seed)
    model.eval()
    N, L = pool["reg"].shape
    target_n = int(round(N * max_alpha))
    n_trials = min(N * 2, target_n * 3)
    idx = torch.randint(0, N, (n_trials,), device=device)
    g = {k: pool[k][idx].clone() for k in ["reg", "xy", "log_trav", "log_stay", "hod", "vm"]}
    real_suffix = g["reg"][:, pref_len:gen_end].clone()
    M = g["reg"].size(0)
    z = None
    if is_volunteer:
        mu_p, lv_p = model.encode_posterior(*(g[k][:, :pref_len] for k in ["reg", "xy", "log_trav", "log_stay", "hod", "vm"]))
        z = mu_p + 0.5 * torch.exp(0.5 * lv_p) * torch.randn_like(mu_p)
    phys_ok = torch.ones(M, dtype=torch.bool, device=device)
    consec_same = torch.zeros(M, dtype=torch.long, device=device)
    any_future_hit = torch.zeros(M, dtype=torch.bool, device=device)
    step_alive = torch.ones(M, dtype=torch.bool, device=device)
    fail_step = torch.full((M,), -1, dtype=torch.long, device=device)
    for step in range(pref_len, gen_end):
        args = [g[k][:, :step] for k in ["reg", "xy", "log_trav", "log_stay", "hod", "vm"]]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            r_logits, h = model(*args, z=z) if is_volunteer else model(*args)
        last_logits = r_logits[:, -1, :].float(); last_logits[:, 0:2] = -1e9
        nxt_r = nucleus_sample(last_logits, top_p=0.90, temperature=1.0)
        cat = torch.cat([h[:, -1, :].float(), model.reg_emb(nxt_r).float()], dim=-1)
        p_lt = F.softplus(model.trav_head(cat).squeeze(-1)).clamp(0.0, 8.5)
        p_ls = F.softplus(model.stay_head(cat).squeeze(-1)).clamp(0.0, 8.5)
        prev_r = g["reg"][:, step - 1]
        dist_km = torch.norm(c_m[nxt_r] - c_m[prev_r], dim=-1) / 1000.0
        dt_hr = (torch.expm1(p_lt) + 1.0) / 60.0
        phys_ok &= (dist_km / dt_hr.clamp(min=0.05)) <= v_max_kmh
        same = nxt_r == prev_r
        consec_same = torch.where(same, consec_same + 1, torch.zeros_like(consec_same))
        phys_ok &= consec_same <= 4
        if step < gen_end - 1 and self_mode != "none":
            fut = real_suffix[:, (step - pref_len):]
            topk_ids = last_logits.topk(k=tau, dim=-1).indices
            hit = (fut.unsqueeze(-1) == topk_ids.unsqueeze(1)).any(dim=-1).any(dim=-1)
            if self_mode == "any":
                any_future_hit |= hit
            else:
                newly = step_alive & ~hit
                fail_step = torch.where(newly, torch.full_like(fail_step, step - pref_len), fail_step)
                step_alive &= hit
        dt_min = torch.expm1(p_lt) + torch.expm1(g["log_stay"][:, step - 1])
        nxt_hd = (g["hod"][:, step - 1] + (dt_min / 1440.0) * 2.0 * math.pi) % (2.0 * math.pi)
        g["reg"][:, step] = nxt_r; g["xy"][:, step] = c_norm[nxt_r]
        g["log_trav"][:, step] = p_lt; g["log_stay"][:, step] = p_ls; g["hod"][:, step] = nxt_hd
    pts = c_m[g["reg"][:, pref_len:gen_end]]
    rog = torch.sqrt(((pts - pts.mean(dim=1, keepdim=True)) ** 2).sum(dim=-1).mean(dim=-1))
    phys_ok &= rog >= 50.0
    passed = torch.ones(M, dtype=torch.bool, device=device)
    if phys:
        passed &= phys_ok
    if self_mode == "any":
        passed &= any_future_hit
    elif self_mode == "step":
        passed &= step_alive
    pass_idx = torch.where(passed)[0]
    pass_rate = float(len(pass_idx)) / max(1, M)
    fallback = False
    if len(pass_idx) == 0:  # same fallback as the original script
        pass_idx = torch.arange(min(target_n, M), device=device); fallback = True
    elif len(pass_idx) > target_n:
        pass_idx = pass_idx[torch.randperm(len(pass_idx), device=device)[:target_n]]
    syn = {k: g[k][pass_idx] for k in ["reg", "xy", "log_trav", "log_stay", "hod", "vm"]}
    st = {"n_trials": M, "n_passed": int(passed.sum().item()), "n_selected": int(len(pass_idx)), "pass_rate": round(pass_rate, 4),
          "phys_ok_rate": round(float(phys_ok.float().mean()), 4), "fallback_unfiltered": fallback}
    if self_mode == "any":
        st["self_ok_rate"] = round(float(any_future_hit.float().mean()), 4)
    if self_mode == "step":
        st["self_ok_rate"] = round(float(step_alive.float().mean()), 4)
        fs = fail_step[fail_step >= 0]
        st["mean_fail_step"] = round(float(fs.float().mean()), 2) if len(fs) else None
    return merge_gen_splits(pool, syn, w_syn=w_syn), st


# ---------------------------------------------------------------------------------------- runners
def setup(combo, device):
    if combo == "rotan_nyc":
        from run_rotan_rsi import ROTAN, evaluate_rotan, load_checkin_tensors, train_rotan
        splits, num_locs, num_users, c_deg, c_norm = load_checkin_tensors(f"{DATA_DIR}/nyc.pkl", max_len=64, device=device)
        make = lambda: ROTAN(num_locs, num_users).to(device)
        fit = lambda m, tr, tag, **kw: train_rotan(m, tr, splits["val"], c_norm, device, tag=tag, **kw)
        ev = lambda m: evaluate_rotan(m, splits["test"], c_norm)
        return dict(splits=splits, tr=splits["train"], make=make, fit=fit, ev=ev, c_deg=c_deg, c_norm=c_norm,
                    tau=max(5, min(50, int(0.005 * num_locs))), N0=len(splits["train"]["uids"]))
    if combo == "trajgpt_geolife":
        from run_trajgpt_geolife_rsi import TrajGPTVisit, build_geolife_tensors, evaluate_trajgpt_geolife, train_trajgpt
        splits, num_vocab, c_m, c_norm = build_geolife_tensors(f"{DATA_DIR}/geolife_trajgpt", win_len=64, stride=16, device=device)
        make = lambda: TrajGPTVisit(num_vocab, max_len=64).to(device)
        fit = lambda m, tr, tag, **kw: train_trajgpt(m, tr, splits["val"], c_m, c_norm, num_vocab, device, tag=tag, **kw)
        ev = lambda m: evaluate_trajgpt_geolife(m, splits["test"], c_m, c_norm, num_vocab, device, gen_eval=True, seed=777)
        return dict(tr=splits["train"], make=make, fit=fit, ev=ev, c_m=c_m, c_norm=c_norm)
    if combo == "volunteer_nyc":
        from run_t4_nyc_poi_gen import build_nyc_poi_tensors
        from run_t4_generation_suite import VOLUNTEER, evaluate_volunteer, train_volunteer
        tr, va, te, c_m, c_norm, num_vocab, meta = build_nyc_poi_tensors(f"{DATA_DIR}/nyc.pkl", win_len=32, stride=16, device=device)
        make = lambda: VOLUNTEER(num_vocab, d_model=256, d_latent=64, dropout=0.15).to(device)
        fit = lambda m, trd, lr, max_ep: train_volunteer(m, trd, va, c_m, c_norm, num_vocab, device, max_epochs=max_ep, batch_size=128, lr=lr, patience=10, eval_every=2)
        ev = lambda m: evaluate_volunteer(m, te, c_m, c_norm, num_vocab, device, gen_eval=True, seed=777)
        return dict(tr=tr, make=make, fit=fit, ev=ev, c_m=c_m, c_norm=c_norm, meta=meta)
    raise ValueError(combo)


def run_base(combo, device, ckpt, out_p, smoke=False):
    from run_rotan_rsi import set_seed
    S = setup(combo, device)
    set_seed(42)
    m = S["make"]()
    if combo == "volunteer_nyc":
        m, info = S["fit"](m, S["tr"], 1.5e-3, 2 if smoke else 70)
    else:
        m, info = S["fit"](m, S["tr"], f"{combo}-Base", **({"max_epochs": 2} if smoke else {}))
    te = S["ev"](m)
    torch.save(m.state_dict(), ckpt)
    dump({"combo": combo, "train": info, "test": te, "ckpt": ckpt}, out_p)
    print(f"[{combo} Base] {te}", flush=True)


def run_variant(combo, variant, device, ckpt, base_json, out_p, iters, smoke=False):
    from run_rotan_rsi import set_seed
    S = setup(combo, device)
    fl = FLAGS[variant]
    t0 = time.time()
    base = json.load(open(base_json))
    bm = S["make"](); bm.load_state_dict(torch.load(ckpt, map_location=device))
    res = {"combo": combo, "variant": variant, "flags": fl, "seed": 42, "smoke": smoke,
           "iters": [{"iter": 0, "n": None, "train": base["train"], "test": base["test"]}]}
    cm = copy.deepcopy(bm)
    tr0 = S["tr"]
    if combo == "rotan_nyc":
        res["iters"][0]["n"] = S["N0"]
        pool = {k: v.clone() for k, v in tr0.items()}
        per_iter_add = int(round(S["N0"] * 0.25))
        res["tau"] = S["tau"]
        for it in range(1, iters + 1):
            pool, gs = gen_rotan(cm, pool, S["c_deg"], S["c_norm"], device, phys=fl["phys"], use_self=fl["self_mode"] != "none",
                                 tau=S["tau"], top_k=10, target_add=per_iter_add, w_syn=0.5, seed=42 + it * 100)
            set_seed(42 + it)
            nm = S["make"]()
            nm, ti = S["fit"](nm, pool, f"rotan-{variant}-It{it}", **({"max_epochs": 2} if smoke else {}))
            te = S["ev"](nm)
            res["iters"].append({"iter": it, "n": int(len(pool["uids"])), "gen": gs, "train": ti, "test": te})
            cm = nm
            print(f"[rotan {variant} It{it}] gen={gs} TEST {te}", flush=True)
            dump(res, out_p)
    elif combo == "trajgpt_geolife":
        res["iters"][0]["n"] = int(len(tr0["reg"]))
        pool = {k: v.clone() for k, v in tr0.items()}
        for it in range(1, iters + 1):
            pool, gs = gen_trajgpt_geolife(cm, pool, S["c_m"], S["c_norm"], device, phys=fl["phys"], self_mode=fl["self_mode"],
                                           max_alpha=0.35, w_syn=0.5, v_max_kmh=120.0, tau=20, seed=42 + it * 100)
            set_seed(42 + it)
            nm = S["make"]()
            nm, ti = S["fit"](nm, pool, f"geolife-{variant}-It{it}", **({"max_epochs": 2} if smoke else {}))
            te = S["ev"](nm)
            res["iters"].append({"iter": it, "n": int(len(pool["reg"])), "gen": gs, "train": ti, "test": te})
            cm = nm
            print(f"[geolife {variant} It{it}] gen={gs} MeanJSD={te['mean_jsd']:.5f}", flush=True)
            dump(res, out_p)
    else:  # volunteer_nyc, FT arm of run_t4_nyc_poi_gen.py
        res["iters"][0]["n"] = int(len(tr0["reg"]))
        res["note"] = "pool = original train set every round (as in run_t4_nyc_poi_gen.py ST-RSI-FT)"
        for it in range(1, iters + 1):
            aug, gs = gen_nyc(cm, True, tr0, S["c_m"], S["c_norm"], device, phys=fl["phys"], self_mode=fl["self_mode"],
                              max_alpha=0.35, w_syn=0.5, v_max_kmh=120.0, tau=50, seed=500 + it)
            set_seed(142 + it)
            nm = S["make"](); nm.load_state_dict(copy.deepcopy(cm.state_dict()))
            nm, ti = S["fit"](nm, aug, 3e-4, 2 if smoke else 30)
            te = S["ev"](nm)
            res["iters"].append({"iter": it, "n": int(len(aug["reg"])), "gen": gs, "train": ti, "test": te})
            cm = nm
            print(f"[volunteer {variant} It{it}] gen={gs} MeanJSD={te['mean_jsd']:.5f}", flush=True)
            dump(res, out_p)
    res["elapsed_sec"] = round(time.time() - t0, 1)
    res["done"] = True
    dump(res, out_p)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--job", choices=["base", "variant"], required=True)
    p.add_argument("--combo", choices=["rotan_nyc", "trajgpt_geolife", "volunteer_nyc"], required=True)
    p.add_argument("--variant", choices=list(FLAGS), default="full")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--dir", required=True)
    p.add_argument("--iters", type=int, default=None)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    dev = torch.device(f"cuda:{a.gpu}")
    os.makedirs(a.dir, exist_ok=True)
    ckpt = os.path.join(a.dir, f"base__{a.combo}.pt")
    base_json = os.path.join(a.dir, f"base__{a.combo}.json")
    if a.job == "base":
        run_base(a.combo, dev, ckpt, base_json, smoke=a.smoke)
    else:
        iters = a.iters or {"rotan_nyc": 6, "trajgpt_geolife": 6, "volunteer_nyc": 3}[a.combo]
        out_p = os.path.join(a.dir, f"{a.combo}__{a.variant}.json")
        if os.path.exists(out_p) and not a.smoke:
            sys.exit(f"refuse to overwrite {out_p}")
        run_variant(a.combo, a.variant, dev, ckpt, base_json, out_p, iters, smoke=a.smoke)
    print("DONE", a.job, a.combo, a.variant, flush=True)
