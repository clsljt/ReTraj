import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repo root
from retraj_paths import ROOT_DIR, DATA_DIR, GPU
import copy
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

from run_trajgpt_geolife_rsi import (
    TrajGPTVisit,
    build_geolife_tensors,
    evaluate_trajgpt_geolife,
    nucleus_sample,
    set_seed,
    train_trajgpt,
)
from run_t4_generation_suite import VOLUNTEER, evaluate_volunteer, train_volunteer


@torch.no_grad()
def gen_physics_only(model, is_vae, pool, c_m, c_norm, device, max_alpha=0.35, w_syn=0.5, v_max_kmh=120.0, seed=100):
    """Pure Physics-Only Guardrail (Kinematic Speed + Loop rejection, NO future-hit tail truncation!)."""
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

    M = g_reg.size(0)
    z = None
    if is_vae:
        mu_p, lv_p = model.encode_posterior(g_reg[:, :pref_len], g_xy[:, :pref_len], g_lt[:, :pref_len], g_ls[:, :pref_len], g_hd[:, :pref_len], g_vm[:, :pref_len])
        z = mu_p + 0.5 * torch.exp(0.5 * lv_p) * torch.randn_like(mu_p)

    passed = torch.ones(M, dtype=torch.bool, device=device)
    consec_same = torch.zeros(M, dtype=torch.long, device=device)

    for step in range(pref_len, gen_end):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if is_vae:
                r_logits, h = model(g_reg[:, :step], g_xy[:, :step], g_lt[:, :step], g_ls[:, :step], g_hd[:, :step], g_vm[:, :step], z=z)
            else:
                r_logits, h = model(g_reg[:, :step], g_xy[:, :step], g_lt[:, :step], g_ls[:, :step], g_hd[:, :step], g_vm[:, :step])
        last_logits = r_logits[:, -1, :].float()
        last_logits[:, 0:2] = -1e9
        nxt_r = nucleus_sample(last_logits, top_p=0.90, temperature=1.0)
        cat = torch.cat([h[:, -1, :].float(), model.reg_emb(nxt_r).float()], dim=-1)
        p_lt = F.softplus(model.trav_head(cat).squeeze(-1)).clamp(0.0, 8.5)
        p_ls = F.softplus(model.stay_head(cat).squeeze(-1)).clamp(0.0, 8.5)

        # Pure physics-only guardrail: reject impossible teleports (>120 km/h & >5km) & infinite loops (>6 repeats)
        dist_m = torch.norm(c_m[nxt_r] - c_m[g_reg[:, step - 1]], dim=-1)
        trav_h = torch.expm1(p_lt).clamp(min=0.5) / 60.0
        passed &= ~(((dist_m / 1000.0) / trav_h > v_max_kmh) & (dist_m > 5000.0))
        consec_same = torch.where(nxt_r == g_reg[:, step - 1], consec_same + 1, torch.zeros_like(consec_same))
        passed &= (consec_same <= 6)

        dt_min = torch.expm1(p_lt) + torch.expm1(g_ls[:, step - 1])
        nxt_hd = (g_hd[:, step - 1] + (dt_min / 1440.0) * 2.0 * math.pi) % (2.0 * math.pi)
        g_reg[:, step], g_xy[:, step], g_lt[:, step], g_ls[:, step], g_hd[:, step] = nxt_r, c_norm[nxt_r], p_lt, p_ls, nxt_hd

    keep_idx = torch.where(passed)[0]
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
    }, {"raw_trials": int(M), "passed": int(passed.sum().item()), "kept": int(len(keep_idx))}


def main():
    t0 = time.time()
    device = torch.device(f"cuda:{GPU}")
    splits, num_vocab, c_m, c_norm = build_geolife_tensors(f"{DATA_DIR}/geolife_trajgpt", win_len=64, stride=16, device=device)
    tr = splits["train"]
    out = {"dataset": "geolife_trajgpt", "volunteer_phys_only": [], "trajgpt_phys_only": []}

    # 1. VOLUNTEER Physics-Only 6-Iter
    print("\n=== [1] VOLUNTEER Pure Physics-Only Guardrail (6-Iter) ===", flush=True)
    set_seed(42)
    bm = VOLUNTEER(num_vocab).to(device)
    bm, _ = train_volunteer(bm, tr, splits["val"], c_m, c_norm, num_vocab, device)
    bte = evaluate_volunteer(bm, splits["test"], c_m, c_norm, num_vocab, device, gen_eval=True, seed=777)
    out["volunteer_phys_only"].append({"iter": 0, "n": len(tr["reg"]), "test": bte})
    print(f"  [VOL-Phys It0] Loc={bte['loc_jsd']:.5f} Dist={bte['dist_jsd']:.5f} Rad={bte['rad_jsd']:.5f} Dur={bte['dur_jsd']:.5f} MeanJSD={bte['mean_jsd']:.5f}", flush=True)

    cm = copy.deepcopy(bm)
    pool = {k: v.clone() for k, v in tr.items()}
    for it in range(1, 7):
        pool, gst = gen_physics_only(cm, True, pool, c_m, c_norm, device, max_alpha=0.35, w_syn=0.5, v_max_kmh=120.0, seed=42 + it * 100)
        set_seed(42 + it)
        nm = VOLUNTEER(num_vocab).to(device)
        nm, _ = train_volunteer(nm, pool, splits["val"], c_m, c_norm, num_vocab, device)
        te_i = evaluate_volunteer(nm, splits["test"], c_m, c_norm, num_vocab, device, gen_eval=True, seed=777)
        out["volunteer_phys_only"].append({"iter": it, "n": len(pool["reg"]), "gen": gst, "test": te_i})
        cm = nm
        print(f"  [VOL-Phys It{it}] pass={gst['passed']}/{gst['raw_trials']} | Loc={te_i['loc_jsd']:.5f} Dist={te_i['dist_jsd']:.5f} Rad={te_i['rad_jsd']:.5f} Dur={te_i['dur_jsd']:.5f} MeanJSD={te_i['mean_jsd']:.5f}", flush=True)

    # 2. TrajGPT Physics-Only 6-Iter
    print("\n=== [2] TrajGPT Pure Physics-Only Guardrail (6-Iter) ===", flush=True)
    set_seed(42)
    bm2 = TrajGPTVisit(num_vocab, max_len=64).to(device)
    bm2, _ = train_trajgpt(bm2, tr, splits["val"], c_m, c_norm, num_vocab, device)
    bte2 = evaluate_trajgpt_geolife(bm2, splits["test"], c_m, c_norm, num_vocab, device, gen_eval=True, seed=777)
    out["trajgpt_phys_only"].append({"iter": 0, "n": len(tr["reg"]), "test": bte2})
    print(f"  [GPT-Phys It0] Loc={bte2['loc_jsd']:.5f} Dist={bte2['dist_jsd']:.5f} Rad={bte2['rad_jsd']:.5f} Dur={bte2['dur_jsd']:.5f} MeanJSD={bte2['mean_jsd']:.5f}", flush=True)

    cm2 = copy.deepcopy(bm2)
    pool2 = {k: v.clone() for k, v in tr.items()}
    for it in range(1, 7):
        pool2, gst2 = gen_physics_only(cm2, False, pool2, c_m, c_norm, device, max_alpha=0.35, w_syn=0.5, v_max_kmh=120.0, seed=42 + it * 100)
        set_seed(42 + it)
        nm2 = TrajGPTVisit(num_vocab, max_len=64).to(device)
        nm2, _ = train_trajgpt(nm2, pool2, splits["val"], c_m, c_norm, num_vocab, device)
        te_i2 = evaluate_trajgpt_geolife(nm2, splits["test"], c_m, c_norm, num_vocab, device, gen_eval=True, seed=777)
        out["trajgpt_phys_only"].append({"iter": it, "n": len(pool2["reg"]), "gen": gst2, "test": te_i2})
        cm2 = nm2
        print(f"  [GPT-Phys It{it}] pass={gst2['passed']}/{gst2['raw_trials']} | Loc={te_i2['loc_jsd']:.5f} Dist={te_i2['dist_jsd']:.5f} Rad={te_i2['rad_jsd']:.5f} Dur={te_i2['dur_jsd']:.5f} MeanJSD={te_i2['mean_jsd']:.5f}", flush=True)

    out["elapsed_sec"] = round(time.time() - t0, 1)
    out_path = f"{ROOT_DIR}/outputs/paper_suite/task4_generation_phys_only_s42.json"
    json.dump(out, open(out_path, "w"), indent=2)
    print(f"Saved -> {out_path} in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
