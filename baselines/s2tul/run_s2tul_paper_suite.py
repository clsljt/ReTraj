import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repo root
from retraj_paths import ROOT_DIR, DATA_DIR, GPU
import copy
import json
import sys
import numpy as np
import torch

from run_s2tul_rsi import S2TUL, evaluate_s2tul, generate_s2tul_rsi, load_tul_tensors, set_seed, train_s2tul


def make_heuristic_da(tr_dict, device, alpha=0.5, w_syn=0.5, seed=42):
    """Heuristic DA baseline: random token drop/swap (standard TrajAgent/heuristic check-in DA)."""
    set_seed(seed)
    N, L = tr_dict["locs"].shape
    k = int(round(N * alpha))
    idx = torch.randperm(N, device=device)[:k]
    lo = tr_dict["locs"][idx].clone()
    ti = tr_dict["times"][idx].clone()
    vm = tr_dict["vm"][idx].clone()
    ui = tr_dict["uids"][idx].clone()
    # Randomly drop 20% of POIs (replace with MASK/0) or swap adjacent POIs
    for i in range(k):
        L_i = int(vm[i].sum().item())
        if L_i >= 3:
            p = torch.randint(0, L_i - 1, (1,)).item()
            lo[i, p], lo[i, p + 1] = lo[i, p + 1].clone(), lo[i, p].clone()
    return {
        "locs": torch.cat([tr_dict["locs"], lo]),
        "times": torch.cat([tr_dict["times"], ti]),
        "vm": torch.cat([tr_dict["vm"], vm]),
        "uids": torch.cat([tr_dict["uids"], ui]),
        "w": torch.cat([tr_dict["w"], torch.full((k,), w_syn, device=device)]),
    }


def run_suite(city, pkl_path, device):
    splits, num_locs, num_users, c_norm = load_tul_tensors(pkl_path, max_len=64, device=device)
    tau = max(5, min(50, int(0.005 * num_locs)))
    out = {"city": city, "tau": tau, "seeds": {}, "multi_iter": {}}

    # 1. 3-Seed Main Table (Base, Heuristic-Swap, ST-RSI, No-Fidelity)
    for s in [42, 43, 44]:
        set_seed(s)
        bm = S2TUL(num_locs, num_users).to(device)
        bm, _ = train_s2tul(bm, splits["train"], splits["val"], c_norm, device, tag=f"S2TUL-{city}-Base-s{s}")
        br = evaluate_s2tul(bm, splits["test"], c_norm)

        # Heuristic Swap
        h_comb = make_heuristic_da(splits["train"], device, alpha=0.5, w_syn=0.5, seed=s + 50)
        set_seed(s)
        hm = S2TUL(num_locs, num_users).to(device)
        hm, _ = train_s2tul(hm, h_comb, splits["val"], c_norm, device, tag=f"S2TUL-{city}-Heur-s{s}")
        hr = evaluate_s2tul(hm, splits["test"], c_norm)

        # ST-RSI
        r_comb, r_st = generate_s2tul_rsi(bm, splits["train"], c_norm, device, fidelity_control=True, tau=tau, top_k=5, max_alpha=0.5, w_syn=0.5, seed=s + 100)
        set_seed(s)
        rm = S2TUL(num_locs, num_users).to(device)
        rm, _ = train_s2tul(rm, r_comb, splits["val"], c_norm, device, tag=f"S2TUL-{city}-STRSI-s{s}")
        rr = evaluate_s2tul(rm, splits["test"], c_norm)

        # No-Fidelity
        n_comb, _ = generate_s2tul_rsi(bm, splits["train"], c_norm, device, fidelity_control=False, top_k=5, max_alpha=r_st["alpha"], w_syn=0.5, seed=s + 200)
        set_seed(s)
        nm = S2TUL(num_locs, num_users).to(device)
        nm, _ = train_s2tul(nm, n_comb, splits["val"], c_norm, device, tag=f"S2TUL-{city}-NoFid-s{s}")
        nr = evaluate_s2tul(nm, splits["test"], c_norm)

        out["seeds"][str(s)] = {"base": br, "heuristic": hr, "st_rsi": rr, "no_fidelity": nr}
        print(f"[S2TUL-{city} s={s}] Base={br['acc@1']}/{br['acc@5']} Heur={hr['acc@1']}/{hr['acc@5']} STRSI={rr['acc@1']}/{rr['acc@5']} NoFid={nr['acc@1']}/{nr['acc@5']}", flush=True)

    # Aggregate 3-seed
    summ = {}
    for meth in ["base", "heuristic", "st_rsi", "no_fidelity"]:
        summ[meth] = {}
        for met in ["acc@1", "acc@5", "mrr", "macro_f1"]:
            vals = [out["seeds"][str(s)][meth][met] for s in [42, 43, 44]]
            summ[meth][met] = f"{np.mean(vals):.4f} +/- {np.std(vals, ddof=1):.4f}"
    out["summary_3seed"] = summ

    # 2. Multi-Iter (Iter 0 -> 3, seed=42, Sydney only to keep fast)
    if city == "sydney":
        set_seed(42)
        bm = S2TUL(num_locs, num_users).to(device)
        bm, _ = train_s2tul(bm, splits["train"], splits["val"], c_norm, device, tag="S2TUL-MI-Iter0")
        b0 = evaluate_s2tul(bm, splits["test"], c_norm)
        out["multi_iter"] = {"st_rsi": [{"iter": 0, "test": b0}], "no_fidelity": [{"iter": 0, "test": b0}]}
        for arm, use_f in [("st_rsi", True), ("no_fidelity", False)]:
            cm = copy.deepcopy(bm)
            pool = {k: v.clone() for k, v in splits["train"].items()}
            for it in [1, 2, 3, 4, 5, 6]:
                pool, _ = generate_s2tul_rsi(cm, pool, c_norm, device, fidelity_control=use_f, tau=tau, top_k=5, max_alpha=0.25, w_syn=0.5, seed=42 + it * 100 + (0 if use_f else 50))
                set_seed(42 + it)
                nm = S2TUL(num_locs, num_users).to(device)
                nm, _ = train_s2tul(nm, pool, splits["val"], c_norm, device, tag=f"S2TUL-MI-{arm}-It{it}")
                tr = evaluate_s2tul(nm, splits["test"], c_norm)
                out["multi_iter"][arm].append({"iter": it, "n": len(pool["uids"]), "test": tr})
                cm = nm
                print(f"[S2TUL-MI {arm} It{it}] {tr}", flush=True)

    json.dump(out, open(f"{ROOT_DIR}/outputs/paper_suite/s2tul_paper_{city}.json", "w"), indent=2)
    print(f"Saved S2TUL paper suite ({city})!", flush=True)


if __name__ == "__main__":
    dev = torch.device(f"cuda:{GPU}")
    run_suite("sydney", f"{DATA_DIR}/sydney.pkl", dev)
    run_suite("nyc", f"{DATA_DIR}/nyc.pkl", dev)
