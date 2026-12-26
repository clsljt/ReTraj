import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repo root
from retraj_paths import ROOT_DIR, DATA_DIR, GPU
import copy
import json
import os
import sys
import time

import torch


from run_rotan_rsi import evaluate_rotan, generate_rotan_causal_rsi, load_checkin_tensors, set_seed, train_rotan
from run_getnext_rsi import GETNext, build_flow_graph_sparse


def run_city_dyn(city, pkl_path, device, iters=3):
    t0 = time.time()
    splits, num_locs, num_users, c_deg, c_norm = load_checkin_tensors(pkl_path, max_len=64, device=device)
    tau = max(5, min(50, int(0.005 * num_locs)))
    adj0 = build_flow_graph_sparse(splits["train"]["in_locs"], splits["train"]["tgt_locs"], num_locs, device)

    set_seed(42)
    bm = GETNext(num_locs, num_users, adj0).to(device)
    bm, _ = train_rotan(bm, splits["train"], splits["val"], c_norm, device, tag=f"GETNextDyn-{city}-Base")
    b0 = evaluate_rotan(bm, splits["test"], c_norm)
    print(f"[GETNextDyn-{city} Base] A1={b0['acc@1']} A5={b0['acc@5']} MRR={b0['mrr']}", flush=True)

    out = {"city": city, "tau": tau, "st_rsi": [{"iter": 0, "n": int(splits["train"]["in_locs"].size(0)), "test": b0}],
           "no_fidelity": [{"iter": 0, "n": int(splits["train"]["in_locs"].size(0)), "test": b0}]}

    for arm, use_f in [("st_rsi", True), ("no_fidelity", False)]:
        cm = copy.deepcopy(bm)
        pool = {k: v.clone() for k, v in splits["train"].items()}
        for it in range(1, iters + 1):
            pool, st = generate_rotan_causal_rsi(
                cm, pool, c_deg, c_norm, device,
                fidelity_control=use_f, tau=tau, top_k=5, 
                max_alpha=0.25, w_syn=0.5, seed=42 + it * 100 + (0 if use_f else 50)
            )
            # Rebuild flow graph dynamically on densified pool D_k
            adj_k = build_flow_graph_sparse(pool["in_locs"], pool["tgt_locs"], num_locs, device)
            set_seed(42 + it)
            nm = GETNext(num_locs, num_users, adj_k).to(device)
            nm, _ = train_rotan(nm, pool, splits["val"], c_norm, device, tag=f"GETNextDyn-{city}-{arm}-It{it}")
            tr = evaluate_rotan(nm, splits["test"], c_norm)
            out[arm].append({"iter": it, "n": int(pool["in_locs"].size(0)), "test": tr})
            cm = nm
            print(f"[GETNextDyn-{city} {arm} It{it}] A1={tr['acc@1']} A5={tr['acc@5']} MRR={tr['mrr']}", flush=True)
    out["elapsed_sec"] = round(time.time() - t0, 1)
    return out


def main():
    dev = torch.device(f"cuda:{GPU}")
    res = {
        "sydney": run_city_dyn("sydney", f"{DATA_DIR}/sydney.pkl", dev, iters=3),
        "nyc": run_city_dyn("nyc", f"{DATA_DIR}/nyc.pkl", dev, iters=3),
    }
    out_path = f"{ROOT_DIR}/outputs/paper_suite/getnext_dyngraph_3iter_s42.json"
    json.dump(res, open(out_path, "w"), indent=2)
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
