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


from run_s2tul_rsi import S2TUL, evaluate_s2tul, generate_s2tul_rsi, load_tul_tensors, set_seed, train_s2tul
from run_maintul_and_brightkite import MainTUL, train_maintul


def run_tul_6iter(model_name, splits, num_locs, num_users, c_norm, device, res_all, out_path, iters=6):
    t0 = time.time()
    tau = max(5, min(50, int(0.005 * num_locs)))
    cls = MainTUL if model_name == "maintul" else S2TUL
    trainer = train_maintul if model_name == "maintul" else train_s2tul

    set_seed(42)
    bm = cls(num_locs, num_users).to(device)
    bm, _ = trainer(bm, splits["train"], splits["val"], c_norm, device, tag=f"{model_name}-NYC-Base")
    b0 = evaluate_s2tul(bm, splits["test"], c_norm)
    print(f"[{model_name}-NYC Base] A1={b0['acc@1']} A5={b0['acc@5']} F1={b0['macro_f1']}", flush=True)

    out = {"model": model_name, "city": "nyc", "tau": tau,
           "st_rsi": [{"iter": 0, "n": int(splits["train"]["uids"].size(0)), "test": b0}],
           "no_fidelity": [{"iter": 0, "n": int(splits["train"]["uids"].size(0)), "test": b0}]}
    res_all[f"{model_name}_nyc"] = out
    json.dump(res_all, open(out_path, "w"), indent=2)

    for arm, use_f in [("st_rsi", True), ("no_fidelity", False)]:
        cm = copy.deepcopy(bm)
        pool = {k: v.clone() for k, v in splits["train"].items()}
        for it in range(1, iters + 1):
            pool, _ = generate_s2tul_rsi(
                cm, pool, c_norm, device,
                fidelity_control=use_f, tau=tau, top_k=5,
                max_alpha=0.25, w_syn=0.5, seed=42 + it * 100 + (0 if use_f else 50)
            )
            set_seed(42 + it)
            nm = cls(num_locs, num_users).to(device)
            nm, _ = trainer(nm, pool, splits["val"], c_norm, device, tag=f"{model_name}-NYC-{arm}-It{it}")
            tr = evaluate_s2tul(nm, splits["test"], c_norm)
            out[arm].append({"iter": it, "n": int(pool["uids"].size(0)), "test": tr})
            cm = nm
            print(f"[{model_name}-NYC {arm} It{it}] A1={tr['acc@1']} A5={tr['acc@5']} F1={tr['macro_f1']}", flush=True)
            json.dump(res_all, open(out_path, "w"), indent=2)
    out["elapsed_sec"] = round(time.time() - t0, 1)
    json.dump(res_all, open(out_path, "w"), indent=2)
    return out


def main():
    dev = torch.device(f"cuda:{GPU}")
    out_path = f"{ROOT_DIR}/outputs/paper_suite/tul_nyc_6iter_s42.json"
    splits, num_locs, num_users, c_norm = load_tul_tensors(f"{DATA_DIR}/nyc.pkl", max_len=64, device=dev)
    res = {}
    run_tul_6iter("maintul", splits, num_locs, num_users, c_norm, dev, res, out_path, iters=6)
    run_tul_6iter("s2tul", splits, num_locs, num_users, c_norm, dev, res, out_path, iters=6)
    print(f"ALL 6-ITER TUL NYC DONE -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
