"""Trajectory recovery on Chengdu (TrajBERT, TERI), 2k training trajectories, 50% missing points.

The base model is trained once; three arms start from it, 6 rounds each:
  retrain  ReTraj: a new model is trained on the enlarged data each round
  ft       ReTraj-FT: training continues from the previous round's weights
  nofid    no fidelity control (retrained)
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # repo root
import argparse
import copy
import time

import numpy as np
import torch

from retraj_paths import RAW_DIR
from common import save_json, set_seed
from trajbert import SpatialGridMapper

FT = dict(lr=2e-4, max_epochs=40, patience=8)


def load(city, cell_deg, device):
    bd = f"{RAW_DIR}/{city}/TrajBERT"
    tr, te = np.load(f"{bd}/TrajBERT_{city}_train.npz"), np.load(f"{bd}/TrajBERT_{city}_test.npz")
    full = tr["traj"] + tr["miss_label"]; valid = (tr["attn_mask"] | tr["miss_mask"]).astype(np.int64)
    vs = len(full) - 2000
    trf, trv = full[:2000], valid[:2000]
    vaf, vaa, vam, vav = full[vs:], tr["attn_mask"][vs:], tr["miss_mask"][vs:], valid[vs:]
    tef, tea, tem = te["traj"] + te["miss_label"], te["attn_mask"], te["miss_mask"]; tev = (tea | tem).astype(np.int64)
    mp = SpatialGridMapper(cell_deg=cell_deg); mp.fit(trf, trv)
    T = lambda x, dt=torch.float32: torch.tensor(x, dtype=dt, device=device)
    g = lambda f, v: T(mp.encode_grids(f, v), torch.long)
    cd = lambda f: T(np.transpose(f, (0, 2, 1)))
    cn = lambda f: T(mp.normalize_coords(np.transpose(f, (0, 2, 1))))
    D = dict(mp=mp, tr_g=g(trf, trv), tr_cn=cn(trf), tr_cd=cd(trf), tr_v=T(trv, torch.long))
    D["vp"] = (g(vaf, vav), cn(vaf), cd(vaf), T(vaa, torch.long), T(vam, torch.long))
    D["tp"] = (g(tef, tev), cn(tef), cd(tef), T(tea, torch.long), T(tem, torch.long))
    return D


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["trajbert", "teri"], required=True)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default=None, help="result file (default: outputs/recovery/<model>_s<seed>.json)")
    p.add_argument("--iters", type=int, default=6)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    dev = torch.device(f"cuda:{a.gpu}")
    out = a.out or f"outputs/recovery/{a.model}_s{a.seed}.json"
    D = load("chengdu", 0.001, dev); mp = D["mp"]
    sm = {"max_epochs": 2} if a.smoke else {}
    iters = 1 if a.smoke else a.iters

    if a.model == "trajbert":
        from trajbert import TrajBERT, evaluate_trajbert, generate_trajbert, train_trajbert
        # the TrajBERT trainer batches from CPU tensors
        for k in ("tr_g", "tr_cn", "tr_cd", "tr_v"): D[k] = D[k].cpu()
        D["vp"] = tuple(x.cpu() for x in D["vp"]); D["tp"] = tuple(x.cpu() for x in D["tp"])
        make = lambda: TrajBERT(mp.num_vocab, max_len=150, d_model=256, nhead=8, num_layers=4, dropout=0.1).to(dev)
        base_kw = dict(max_epochs=200, batch_size=64, lr=1e-3, patience=15, lr_patience=6)
        ft_kw = dict(max_epochs=FT["max_epochs"], batch_size=64, lr=FT["lr"], patience=FT["patience"], lr_patience=6)
        def fit(m, g, c, v, w, kw, tag):
            kw = {**kw, **sm}
            return train_trajbert(m, mp, g, c, v, w, D["vp"], dev, tag=tag, **kw)
        ev = lambda m: evaluate_trajbert(m, mp, *D["tp"], device=dev)
        def gen(m, pg, pcn, pcd, pv, use_f, vmae, sd):
            return generate_trajbert(m, mp, pg, pcn, pcd, pv, dev, fidelity_control=use_f, tau=3,
                                                max_anchor_mae_m=max(100.0, vmae * 1.05), min_anchor_top_tau_rate=0.75,
                                                top_k=3 if use_f else 5, trials_per_traj=2, max_count=600, seed=sd)
        ones = lambda n: torch.ones(n); full = lambda n, x: torch.full((n,), x)
    else:
        from teri import TERI, generate_teri, train_teri
        from trajbert import evaluate_gpu_resident
        make = lambda: TERI(mp.num_vocab).to(dev)
        base_kw = {}; ft_kw = dict(max_epochs=FT["max_epochs"], lr=FT["lr"], patience=FT["patience"], eval_every=2)
        def fit(m, g, c, v, w, kw, tag):
            return train_teri(m, mp, g, c, v, w, D["vp"], dev, tag=tag, **{**kw, **sm})
        ev = lambda m: evaluate_gpu_resident(m, mp, D["tp"])
        def gen(m, pg, pcn, pcd, pv, use_f, vmae, sd):
            return generate_teri(m, mp, pg, pcn, pcd, pv, dev, fidelity_control=use_f, tau=5,
                                                  max_anchor_mae_m=max(100.0, vmae * 1.25), min_rate=0.65, top_k=5, max_count=800, seed=sd)
        ones = lambda n: torch.ones(n, device=dev); full = lambda n, x: torch.full((n,), x, device=dev)

    t0 = time.time()
    set_seed(a.seed)
    bm = make()
    bm, bi = fit(bm, D["tr_g"], D["tr_cn"], D["tr_v"], ones(2000), base_kw, f"recovery-{a.model}-Base")
    br = ev(bm)
    print(f"[{a.model} Base] {br}", flush=True)
    res = {"model": a.model, "city": "chengdu", "seed": a.seed, "smoke": a.smoke,
           "base": {"train": bi, "test": br}, "retrain": [], "ft": [], "nofid": []}
    save_json(res, out)
    for arm in ("retrain", "ft", "nofid"):
        use_f = arm != "nofid"
        cm, cmae = copy.deepcopy(bm), bi["best_val_mae"]
        pg, pcn, pcd, pv, pw = D["tr_g"].clone(), D["tr_cn"].clone(), D["tr_cd"].clone(), D["tr_v"].clone(), ones(2000)
        for it in range(1, iters + 1):
            sg, scn, sv, gs = gen(cm, pg, pcn, pcd, pv, use_f, cmae, a.seed + it * 100 + (0 if use_f else 50))
            scd = mp.denormalize_coords_torch(scn)
            pg, pcn, pcd, pv = torch.cat([pg, sg]), torch.cat([pcn, scn]), torch.cat([pcd, scd]), torch.cat([pv, sv])
            pw = torch.cat([pw, full(len(sg), 0.5)])
            set_seed(a.seed + it)
            if arm == "ft":
                nm, ni = fit(copy.deepcopy(cm), pg, pcn, pv, pw, ft_kw, f"recovery-{a.model}-ft-It{it}")
            else:
                nm, ni = fit(make(), pg, pcn, pv, pw, base_kw, f"recovery-{a.model}-{arm}-It{it}")
            tr = ev(nm)
            print(f"[{a.model} {arm} It{it}] n={len(pg)} gen={gs} val_mae={ni['best_val_mae']} TEST mae={tr['mae_m']} rmse={tr['rmse_m']}", flush=True)
            res[arm].append({"iter": it, "n": int(len(pg)), "gen": gs, "train": ni, "test": tr})
            cm, cmae = nm, ni["best_val_mae"]
            save_json(res, out)
    res["elapsed_sec"] = round(time.time() - t0, 1)
    save_json(res, out)
    print("saved", out)


if __name__ == "__main__":
    main()
