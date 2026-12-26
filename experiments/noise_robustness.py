"""Robustness to noisy training data (S2TUL, Sydney). --job noise: Base + 6-round ReTraj at one noise level; legacy: old 2-round setting; da: four heuristic/diffusion baselines; fair: FairTraj."""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # repo root
from retraj_paths import ROOT_DIR, DATA_DIR
import argparse, copy, json, os, sys, time
import numpy as np, torch
p = argparse.ArgumentParser()
p.add_argument("--job", choices=["noise", "legacy", "da", "fair"], required=True)
p.add_argument("--eta", type=float, default=0.0); p.add_argument("--gpu", type=int, required=True); p.add_argument("--dir", required=True); p.add_argument("--smoke", action="store_true")
a = p.parse_args(); dev = torch.device(f"cuda:{a.gpu}"); T0 = time.time()
tag = {"noise": f"noise_eta{int(round(a.eta*100))}", "legacy": f"legacy_eta{int(round(a.eta*100))}", "da": "da", "fair": "fair"}[a.job]
out = f"{a.dir}/{tag}.json"
os.makedirs(a.dir, exist_ok=True)
if os.path.exists(out) and not a.smoke: sys.exit("refuse to overwrite")
sm = {"max_epochs": 2} if a.smoke else {}
def dump(o): json.dump(o, open(out + ".tmp", "w"), indent=2); os.replace(out + ".tmp", out)
def save(name, d): np.savez_compressed(f"{a.dir}/trainset_{name}.npz", **{k: d[k].cpu().numpy() for k in ("locs", "vm", "uids")})
def same(x, y, ks=("acc@1", "acc@5", "macro_f1")): return all(x[k] == y[k] for k in ks)
R = ROOT_DIR; res = {"tag": tag, "smoke": a.smoke, "seed": 42}
if a.job == "fair":
    import fairtraj_tul as F
    if a.smoke:
        g0 = F.run_fairtraj_generate
        F.run_fairtraj_generate = lambda *x, **k: g0(*x, **{**k, "dwgat_epochs": 2, "ddpm_epochs": 1})
    pk = f"{DATA_DIR}/sydney.pkl"
    sp, V, U, cn = F.load_tul_tensors(pk, max_len=64, device=dev); cd = F.load_checkin_tensors(pk, max_len=64, device=dev)[3]
    tr = sp["train"]; syn, st = F.gen_fairtraj_tul(tr, cd, int(tr["uids"].size(0) * 0.5), dev, "sydney", seed=305)
    comb = F.merge_tul(tr, syn, w_syn=0.5); save("fairtraj", comb)
    F.set_seed(42); m = F.S2TUL(V, U).to(dev); m, _ = F.train_s2tul(m, comb, sp["val"], cn, dev, tag="fair", **sm); r = F.evaluate_s2tul(m, sp["test"], cn)
    ref = {"acc@1": 0.3497, "acc@5": 0.4854, "macro_f1": 0.2695}
    res["fairtraj"] = {"n": int(comb["uids"].size(0)), "test": r, "ref": ref, "match": same(r, ref), "stats": st}
    print("GATE fairtraj", res["fairtraj"]["match"], r, ref, flush=True)
else:
    import run_s2tul_rsi as M
    sp, V, U, cn = M.load_tul_tensors(f"{DATA_DIR}/sydney.pkl", max_len=64, device=dev); tr = sp["train"]; N0 = int(tr["uids"].size(0)); tau = max(5, min(50, int(0.005 * V)))
    def fit(d, seed, t): M.set_seed(seed); m = M.S2TUL(V, U).to(dev); return M.train_s2tul(m, d, sp["val"], cn, dev, tag=t, **sm)
    ev = lambda m, s="test": M.evaluate_s2tul(m, sp[s], cn)
    if a.job == "da":
        import da_tul as D
        rf = f"{R}/outputs/paper_suite/da_baselines_task3_tul.json"; ref = json.load(open(rf))["sydney"]["s2tul"] if os.path.exists(rf) else None; n = int(N0 * 0.5); save("original", tr)
        for name, g in (("spatial_jitter", lambda: D.gen_spatial_jitter_tul(tr, cn, n, seed=301)), ("subtraj_drop", lambda: D.gen_subtraj_drop_tul(tr, n, seed=302)),
                        ("transgraph_aug", lambda: D.gen_transgraph_tul(tr, n, seed=303)), ("difftraj_aug", lambda: D.gen_difftraj_tul(tr, V, U, n, T=60, epochs=40, seed=304))):
            comb = D.merge_tul(tr, g()[0], w_syn=0.5); save(name, comb); m, _ = fit(comb, 42, name); r = ev(m)
            res[name] = {"n": int(comb["uids"].size(0)), "test": r, "ref": ref and ref[name], "match": same(r, ref[name]) if ref else None}; dump(res); print(name, r, flush=True)
    else:
        d = {k: v.clone() for k, v in tr.items()}
        if a.eta > 0:
            g = torch.Generator(device=dev); g.manual_seed(500 + int(a.eta * 100))
            mask = (torch.rand(d["locs"].shape, generator=g, device=dev) < a.eta) & (d["vm"] == 1)
            rp = torch.randint(1, V, d["locs"].shape, generator=g, device=dev); d["locs"] = torch.where(mask, rp, d["locs"]); res["replaced_frac"] = round(float(mask.sum() / d["vm"].sum()), 4)
        bm, bi = fit(d, 42, "Base"); K = 45 * N0 // 100
        res.update(eta=a.eta, N0=N0, tau=tau, K=K if a.job == "noise" else None, iters=[{"iter": 0, "n": N0, "train": bi, "test": ev(bm), "val": ev(bm, "val")}])
        cm, pool = copy.deepcopy(bm), {k: v.clone() for k, v in d.items()}
        for it in range(1, 2 if a.smoke else (7 if a.job == "noise" else 3)):
            nc = int(pool["uids"].size(0))
            pool, gs = M.generate_s2tul_rsi(cm, pool, cn, dev, fidelity_control=True, tau=tau, top_k=5, max_alpha=K / nc if a.job == "noise" else 0.35, w_syn=0.5, seed=42 + it * 100)
            if a.job == "noise" and a.eta == 0: save(f"retraj_r{it}", pool)
            cm, ti = fit(pool, 42 + it, f"It{it}"); gs["n_candidates"] = 3 * nc
            res["iters"].append({"iter": it, "n": int(pool["uids"].size(0)), "gen": gs, "train": ti, "test": ev(cm), "val": ev(cm, "val")}); dump(res)
        print(tag, [(r["iter"], r["test"]["acc@1"]) for r in res["iters"]], flush=True)
        if a.job == "noise" and a.eta == 0 and not a.smoke and os.path.exists(f"{ROOT_DIR}/outputs/tul/s2tul_sydney__retrain.json"):
            ref = json.load(open(f"{ROOT_DIR}/outputs/tul/s2tul_sydney__retrain.json"))["iters"]
            ok = all(same(x["test"], y["test"]) for x, y in zip(res["iters"], ref)) and res["iters"][0]["test"]["acc@1"] == 0.4211 and max(r["test"]["acc@1"] for r in res["iters"][1:]) == 0.4392
            res["matches_tul_6rounds"] = ok; print("identical to tul_6rounds:", ok, flush=True)
res["done"] = True; res["elapsed_sec"] = round(time.time() - T0, 1); dump(res); print("DONE", tag, res["elapsed_sec"], flush=True)
