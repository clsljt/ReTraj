"""Sensitivity to the per-round synthesis ratio alpha (ReTraj, 6 rounds, seed 42, w_syn 0.5, default tau).
Per-round cap K = floor(alpha*N0), N0 = original train size; if fewer samples pass, all are kept.
Run --job base first: it trains the base model shared by all levels (plus one round at the default level).
Then --job run --pct 10 (percent of N0) for each level.
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # repo root
from retraj_paths import ROOT_DIR, DATA_DIR
import argparse, copy, inspect, json, os, sys, time
import torch
ROOT = ROOT_DIR
COMBOS = ["s2tul_sydney", "rotan_nyc"]


def dump(o, p):
    json.dump(o, open(p + ".tmp", "w"), indent=2); os.replace(p + ".tmp", p)


p = argparse.ArgumentParser()
p.add_argument("--combo", choices=COMBOS, required=True); p.add_argument("--job", choices=["base", "run"], required=True)
p.add_argument("--pct", type=int, default=None); p.add_argument("--gpu", type=int, required=True)
p.add_argument("--dir", required=True); p.add_argument("--smoke", action="store_true")
a = p.parse_args()
dev = torch.device(f"cuda:{a.gpu}"); os.makedirs(a.dir, exist_ok=True)
if a.job == "run" and a.pct is None: sys.exit("--pct is required for --job run")
tag = f"sensitivity_ratio_{a.combo}_" + ("base_job" if a.job == "base" else f"alpha{a.pct / 100:g}"); out = f"{a.dir}/{tag}_s42.json"; ck = f"{a.dir}/base_{a.combo}_s42.pt"
if os.path.exists(out) and not a.smoke: sys.exit("refuse to overwrite")
sm = {"max_epochs": 2} if a.smoke else {}

if a.combo == "s2tul_sydney":
    import run_s2tul_rsi as M
    splits, V, U, cn = M.load_tul_tensors(f"{DATA_DIR}/sydney.pkl", max_len=64, device=dev)
    make = lambda: M.S2TUL(V, U).to(dev); fit = lambda m, d, t: M.train_s2tul(m, d, splits["val"], cn, dev, tag=t, **sm); ev = lambda m, s: M.evaluate_s2tul(m, splits[s], cn)
    N0 = int(splits["train"]["uids"].size(0)); K_def = 45 * N0 // 100
    tau = max(5, min(50, int(0.005 * V)))
    def gen(m, pool, K, it):
        n = int(pool["uids"].size(0))
        pool, g = M.generate_s2tul_rsi(m, pool, cn, dev, fidelity_control=True, tau=tau, top_k=5, max_alpha=K / n, w_syn=0.5, seed=42 + it * 100)
        return pool, {"candidates": 3 * n, "passed": g["raw_accepted"], "kept": g["kept"]}
else:
    import run_rotan_multi_iter as M
    splits, V, U, cd, cn = M.load_checkin_tensors(f"{DATA_DIR}/nyc.pkl", max_len=64, device=dev)
    make = lambda: M.ROTAN(V, U).to(dev); fit = lambda m, d, t: M.train_rotan(m, d, splits["val"], cn, dev, tag=t, **sm); ev = lambda m, s: M.evaluate_rotan(m, splits[s], cn)
    N0 = len(splits["train"]["uids"]); K_def = int(round(N0 * 0.25))
    tau = max(5, min(50, int(0.005 * V)))
    src = inspect.getsource(M.generate_rotan_step_rsi)
    for o, n in (("    if len(s_il) > target_add:", "    n_passed = int(len(s_il))\n    if len(s_il) > target_add:"),
                 ('return comb, {"kept": int(len(s_il)),', 'return comb, {"passed": n_passed, "kept": int(len(s_il)),')):
        assert src.count(o) == 1, o
        src = src.replace(o, n)
    ns = dict(vars(M)); exec(compile(src, "<rotan gen + passed count>", "exec"), ns)
    def gen(m, pool, K, it):
        n = len(pool["uids"])
        pool, g = ns["generate_rotan_step_rsi"](m, pool, cd, cn, dev, fidelity_control=True, tau=tau, top_k=10, target_add=K, w_syn=0.5, seed=42 + it * 100)
        return pool, {"candidates": 2 * n, "passed": g.get("passed", 0), "kept": g["kept"]}

K = K_def if a.job == "base" else a.pct * N0 // 100
res = {"tag": tag, "combo": a.combo, "seed": 42, "smoke": a.smoke, "N0": N0, "K": K, "K_default": K_def, "tau": tau, "w_syn": 0.5,
       "alpha": None if a.job == "base" else a.pct / 100, "iters": []}
t0 = time.time()
if a.job == "base":
    M.set_seed(42); bm = make(); bm, bi = fit(bm, splits["train"], tag); torch.save(bm.state_dict(), ck)
else:
    bm = make(); bm.load_state_dict(torch.load(ck, map_location=dev)); bi = {"loaded": ck}
res["iters"].append({"iter": 0, "n": N0, "train": bi, "test": ev(bm, "test"), "val": ev(bm, "val")}); dump(res, out)
print(f"[{tag} base] N0={N0} K={K} {res['iters'][0]['test']}", flush=True)
cur = copy.deepcopy(bm); pool = {k: v.clone() for k, v in splits["train"].items()}
for it in range(1, 2 if (a.smoke or a.job == "base") else 7):
    pool, g = gen(cur, pool, K, it)
    M.set_seed(42 + it); nm = make(); nm, ti = fit(nm, pool, f"{tag}-It{it}")
    r = {"iter": it, "cap": K, "n": int(len(pool["uids"])), "gen": g, "train": ti, "test": ev(nm, "test"), "val": ev(nm, "val")}
    res["iters"].append(r); cur = nm; dump(res, out)
    print(f"[{tag} It{it}] n={r['n']} gen={g} test={r['test']} val={r['val']} sec={ti['train_sec']}", flush=True)
res["done"] = True; res["elapsed_sec"] = round(time.time() - t0, 1); dump(res, out)
print("DONE", tag, flush=True)
