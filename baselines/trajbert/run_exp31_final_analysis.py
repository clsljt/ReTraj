import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repo root
from retraj_paths import ROOT_DIR, DATA_DIR, GPU
import copy
import json
import os
import sys
import time

import numpy as np
import torch


from run_trajbert_rsi import SpatialGridMapper, set_seed
from run_recovery_screen import build_model
from run_recovery_fast import evaluate_gpu_resident, generate_fast_gpu, train_fast_gpu
from run_paper_ablations import load_chengdu
from run_teri_rsi import TERI, train_teri
from run_s2tul_rsi import S2TUL, evaluate_s2tul, generate_s2tul_rsi, load_tul_tensors, train_s2tul


def compute_tul_density_apen(locs_t, vm_t, num_locs, max_seqs=1000):
    """Data Density + Approximate Entropy (ApEn' = 1/ApEn as in RSIR App. G, m=2, r=0)."""
    arr = locs_t[:max_seqs].cpu().numpy()
    vm = vm_t[:max_seqs].cpu().numpy()
    uniq_trans = set()
    apens = []
    tot_tok = 0
    for i in range(len(arr)):
        seq = arr[i][vm[i] == 1]
        n = len(seq)
        tot_tok += n
        for t in range(n - 1):
            uniq_trans.add((int(seq[t]), int(seq[t + 1])))
        if n < 5:
            continue
        def phi(m):
            vecs = np.lib.stride_tricks.sliding_window_view(seq, m)
            k = len(vecs)
            matches = (vecs[:, None, :] == vecs[None, :, :]).all(axis=-1).sum(axis=-1)
            return float(np.mean(np.log(matches / k)))
        ap = max(1e-4, phi(2) - phi(3))
        apens.append(ap)
    return {
        "n_seqs": int(len(locs_t)),
        "unique_transitions": int(len(uniq_trans)),
        "density": round(len(uniq_trans) / max(1, num_locs * num_locs), 8),
        "apen_mean": round(float(np.mean(apens)) if apens else 0.0, 4),
    }


def run_s2tul_noise_robustness(device):
    print("\n================ [1] S2TUL Sydney Data Noise Robustness (eta in [0, 0.6]) ================", flush=True)
    splits, num_locs, num_users, c_norm = load_tul_tensors(f"{DATA_DIR}/sydney.pkl", max_len=64, device=device)
    tau = max(5, min(50, int(0.005 * num_locs)))
    tr_clean = splits["train"]
    res = {}

    for eta in [0.0, 0.15, 0.30, 0.45, 0.60]:
        # Inject random off-manifold POI noise into training trajectories ONLY
        tr_noisy = {k: v.clone() for k, v in tr_clean.items()}
        if eta > 0:
            g = torch.Generator(device=device)
            g.manual_seed(500 + int(eta * 100))
            mask = (torch.rand(tr_noisy["locs"].shape, generator=g, device=device) < eta) & (tr_noisy["vm"] == 1)
            rand_pois = torch.randint(1, num_locs, tr_noisy["locs"].shape, generator=g, device=device)
            tr_noisy["locs"] = torch.where(mask, rand_pois, tr_noisy["locs"])

        # Base
        set_seed(42)
        bm = S2TUL(num_locs, num_users).to(device)
        bm, _ = train_s2tul(bm, tr_noisy, splits["val"], c_norm, device, tag=f"Noise-{eta}-Base")
        br = evaluate_s2tul(bm, splits["test"], c_norm)

        # ST-RSI (2 iterations for strong denoising)
        pool_r = {k: v.clone() for k, v in tr_noisy.items()}
        cm_r = copy.deepcopy(bm)
        for it in [1, 2]:
            pool_r, _ = generate_s2tul_rsi(cm_r, pool_r, c_norm, device, fidelity_control=True, tau=tau, top_k=5, max_alpha=0.35, w_syn=0.5, seed=42 + it * 100)
            set_seed(42 + it)
            nm = S2TUL(num_locs, num_users).to(device)
            nm, _ = train_s2tul(nm, pool_r, splits["val"], c_norm, device, tag=f"Noise-{eta}-STRSI-It{it}")
            cm_r = nm
        rr = evaluate_s2tul(cm_r, splits["test"], c_norm)

        # No-Fidelity (2 iterations)
        pool_n = {k: v.clone() for k, v in tr_noisy.items()}
        cm_n = copy.deepcopy(bm)
        for it in [1, 2]:
            pool_n, _ = generate_s2tul_rsi(cm_n, pool_n, c_norm, device, fidelity_control=False, tau=tau, top_k=5, max_alpha=0.35, w_syn=0.5, seed=42 + it * 100 + 50)
            set_seed(42 + it)
            nm = S2TUL(num_locs, num_users).to(device)
            nm, _ = train_s2tul(nm, pool_n, splits["val"], c_norm, device, tag=f"Noise-{eta}-NoFid-It{it}")
            cm_n = nm
        nr = evaluate_s2tul(cm_n, splits["test"], c_norm)

        rel_a1 = (rr["acc@1"] - br["acc@1"]) / max(1e-6, br["acc@1"]) * 100.0
        res[f"eta_{eta:.2f}"] = {"base": br, "st_rsi": rr, "no_fidelity": nr, "rel_improv_a1_pct": round(rel_a1, 2)}
        print(f"  [S2TUL Noise eta={eta:.2f}] Base A1={br['acc@1']:.4f} | STRSI A1={rr['acc@1']:.4f} ({rel_a1:+.2f}% rel) | NoFid A1={nr['acc@1']:.4f}", flush=True)

    # Also compute Data Density & ApEn on clean Sydney: Raw vs ST-RSI Iter 1/2
    apen_stats = {"raw": compute_tul_density_apen(tr_clean["locs"], tr_clean["vm"], num_locs)}
    set_seed(42)
    bm0 = S2TUL(num_locs, num_users).to(device)
    bm0, _ = train_s2tul(bm0, tr_clean, splits["val"], c_norm, device)
    pool0 = {k: v.clone() for k, v in tr_clean.items()}
    cm0 = bm0
    for it in [1, 2, 3]:
        pool0, _ = generate_s2tul_rsi(cm0, pool0, c_norm, device, fidelity_control=True, tau=tau, top_k=5, max_alpha=0.35, w_syn=0.5, seed=42 + it * 100)
        apen_stats[f"st_rsi_it{it}"] = compute_tul_density_apen(pool0["locs"], pool0["vm"], num_locs)
        set_seed(42 + it)
        cm0 = S2TUL(num_locs, num_users).to(device)
        cm0, _ = train_s2tul(cm0, pool0, splits["val"], c_norm, device)
    print(f"  [S2TUL Density/ApEn] {apen_stats}", flush=True)
    return {"noise_curve": res, "density_apen": apen_stats}


def run_trajbert_noise_robustness(device):
    print("\n================ [2] TrajBERT Chengdu 2k GPS Outlier Noise Robustness ================", flush=True)
    mapper, tr_g, tr_cn, tr_cd, tr_v, val_pack, test_pack = load_chengdu(2000, 0.5, device)
    N = len(tr_g)
    res = {}

    for eta in [0.0, 0.15, 0.30, 0.45]:
        # Inject GPS glitch outliers into eta fraction of training points
        ng = tr_g.clone()
        ncn = tr_cn.clone()
        ncd = tr_cd.clone()
        if eta > 0:
            g = torch.Generator(device=device)
            g.manual_seed(600 + int(eta * 100))
            mask = (torch.rand(tr_g.shape, generator=g, device=device) < eta) & (tr_v == 1)
            # Corrupt coords with large off-manifold GPS jumps (~1.5km) and random grids
            glitch_cn = (ncn + (torch.randn(ncn.shape, generator=g, device=device) * 0.25)).clamp(-1.0, 1.0)
            ncn = torch.where(mask.unsqueeze(-1), glitch_cn, ncn)
            rand_g = torch.randint(2, mapper.num_vocab, tr_g.shape, generator=g, device=device)
            ng = torch.where(mask, rand_g, ng)
            ncd = mapper.denormalize_coords_torch(ncn)

        # Base
        set_seed(42)
        bm = build_model("trajbert", mapper.num_vocab, device)
        bm, _ = train_fast_gpu(bm, mapper, ng, ncn, tr_v, torch.ones(N, device=device), val_pack, device, max_epochs=150, batch_size=64, patience=12, tag=f"TB-Noise-{eta}-Base")
        br = evaluate_gpu_resident(bm, mapper, test_pack)

        # ST-RSI
        sg, scn, sv, _ = generate_fast_gpu(
            bm, mapper, ng, ncn, ncd, tr_v, device,
            fidelity_control=True, tau=3, max_anchor_mae_m=150.0,
            min_anchor_top_tau_rate=0.70, top_k=3, perturb_ratio=0.5,
            trials_per_traj=2, max_count=1000, seed=142
        )
        set_seed(42)
        rm = build_model("trajbert", mapper.num_vocab, device)
        rm, _ = train_fast_gpu(
            rm, mapper, torch.cat([ng, sg]), torch.cat([ncn, scn]), torch.cat([tr_v, sv]),
            torch.cat([torch.ones(N, device=device), torch.full((len(sg),), 0.5, device=device)]),
            val_pack, device, max_epochs=150, batch_size=64, patience=12, tag=f"TB-Noise-{eta}-STRSI"
        )
        rr = evaluate_gpu_resident(rm, mapper, test_pack)

        # No-Fidelity
        fg, fcn, fv, _ = generate_fast_gpu(
            bm, mapper, ng, ncn, ncd, tr_v, device,
            fidelity_control=False, tau=3, top_k=3, perturb_ratio=0.5,
            trials_per_traj=2, max_count=max(1, len(sg)), seed=242
        )
        set_seed(42)
        nm = build_model("trajbert", mapper.num_vocab, device)
        nm, _ = train_fast_gpu(
            nm, mapper, torch.cat([ng, fg]), torch.cat([ncn, fcn]), torch.cat([tr_v, fv]),
            torch.cat([torch.ones(N, device=device), torch.full((len(fg),), 0.5, device=device)]),
            val_pack, device, max_epochs=150, batch_size=64, patience=12, tag=f"TB-Noise-{eta}-NoFid"
        )
        nr = evaluate_gpu_resident(nm, mapper, test_pack)

        rel_mae = (br["mae_m"] - rr["mae_m"]) / max(1e-6, br["mae_m"]) * 100.0
        res[f"eta_{eta:.2f}"] = {"base": br, "st_rsi": rr, "no_fidelity": nr, "n_syn": int(len(sg)), "rel_mae_reduction_pct": round(rel_mae, 2)}
        print(f"  [TrajBERT Noise eta={eta:.2f}] Base MAE={br['mae_m']:.2f}m | STRSI MAE={rr['mae_m']:.2f}m ({rel_mae:+.2f}% imp) | NoFid MAE={nr['mae_m']:.2f}m", flush=True)
    return res


def run_weak_to_strong_matrix(device):
    print("\n================ [3] 3x3 Weak-to-Strong Transfer Matrix (BiGRU / TrajBERT / TERI on Chengdu 2k) ================", flush=True)
    mapper, tr_g, tr_cn, tr_cd, tr_v, val_pack, test_pack = load_chengdu(2000, 0.5, device)
    N = len(tr_g)

    def make_and_train(arch, g_in, cn_in, v_in, w_in, tag):
        set_seed(42)
        if arch == "teri":
            m = TERI(mapper.num_vocab).to(device)
            m, _ = train_teri(m, mapper, g_in, cn_in, v_in, w_in, val_pack, device, max_epochs=180, batch_size=64, patience=15, tag=tag)
        else:
            m = build_model(arch, mapper.num_vocab, device)
            m, _ = train_fast_gpu(m, mapper, g_in, cn_in, v_in, w_in, val_pack, device, max_epochs=180, batch_size=64, patience=15, tag=tag)
        return m

    archs = ["bigru", "trajbert", "teri"]
    base_models = {}
    base_res = {}
    teacher_data = {}

    for arch in archs:
        m = make_and_train(arch, tr_g, tr_cn, tr_v, torch.ones(N, device=device), f"W2S-Base-{arch}")
        r = evaluate_gpu_resident(m, mapper, test_pack)
        base_models[arch] = m
        base_res[arch] = r
        print(f"  [Base {arch:8s}] MAE={r['mae_m']:.2f}m RMSE={r['rmse_m']:.2f}m", flush=True)

        # Generate high-fidelity synthetic data from this teacher (uniform post-fidelity sampling!)
        sg, scn, sv, st = generate_fast_gpu(
            m, mapper, tr_g, tr_cn, tr_cd, tr_v, device,
            fidelity_control=True, tau=3, max_anchor_mae_m=150.0,
            min_anchor_top_tau_rate=0.70, top_k=5, perturb_ratio=0.5,
            trials_per_traj=2, max_count=1000, seed=142
        )
        teacher_data[arch] = (sg, scn, sv)
        print(f"  [Teacher {arch:8s}] generated {len(sg)} high-fidelity trajectories", flush=True)

    matrix = {}
    for teacher in archs:
        sg, scn, sv = teacher_data[teacher]
        comb_g = torch.cat([tr_g, sg])
        comb_cn = torch.cat([tr_cn, scn])
        comb_v = torch.cat([tr_v, sv])
        comb_w = torch.cat([torch.ones(N, device=device), torch.full((len(sg),), 0.5, device=device)])
        matrix[teacher] = {}
        for student in archs:
            sm = make_and_train(student, comb_g, comb_cn, comb_v, comb_w, f"W2S-{teacher}-to-{student}")
            sr = evaluate_gpu_resident(sm, mapper, test_pack)
            imp = (base_res[student]["mae_m"] - sr["mae_m"]) / base_res[student]["mae_m"] * 100.0
            matrix[teacher][student] = {
                "mae_m": sr["mae_m"], "rmse_m": sr["rmse_m"],
                "improv_mae_pct": round(imp, 2),
            }
            print(f"  [Transfer {teacher:8s} -> {student:8s}] Base={base_res[student]['mae_m']:.2f}m -> {sr['mae_m']:.2f}m ({imp:+.2f}%)", flush=True)

    return {"base": base_res, "transfer_matrix": matrix}


def main():
    t0 = time.time()
    device = torch.device(f"cuda:{GPU}")
    out = {
        "s2tul_noise": run_s2tul_noise_robustness(device),
        "trajbert_noise": run_trajbert_noise_robustness(device),
        "weak_to_strong": run_weak_to_strong_matrix(device),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_path = f"{ROOT_DIR}/outputs/paper_suite/exp31_final_analysis_s42.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump(out, open(out_path, "w"), indent=2)
    print(f"\nALL EXP-31 DONE in {out['elapsed_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
