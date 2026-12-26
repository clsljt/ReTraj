"""Transfer of synthetic data between backbones (BiGRU, TrajBERT, TERI) for trajectory recovery on Chengdu:
every backbone generates data once and every backbone is trained on it."""
import argparse
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # repo root

import torch

import retraj_paths  # makes baselines/ importable
from common import save_json, set_seed
from teri import TERI, train_teri
from trajbert import build_model, evaluate_gpu_resident, generate_recovery, load_chengdu, train_fast_gpu


def run_transfer(device):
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
        sg, scn, sv, st = generate_recovery(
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


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--out", default="outputs/transfer.json")
    a = p.parse_args()
    save_json(run_transfer(torch.device(f"cuda:{a.gpu}")), a.out)
