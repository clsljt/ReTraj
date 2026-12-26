import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repo root
from retraj_paths import ROOT_DIR, RAW_DIR, GPU
import json
import os
import sys
import numpy as np
import torch

from run_trajbert_rsi import SpatialGridMapper, set_seed
from run_recovery_screen import build_model
from run_recovery_fast import evaluate_gpu_resident, generate_fast_gpu, train_fast_gpu


def main():
    device = torch.device(f"cuda:{GPU}")
    seed = 42
    n_train = 2000
    base_dir = f"{RAW_DIR}/chengdu/TrajBERT"
    tr_npz = np.load(os.path.join(base_dir, "TrajBERT_chengdu_train.npz"))
    te_npz = np.load(os.path.join(base_dir, "TrajBERT_chengdu_test.npz"))

    full_tr = tr_npz["traj"] + tr_npz["miss_label"]
    valid_tr = (tr_npz["attn_mask"] | tr_npz["miss_mask"]).astype(np.int64)
    val_start = len(full_tr) - 2000
    tr_full, tr_vm = full_tr[:n_train], valid_tr[:n_train]
    va_full, va_am, va_mm, va_vm = full_tr[val_start:], tr_npz["attn_mask"][val_start:], tr_npz["miss_mask"][val_start:], valid_tr[val_start:]
    te_full, te_am, te_mm = te_npz["traj"] + te_npz["miss_label"], te_npz["attn_mask"], te_npz["miss_mask"]
    te_vm = (te_am | te_mm).astype(np.int64)

    mapper = SpatialGridMapper(cell_deg=0.001)
    mapper.fit(tr_full, tr_vm)

    tr_g = torch.tensor(mapper.encode_grids(tr_full, tr_vm), dtype=torch.long, device=device)
    va_g = torch.tensor(mapper.encode_grids(va_full, va_vm), dtype=torch.long, device=device)
    te_g = torch.tensor(mapper.encode_grids(te_full, te_vm), dtype=torch.long, device=device)
    tr_cd = torch.tensor(np.transpose(tr_full, (0, 2, 1)), dtype=torch.float32, device=device)
    va_cd = torch.tensor(np.transpose(va_full, (0, 2, 1)), dtype=torch.float32, device=device)
    te_cd = torch.tensor(np.transpose(te_full, (0, 2, 1)), dtype=torch.float32, device=device)
    tr_cn = torch.tensor(mapper.normalize_coords(np.transpose(tr_full, (0, 2, 1))), dtype=torch.float32, device=device)
    va_cn = torch.tensor(mapper.normalize_coords(np.transpose(va_full, (0, 2, 1))), dtype=torch.float32, device=device)
    te_cn = torch.tensor(mapper.normalize_coords(np.transpose(te_full, (0, 2, 1))), dtype=torch.float32, device=device)
    tr_v = torch.tensor(tr_vm, dtype=torch.long, device=device)

    val_pack = (va_g, va_cn, va_cd, torch.tensor(va_am, dtype=torch.long, device=device), torch.tensor(va_mm, dtype=torch.long, device=device))
    test_pack = (te_g, te_cn, te_cd, torch.tensor(te_am, dtype=torch.long, device=device), torch.tensor(te_mm, dtype=torch.long, device=device))

    # 1. Base (100% Real, N=2000)
    set_seed(seed)
    base_m = build_model("trajbert", mapper.num_vocab, device)
    base_m, b_info = train_fast_gpu(base_m, mapper, tr_g, tr_cn, tr_v, torch.ones(n_train, device=device), val_pack, device, max_epochs=200, batch_size=64, patience=15, tag="EqN-Base")
    b_res = evaluate_gpu_resident(base_m, mapper, test_pack)
    print(f"[TrajBERT Base (2000 Real)] {b_res}", flush=True)

    # Generate N=2000 high-fidelity synthetic trajectories (exact same count as Base!)
    mae_th = max(120.0, b_info["best_val_mae"] * 1.15)
    syn_g, syn_cn, syn_v, gstats = generate_fast_gpu(
        base_m, mapper, tr_g, tr_cn, tr_cd, tr_v, device,
        fidelity_control=True, tau=3, max_anchor_mae_m=mae_th,
        min_anchor_top_tau_rate=0.70, top_k=3, trials_per_traj=3,
        max_count=n_train, seed=seed + 100
    )
    print(f"[TrajBERT Gen N_syn={len(syn_g)}] {gstats}", flush=True)

    # 2. Pure-Syn (100% Fidelity Syn, N=2000, ZERO Real!)
    set_seed(seed)
    ps_m = build_model("trajbert", mapper.num_vocab, device)
    ps_m, ps_info = train_fast_gpu(ps_m, mapper, syn_g, syn_cn, syn_v, torch.ones(len(syn_g), device=device), val_pack, device, max_epochs=200, batch_size=64, patience=15, tag="EqN-PureSyn")
    ps_res = evaluate_gpu_resident(ps_m, mapper, test_pack)
    print(f"[TrajBERT Pure-Syn (2000 Syn, 0 Real)] {ps_res}", flush=True)

    # 3. Equal-Mix (70% Real = 1400 + 30% Fidelity Syn = 600, total = 2000!)
    n_r = int(n_train * 0.7)
    n_s = n_train - n_r
    set_seed(seed)
    perm_r = torch.randperm(n_train, device=device)[:n_r]
    mix_g = torch.cat([tr_g[perm_r], syn_g[:n_s]], dim=0)
    mix_cn = torch.cat([tr_cn[perm_r], syn_cn[:n_s]], dim=0)
    mix_v = torch.cat([tr_v[perm_r], syn_v[:n_s]], dim=0)
    mix_w = torch.cat([torch.ones(n_r, device=device), torch.full((n_s,), 0.5, device=device)], dim=0)
    em_m = build_model("trajbert", mapper.num_vocab, device)
    em_m, em_info = train_fast_gpu(em_m, mapper, mix_g, mix_cn, mix_v, mix_w, val_pack, device, max_epochs=200, batch_size=64, patience=15, tag="EqN-EqualMix")
    em_res = evaluate_gpu_resident(em_m, mapper, test_pack)
    print(f"[TrajBERT Equal-Mix (1400 Real + 600 Syn = 2000)] {em_res}", flush=True)

    # 4. Pure-Syn No-Fidelity (100% Unfiltered Syn, N=2000)
    nf_g, nf_cn, nf_v, nfstats = generate_fast_gpu(
        base_m, mapper, tr_g, tr_cn, tr_cd, tr_v, device,
        fidelity_control=False, top_k=5, trials_per_traj=2,
        max_count=len(syn_g), seed=seed + 200
    )
    set_seed(seed)
    nf_m = build_model("trajbert", mapper.num_vocab, device)
    nf_m, nf_info = train_fast_gpu(nf_m, mapper, nf_g, nf_cn, nf_v, torch.ones(len(nf_g), device=device), val_pack, device, max_epochs=200, batch_size=64, patience=15, tag="EqN-PureNoFid")
    nf_res = evaluate_gpu_resident(nf_m, mapper, test_pack)
    print(f"[TrajBERT Pure-NoFid (2000 Unfiltered Syn)] {nf_res}", flush=True)

    out = {
        "task": "TrajBERT_Chengdu_n2000_EqualN",
        "n0": n_train,
        "base_real_2000": {"train": b_info, "test": b_res},
        "pure_syn_fidelity_2000": {"train": ps_info, "test": ps_res, "gen": gstats},
        "equal_mix_1400r_600s": {"train": em_info, "test": em_res},
        "pure_syn_nofid_2000": {"train": nf_info, "test": nf_res, "gen": nfstats},
    }
    json.dump(out, open(f"{ROOT_DIR}/outputs/ablation_equal_n/trajbert_equal_n_s42.json", "w"), indent=2)
    print("Saved TrajBERT Equal-N!", flush=True)


if __name__ == "__main__":
    main()
