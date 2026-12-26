import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repo root
from retraj_paths import ROOT_DIR, DATA_DIR, GPU
import json
import sys
import torch

from run_s2tul_rsi import S2TUL, evaluate_s2tul, generate_s2tul_rsi, load_tul_tensors, set_seed, train_s2tul


def main():
    device = torch.device(f"cuda:{GPU}")
    seed = 42
    splits, num_locs, num_users, c_norm = load_tul_tensors(f"{DATA_DIR}/sydney.pkl", max_len=64, device=device)
    N0 = len(splits["train"]["uids"])
    tau = max(5, min(50, int(0.005 * num_locs)))

    # 1. Base (100% Real, N0)
    set_seed(seed)
    bm = S2TUL(num_locs, num_users).to(device)
    bm, bi = train_s2tul(bm, splits["train"], splits["val"], c_norm, device, tag="S2TUL-EqN-Base")
    br = evaluate_s2tul(bm, splits["test"], c_norm)
    print(f"[S2TUL-Sydney Base (Real={N0})] {br}", flush=True)

    # Generate N0 fidelity-filtered syn (alpha=1.0)
    comb_all, gstats = generate_s2tul_rsi(bm, splits["train"], c_norm, device, fidelity_control=True, tau=tau, top_k=5, max_alpha=1.0, w_syn=1.0, seed=seed + 100)
    syn_only = {k: v[N0:] for k, v in comb_all.items()}
    print(f"[S2TUL-Sydney Gen N_syn={len(syn_only['uids'])}] {gstats}", flush=True)

    # 2. Pure-Syn (100% Fidelity Syn, ZERO Real!)
    set_seed(seed)
    psm = S2TUL(num_locs, num_users).to(device)
    psm, psi = train_s2tul(psm, syn_only, splits["val"], c_norm, device, tag="S2TUL-EqN-PureSyn")
    psr = evaluate_s2tul(psm, splits["test"], c_norm)
    print(f"[S2TUL-Sydney Pure-Syn (0 Real, {len(syn_only['uids'])} Syn)] {psr}", flush=True)

    # 3. Equal-Mix (70% Real + 30% Syn = N0)
    n_r = int(N0 * 0.7)
    n_s = min(N0 - n_r, len(syn_only["uids"]))
    set_seed(seed)
    pr = torch.randperm(N0, device=device)[:n_r]
    mix = {k: torch.cat([splits["train"][k][pr], syn_only[k][:n_s]], dim=0) for k in splits["train"]}
    mix["w"][n_r:] = 0.5
    emm = S2TUL(num_locs, num_users).to(device)
    emm, emi = train_s2tul(emm, mix, splits["val"], c_norm, device, tag="S2TUL-EqN-EqualMix")
    emr = evaluate_s2tul(emm, splits["test"], c_norm)
    print(f"[S2TUL-Sydney Equal-Mix ({n_r}R+{n_s}S={n_r+n_s})] {emr}", flush=True)

    # 4. Pure-Syn No-Fidelity (exact same count as Pure-Syn)
    nf_all, nfstats = generate_s2tul_rsi(bm, splits["train"], c_norm, device, fidelity_control=False, top_k=5, max_alpha=len(syn_only["uids"]) / N0, w_syn=1.0, seed=seed + 200)
    nf_only = {k: v[N0:] for k, v in nf_all.items()}
    set_seed(seed)
    nfm = S2TUL(num_locs, num_users).to(device)
    nfm, nfi = train_s2tul(nfm, nf_only, splits["val"], c_norm, device, tag="S2TUL-EqN-PureNoFid")
    nfr = evaluate_s2tul(nfm, splits["test"], c_norm)
    print(f"[S2TUL-Sydney Pure-NoFid ({len(nf_only['uids'])} Unfiltered Syn)] {nfr}", flush=True)

    out = {
        "task": "S2TUL_Sydney_EqualN",
        "n0": N0,
        "base_real": {"train": bi, "test": br},
        "pure_syn_fidelity": {"train": psi, "test": psr, "gen": gstats},
        "equal_mix_70r_30s": {"train": emi, "test": emr},
        "pure_syn_nofid": {"train": nfi, "test": nfr, "gen": nfstats},
    }
    json.dump(out, open(f"{ROOT_DIR}/outputs/ablation_equal_n/s2tul_equal_n_s42.json", "w"), indent=2)
    print("Saved S2TUL Equal-N!", flush=True)


if __name__ == "__main__":
    main()
