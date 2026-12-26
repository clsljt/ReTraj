import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repo root
from retraj_paths import ROOT_DIR, RAW_DIR
import argparse
import copy
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from run_trajbert_rsi import SpatialGridMapper, TrajBERT, evaluate_trajbert, set_seed
from run_trajbert_rsi_converged import generate_trajbert_rsi_capped, train_trajbert_converged


class BiGRURecovery(nn.Module):
    """2nd backbone (RNN family) for model-agnostic ST-RSI verification."""
    def __init__(self, num_vocab: int, max_len: int = 150, d_model: int = 256, num_layers: int = 3, dropout: float = 0.1):
        super().__init__()
        self.num_vocab = num_vocab
        self.grid_emb = nn.Embedding(num_vocab, d_model, padding_idx=0)
        self.coord_proj = nn.Linear(2, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.emb_norm = nn.LayerNorm(d_model)
        self.emb_drop = nn.Dropout(dropout)
        self.gru = nn.GRU(
            input_size=d_model,
            hidden_size=d_model // 2,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.grid_head = nn.Linear(d_model, num_vocab)
        self.coord_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 2),
        )

    def forward(self, in_grids: torch.Tensor, in_coords_norm: torch.Tensor, attn_mask: torch.Tensor, valid_mask: torch.Tensor):
        B, L = in_grids.shape
        pos = torch.arange(L, device=in_grids.device).unsqueeze(0)
        h = self.grid_emb(in_grids) + self.pos_emb(pos)
        h = h + self.coord_proj(in_coords_norm) * attn_mask.unsqueeze(-1).float()
        h = self.emb_drop(self.emb_norm(h))
        out, _ = self.gru(h)
        out = self.out_norm(out)
        return self.grid_head(out), self.coord_head(out)


def build_model(backbone: str, num_vocab: int, device: torch.device):
    if backbone == "trajbert":
        return TrajBERT(num_vocab, max_len=150, d_model=256, nhead=8, num_layers=4, dropout=0.1).to(device)
    elif backbone == "bigru":
        return BiGRURecovery(num_vocab, max_len=150, d_model=256, num_layers=3, dropout=0.1).to(device)
    else:
        raise ValueError(f"Unknown backbone: {backbone}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--city", type=str, default="chengdu")
    parser.add_argument("--backbone", type=str, default="trajbert", choices=["trajbert", "bigru"])
    parser.add_argument("--n_train", type=int, default=14000)
    parser.add_argument("--cell_deg", type=float, default=0.001)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--max_epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--max_alpha", type=float, default=0.3)
    parser.add_argument("--syn_weight", type=float, default=0.5)
    parser.add_argument("--skip_ft", action="store_true")
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    base_dir = f"{RAW_DIR}/{args.city}/TrajBERT"
    tr_npz = np.load(os.path.join(base_dir, f"TrajBERT_{args.city}_train.npz"))
    te_npz = np.load(os.path.join(base_dir, f"TrajBERT_{args.city}_test.npz"))

    full_tr = tr_npz["traj"] + tr_npz["miss_label"]
    valid_tr = (tr_npz["attn_mask"] | tr_npz["miss_mask"]).astype(np.int64)
    val_start = len(full_tr) - 2000
    tr_slice = slice(0, min(args.n_train, val_start))
    va_slice = slice(val_start, len(full_tr))

    tr_full, tr_vm = full_tr[tr_slice], valid_tr[tr_slice]
    va_full, va_am, va_mm, va_vm = full_tr[va_slice], tr_npz["attn_mask"][va_slice], tr_npz["miss_mask"][va_slice], valid_tr[va_slice]
    te_full, te_am, te_mm = te_npz["traj"] + te_npz["miss_label"], te_npz["attn_mask"], te_npz["miss_mask"]
    te_vm = (te_am | te_mm).astype(np.int64)

    mapper = SpatialGridMapper(cell_deg=args.cell_deg)
    mapper.fit(tr_full, tr_vm)
    n_tr_actual = len(tr_full)
    print(f"\n================ {args.city.upper()} | {args.backbone.upper()} | n_train={n_tr_actual} | vocab={mapper.num_vocab} ================", flush=True)

    tr_g = torch.tensor(mapper.encode_grids(tr_full, tr_vm), dtype=torch.long)
    va_g = torch.tensor(mapper.encode_grids(va_full, va_vm), dtype=torch.long)
    te_g = torch.tensor(mapper.encode_grids(te_full, te_vm), dtype=torch.long)

    tr_cd = torch.tensor(np.transpose(tr_full, (0, 2, 1)), dtype=torch.float32)
    va_cd = torch.tensor(np.transpose(va_full, (0, 2, 1)), dtype=torch.float32)
    te_cd = torch.tensor(np.transpose(te_full, (0, 2, 1)), dtype=torch.float32)

    tr_cn = torch.tensor(mapper.normalize_coords(tr_cd.numpy()), dtype=torch.float32)
    va_cn = torch.tensor(mapper.normalize_coords(va_cd.numpy()), dtype=torch.float32)
    te_cn = torch.tensor(mapper.normalize_coords(te_cd.numpy()), dtype=torch.float32)
    tr_v = torch.tensor(tr_vm, dtype=torch.long)

    val_pack = (va_g, va_cn, va_cd, torch.tensor(va_am, dtype=torch.long), torch.tensor(va_mm, dtype=torch.long))
    test_pack = (te_g, te_cn, te_cd, torch.tensor(te_am, dtype=torch.long), torch.tensor(te_mm, dtype=torch.long))

    out_dir = f"{ROOT_DIR}/outputs/trajbert"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{args.city}_n{n_tr_actual}_{args.backbone}_s{args.seed}.json")

    s = args.seed
    # 1. Base
    print(f"\n--- [1] Base ({args.backbone}, bs={args.batch_size}) ---", flush=True)
    set_seed(s)
    base_m = build_model(args.backbone, mapper.num_vocab, device)
    base_m, base_info = train_trajbert_converged(
        base_m, mapper, tr_g, tr_cn, tr_v, torch.ones(len(tr_g)),
        val_pack, device, max_epochs=args.max_epochs, batch_size=args.batch_size,
        lr=1e-3, patience=args.patience, lr_patience=5, tag=f"{args.city}-{args.backbone}-Base"
    )
    base_res = evaluate_trajbert(base_m, mapper, *test_pack, device=device)
    print(f"[BASE] {base_info} | TEST: {base_res}", flush=True)

    # Generate ST-RSI
    max_syn = int(round(len(tr_g) * args.max_alpha))
    mae_thresh = max(100.0, base_info["best_val_mae"] * 1.10)
    syn_g, syn_cn, syn_v, gen_stats = generate_trajbert_rsi_capped(
        base_m, mapper, tr_g, tr_cn, tr_cd, tr_v, device,
        fidelity_control=True, tau=3, max_anchor_mae_m=mae_thresh,
        min_anchor_top_tau_rate=0.70, top_k=3, trials_per_traj=2,
        max_count=max_syn, seed=s + 100
    )
    print(f"[ST-RSI Gen] {gen_stats}", flush=True)

    comb_g = torch.cat([tr_g, syn_g], dim=0)
    comb_cn = torch.cat([tr_cn, syn_cn], dim=0)
    comb_v = torch.cat([tr_v, syn_v], dim=0)
    comb_w = torch.cat([torch.ones(len(tr_g)), torch.full((len(syn_g),), args.syn_weight)], dim=0)

    # 2. ST-RSI-Retrain
    print(f"\n--- [2] ST-RSI-Retrain (kept={len(syn_g)}, alpha={gen_stats['alpha']}) ---", flush=True)
    set_seed(s)
    m_ret = build_model(args.backbone, mapper.num_vocab, device)
    m_ret, ret_info = train_trajbert_converged(
        m_ret, mapper, comb_g, comb_cn, comb_v, comb_w,
        val_pack, device, max_epochs=args.max_epochs, batch_size=args.batch_size,
        lr=1e-3, patience=args.patience, lr_patience=5, tag=f"{args.city}-{args.backbone}-STRSI"
    )
    ret_res = evaluate_trajbert(m_ret, mapper, *test_pack, device=device)
    print(f"[ST-RSI-Retrain] {ret_info} | TEST: {ret_res}", flush=True)

    # 3. No-Fidelity-Retrain (matched count)
    print(f"\n--- [3] No-Fidelity-Retrain (matched={len(syn_g)}) ---", flush=True)
    nf_g, nf_cn, nf_v, nf_stats = generate_trajbert_rsi_capped(
        base_m, mapper, tr_g, tr_cn, tr_cd, tr_v, device,
        fidelity_control=False, top_k=5, trials_per_traj=2,
        max_count=len(syn_g), seed=s + 200
    )
    nf_cg = torch.cat([tr_g, nf_g], dim=0)
    nf_ccn = torch.cat([tr_cn, nf_cn], dim=0)
    nf_cv = torch.cat([tr_v, nf_v], dim=0)
    nf_cw = torch.cat([torch.ones(len(tr_g)), torch.full((len(nf_g),), args.syn_weight)], dim=0)

    set_seed(s)
    m_nf = build_model(args.backbone, mapper.num_vocab, device)
    m_nf, nf_info = train_trajbert_converged(
        m_nf, mapper, nf_cg, nf_ccn, nf_cv, nf_cw,
        val_pack, device, max_epochs=args.max_epochs, batch_size=args.batch_size,
        lr=1e-3, patience=args.patience, lr_patience=5, tag=f"{args.city}-{args.backbone}-NoFid"
    )
    nf_res = evaluate_trajbert(m_nf, mapper, *test_pack, device=device)
    print(f"[No-Fidelity-Retrain] {nf_info} | TEST: {nf_res}", flush=True)

    out = {
        "config": vars(args),
        "vocab": mapper.num_vocab,
        "base": {"train": base_info, "test": base_res},
        "gen_stats": gen_stats,
        "st_rsi_retrain": {"train": ret_info, "test": ret_res},
        "no_fidelity_retrain": {"train": nf_info, "test": nf_res, "gen_stats": nf_stats},
    }
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
