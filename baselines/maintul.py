"""MainTUL for trajectory-user linking."""
import copy
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from s2tul import evaluate_s2tul


class MainTUL(nn.Module):
    """IJCAI 2022 Dual-Branch (BiGRU Local + Time-Aware Transformer Global) Mutual Distillation for TUL."""
    def __init__(self, num_locs: int, num_users: int, max_len: int = 64, d_model: int = 256, nhead: int = 8, dropout: float = 0.2):
        super().__init__()
        self.num_locs = num_locs + 1
        self.mask_id = num_locs
        self.num_users = num_users
        self.loc_emb = nn.Embedding(self.num_locs, d_model, padding_idx=0)
        self.time_emb = nn.Embedding(50, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.coord_proj = nn.Linear(2, d_model)
        self.emb_norm = nn.LayerNorm(d_model)
        self.emb_drop = nn.Dropout(dropout)

        # Branch 1: BiGRU (local short-trajectory transitions)
        self.rnn = nn.GRU(d_model, d_model // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
        self.rnn_head = nn.Linear(d_model, num_users)

        # Branch 2: Time-Aware Transformer (global long-range context)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2, dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.trans = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.attn_pool = nn.Linear(d_model, 1)
        self.trans_head = nn.Linear(d_model, num_users)
        self.mlm_head = nn.Linear(d_model, self.num_locs)

    def forward(self, locs, times, coords_norm, vm, return_branches=False):
        B, L = locs.shape
        pos = torch.arange(L, device=locs.device).unsqueeze(0)
        h = self.emb_drop(self.emb_norm(self.loc_emb(locs) + self.time_emb(times.clamp(0, 48)) + self.pos_emb(pos) + self.coord_proj(coords_norm)))
        pad_mask = (vm == 0)

        r_out, _ = self.rnn(h)
        mf = vm.unsqueeze(-1).float()
        r_pool = (r_out * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)
        r_logits = self.rnn_head(r_pool)

        t_out = self.trans(h, src_key_padding_mask=pad_mask)
        aw = F.softmax(self.attn_pool(t_out).squeeze(-1).masked_fill(pad_mask, -1e4), dim=-1).unsqueeze(-1)
        t_pool = (t_out * aw).sum(dim=1)
        t_logits = self.trans_head(t_pool)

        fused_logits = 0.5 * (r_logits + t_logits)
        mlm_logits = self.mlm_head(t_out)
        if return_branches:
            return fused_logits, r_logits, t_logits, mlm_logits
        return fused_logits, mlm_logits


def train_maintul(model, tr_dict, va_dict, c_norm, device, max_epochs=100, batch_size=256, lr=1e-3, patience=12, eval_every=2, tag=""):
    t0 = time.time()
    N = tr_dict["uids"].size(0)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3, min_lr=1e-5)
    best_sc, best_ep, best_st, bad = -1.0, 0, copy.deepcopy(model.state_dict()), 0
    max_bad = max(4, math.ceil(patience / eval_every))

    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(N, device=device)
        for st in range(0, N, batch_size):
            idx = perm[st : st + batch_size]
            lo, ti, vm, ui, wi = tr_dict["locs"][idx], tr_dict["times"][idx], tr_dict["vm"][idx], tr_dict["uids"][idx], tr_dict["w"][idx]
            B, L = lo.shape
            m = (torch.rand((B, L), device=device) < 0.25) & (vm == 1)
            in_lo = torch.where(m, torch.full_like(lo, model.mask_id), lo)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, r_lg, t_lg, mlm_lg = model(in_lo, ti, c_norm[in_lo], vm, return_branches=True)
                r_lg, t_lg = r_lg.float(), t_lg.float()
                ce_r = (F.cross_entropy(r_lg, ui, reduction="none") * wi).sum() / wi.sum().clamp(min=1.0)
                ce_t = (F.cross_entropy(t_lg, ui, reduction="none") * wi).sum() / wi.sum().clamp(min=1.0)
                # Mutual KL distillation between RNN and Transformer branches
                kl_rt = F.kl_div(F.log_softmax(r_lg, dim=-1), F.softmax(t_lg.detach(), dim=-1), reduction="batchmean")
                kl_tr = F.kl_div(F.log_softmax(t_lg, dim=-1), F.softmax(r_lg.detach(), dim=-1), reduction="batchmean")
                if m.any():
                    mlm_tok = F.cross_entropy(mlm_lg.float().view(-1, model.num_locs), lo.view(-1), ignore_index=0, reduction="none").view(B, L)
                    wm = m.float() * wi.unsqueeze(1)
                    mlm_loss = (mlm_tok * wm).sum() / wm.sum().clamp(min=1.0)
                else:
                    mlm_loss = 0.0
                loss = 0.5 * (ce_r + ce_t) + 0.2 * (kl_rt + kl_tr) + 0.3 * mlm_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if ep == 1 or ep % eval_every == 0 or ep == max_epochs:
            vr = evaluate_s2tul(model, va_dict, c_norm)
            sc = vr["acc@5"] + 0.5 * vr["acc@1"]
            sched.step(sc)
            if sc > best_sc + 1e-5:
                best_sc, best_ep, best_st, bad = sc, ep, copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
            if ep == 1 or ep % 20 == 0:
                print(f"  [{tag}] Ep {ep:03d} | val acc@1={vr['acc@1']:.4f} acc@5={vr['acc@5']:.4f} f1={vr['macro_f1']:.4f}", flush=True)
            if bad >= max_bad:
                print(f"  [{tag}] Early stop ep {ep} (best={best_ep}, {time.time()-t0:.1f}s)", flush=True)
                break
    model.load_state_dict(best_st)
    return model, {"best_epoch": best_ep, "stopped_epoch": ep, "train_sec": round(time.time() - t0, 1)}
