import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repo root
from retraj_paths import ROOT_DIR, RAW_DIR, GPU
import copy
import json
import os
import sys
import numpy as np
import torch
import torch.nn.functional as F

from run_trajbert_rsi import SpatialGridMapper, haversine_m_torch, set_seed
from run_recovery_fast import evaluate_gpu_resident
from run_teri_rsi import TERI, train_teri


@torch.no_grad()
def generate_uniform_post_fidelity(model, mapper, rg, rcn, rcd, rv, device, fidelity_control=True, tau=5, max_anchor_mae_m=150.0, min_rate=0.65, top_k=5, max_count=1000, seed=42):
    """FIX: Same top_k=5 for BOTH arms + UNIFORM random sampling from fidelity-passing pool (eliminates center-bias!)."""
    set_seed(seed)
    model.eval()
    N, L = rg.shape
    centers_t = torch.tensor(mapper.id_centers, dtype=torch.float32, device=device)
    sg_l, scn_l, sv_l = [], [], []
    for _ in range(2):
        for st in range(0, N, 512):
            en = min(N, st + 512)
            fg, fcn, fcd, vm = rg[st:en], rcn[st:en], rcd[st:en], rv[st:en]
            B = fg.size(0)
            m1 = (torch.rand((B, L), device=device) < 0.5) & (vm == 1); m1[:, 0] = False
            a1 = ((vm == 1) & (~m1)).long()
            in_g1 = torch.where(a1 == 1, fg, torch.where(m1, torch.ones_like(fg), torch.zeros_like(fg)))
            in_c1 = fcn * a1.unsqueeze(-1).float()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gl1, pcn1 = model(in_g1, in_c1, a1, vm)
            gl1 = gl1.float(); gl1[:, :, 0:2] = -1e9
            tv, ti = torch.topk(gl1, k=top_k, dim=-1)
            pick = torch.multinomial(F.softmax(tv, dim=-1).view(-1, top_k), 1).view(B, L, 1)
            gen_g = ti.gather(-1, pick).squeeze(-1)
            cf_g = torch.where(m1, gen_g, fg)
            gdeg = centers_t[gen_g]
            pdeg1 = mapper.denormalize_coords_torch(pcn1.float())
            sdiff = haversine_m_torch(pdeg1[..., 0], pdeg1[..., 1], gdeg[..., 0], gdeg[..., 1])
            cdeg = torch.where((sdiff <= 250.0).unsqueeze(-1), pdeg1, gdeg)
            ccn = torch.stack([
                2.0 * (cdeg[..., 0] - mapper.lon_min) / max(1e-6, mapper.lon_max - mapper.lon_min) - 1.0,
                2.0 * (cdeg[..., 1] - mapper.lat_min) / max(1e-6, mapper.lat_max - mapper.lat_min) - 1.0,
            ], dim=-1)
            cf_cn = torch.where(m1.unsqueeze(-1), ccn, fcn)
            changed = (((cf_g != fg) & m1).float().sum(dim=-1) / m1.float().sum(dim=-1).clamp(min=1.0)) > 0.05

            if fidelity_control:
                a2 = m1.long(); m2 = (a1 == 1)
                in_g2 = torch.where(a2 == 1, cf_g, torch.where(m2, torch.ones_like(fg), torch.zeros_like(fg)))
                in_c2 = cf_cn * a2.unsqueeze(-1).float()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    gl2, pcn2 = model(in_g2, in_c2, a2, vm)
                gl2 = gl2.float(); gl2[:, :, 0:2] = -1e9
                ts2 = gl2.gather(-1, fg.unsqueeze(-1))
                rk2 = (gl2 > ts2).sum(dim=-1) + 1
                pdeg2 = mapper.denormalize_coords_torch(pcn2.float())
                err2 = haversine_m_torch(pdeg2[..., 0], pdeg2[..., 1], fcd[..., 0], fcd[..., 1])
                m2f = m2.float(); den = m2f.sum(dim=-1).clamp(min=1.0)
                amae = (err2 * m2f).sum(dim=-1) / den
                ttr = (((rk2 <= tau) & m2).float().sum(dim=-1)) / den
                acc = changed & (amae <= max_anchor_mae_m) & (ttr >= min_rate)
            else:
                acc = changed
            if acc.any():
                sg_l.append(cf_g[acc]); scn_l.append(cf_cn[acc]); sv_l.append(vm[acc])

    sg, scn, sv = torch.cat(sg_l), torch.cat(scn_l), torch.cat(sv_l)
    raw = len(sg)
    if len(sg) > max_count:
        # UNIFORM random sampling from fidelity-passing pool (preserves full spatial coverage!)
        idx = torch.randperm(len(sg), device=device)[:max_count]
        sg, scn, sv = sg[idx], scn[idx], sv[idx]
    return sg, scn, sv, {"raw_accepted": raw, "kept": int(len(sg))}


def run_city(city, cell_deg, device, seed=42):
    base_dir = f"{RAW_DIR}/{city}/TrajBERT"
    tr_npz = np.load(os.path.join(base_dir, f"TrajBERT_{city}_train.npz"))
    te_npz = np.load(os.path.join(base_dir, f"TrajBERT_{city}_test.npz"))
    full_tr = tr_npz["traj"] + tr_npz["miss_label"]
    valid_tr = (tr_npz["attn_mask"] | tr_npz["miss_mask"]).astype(np.int64)
    val_start = len(full_tr) - 2000
    tr_full, tr_vm = full_tr[:2000], valid_tr[:2000]
    va_full, va_am, va_mm, va_vm = full_tr[val_start:], tr_npz["attn_mask"][val_start:], tr_npz["miss_mask"][val_start:], valid_tr[val_start:]
    te_full, te_am, te_mm = te_npz["traj"] + te_npz["miss_label"], te_npz["attn_mask"], te_npz["miss_mask"]
    te_vm = (te_am | te_mm).astype(np.int64)

    mapper = SpatialGridMapper(cell_deg=cell_deg); mapper.fit(tr_full, tr_vm)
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
    vp = (va_g, va_cn, va_cd, torch.tensor(va_am, dtype=torch.long, device=device), torch.tensor(va_mm, dtype=torch.long, device=device))
    tp = (te_g, te_cn, te_cd, torch.tensor(te_am, dtype=torch.long, device=device), torch.tensor(te_mm, dtype=torch.long, device=device))

    set_seed(seed)
    bm = TERI(mapper.num_vocab).to(device)
    bm, bi = train_teri(bm, mapper, tr_g, tr_cn, tr_v, torch.ones(2000, device=device), vp, device, tag=f"TERI-Fix-{city}-Base")
    br = evaluate_gpu_resident(bm, mapper, tp)
    print(f"[TERI-Fix {city} Base] {br}", flush=True)

    # Iter 1 & 2 with Uniform Post-Fidelity Sampling + Matched top_k=5
    res = {"city": city, "base": br, "st_rsi": [], "no_fidelity": []}
    for arm, use_f in [("st_rsi", True), ("no_fidelity", False)]:
        cm, cmae = copy.deepcopy(bm), bi["best_val_mae"]
        pg, pcn, pcd, pv, pw = tr_g.clone(), tr_cn.clone(), tr_cd.clone(), tr_v.clone(), torch.ones(2000, device=device)
        for it in [1, 2]:
            sg, scn, sv, gs = generate_uniform_post_fidelity(cm, mapper, pg, pcn, pcd, pv, device, fidelity_control=use_f, tau=5, max_anchor_mae_m=max(100.0, cmae * 1.25), min_rate=0.65, top_k=5, max_count=800, seed=seed + it * 100 + (0 if use_f else 50))
            scd = mapper.denormalize_coords_torch(scn)
            pg, pcn, pcd, pv = torch.cat([pg, sg]), torch.cat([pcn, scn]), torch.cat([pcd, scd]), torch.cat([pv, sv])
            pw = torch.cat([pw, torch.full((len(sg),), 0.5, device=device)])
            set_seed(seed + it)
            nm = TERI(mapper.num_vocab).to(device)
            nm, ni = train_teri(nm, mapper, pg, pcn, pv, pw, vp, device, tag=f"TERI-Fix-{city}-{arm}-It{it}")
            tr = evaluate_gpu_resident(nm, mapper, tp)
            print(f"[TERI-Fix {city} {arm} It{it}] {tr}", flush=True)
            res[arm].append({"iter": it, "gen": gs, "test": tr})
            cm, cmae = nm, ni["best_val_mae"]
    json.dump(res, open(f"{ROOT_DIR}/outputs/paper_suite/teri_uniform_{city}_s42.json", "w"), indent=2)


if __name__ == "__main__":
    dev = torch.device(f"cuda:{GPU}")
    run_city("chengdu", 0.001, dev, 42)
    run_city("porto", 0.002, dev, 42)
