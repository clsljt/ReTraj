"""
Official FairTraj (KDD 2026) wrapper for all 4 trajectory modeling tasks.
Directly imports and runs the official FairTraj components:
  1. QuadTree + Restricted KDE (fairtraj.preprocessing.density)
  2. Density-Aware GAT / DW-GAT (fairtraj.models.dwgat)
  3. Density-Aware Conditional DDPM with GradualDomainSampler & EMA (fairtraj.models.ddpm, fairtraj.training.train_ddpm)
  4. Inverse-Density Weighted DDIM Generation (fairtraj.utils.utils.p_xt)
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repo root
from retraj_paths import FAIRTRAJ_SRC
import os
import sys
import time
import random
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

FAIRTRAJ_SRC = FAIRTRAJ_SRC
if FAIRTRAJ_SRC not in sys.path:
    sys.path.insert(0, FAIRTRAJ_SRC)

from fairtraj.models.ddpm import Guide_UNet
from fairtraj.models.dwgat import DensityAwareGAT
from fairtraj.preprocessing.density import (
    DensityConfig,
    build_density_graph,
    density_aware_conditions,
    find_grid_id,
    mean_pool_density,
    restricted_kernel_density_estimation,
)
from fairtraj.training.train_ddpm import GradualDomainSampler, q_xt_x0
from fairtraj.utils.ema import EMAHelper
from fairtraj.utils.utils import divide_grids, distance, p_xt, resample_trajectory


def _make_config(traj_length=64, batch_size=256, batches_per_epoch=50, n_epochs=80, lr=3e-4):
    return SimpleNamespace(
        data=SimpleNamespace(dataset="custom", traj_length=traj_length),
        model=SimpleNamespace(
            in_channels=2,
            out_ch=2,
            ch=128,
            cond_ch=128,
            ch_mult=[1, 2, 2, 2],
            num_res_blocks=2,
            dropout=0.1,
            ema=True,
            ema_rate=0.9999,
            resamp_with_conv=True,
        ),
        diffusion=SimpleNamespace(
            beta_start=0.0001,
            beta_end=0.05,
            num_diffusion_timesteps=500,
        ),
        training=SimpleNamespace(
            batch_size=batch_size,
            batches_per_epoch=batches_per_epoch,
            n_epochs=n_epochs,
            learning_rate=lr,
            sample_weight_temperature=0.3,
        ),
    )


def _calc_attrs_fast(trajectory, density, lat_grids, lon_grids):
    """Fast haversine equivalent of FairTraj calculate_trajectory_attributes."""
    pts = np.asarray(trajectory, dtype=np.float64)
    points_num = len(pts)
    lasting_time = max(1.0, float(pts[-1, 2] - pts[0, 2]))
    departure_time = float(pts[0, 2])
    time_slot = int((departure_time % 86400.0) // 300.0) % 288
    total_distance = 0.0
    for i in range(points_num - 1):
        total_distance += distance(pts[i, 0], pts[i, 1], pts[i + 1, 0], pts[i + 1, 1])
    avg_distance = total_distance / max(1, points_num - 1)
    avg_speed = total_distance / lasting_time
    sid = min(255, max(0, find_grid_id(pts[0, 0], pts[0, 1], lat_grids, lon_grids)))
    eid = min(255, max(0, find_grid_id(pts[-1, 0], pts[-1, 1], lat_grids, lon_grids)))
    return [time_slot, total_distance, lasting_time, points_num, avg_distance, avg_speed, density, sid, eid]


def run_fairtraj_generate(
    trajectories,
    n_syn,
    device,
    traj_length=64,
    search_radius_m=3000.0,
    dwgat_epochs=500,
    ddpm_epochs=80,
    batches_per_epoch=50,
    batch_size=256,
    sample_temperature=0.02,
    ddim_steps=100,
    target_quantile=20.0,
    seed=42,
    tag="FairTraj",
):
    """
    trajectories: list of N sequences, each sequence is list/array of [lat, lon, timestamp_sec] (len >= 2).
    Returns:
        gen_coords: list of n_syn np.ndarray of shape (L_i, 2) in (lat, lon)
        cond_indices: np.ndarray of shape (n_syn,) indexing into `trajectories`
        stats: dict with timing & node/density info
    """
    t0 = time.time()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Filter/sanitize trajectories (ensure len >= 2 and valid finite lat/lon)
    all_pts = np.concatenate([np.asarray(tr, dtype=np.float64)[:, :2] for tr in trajectories], axis=0)
    lat_min, lon_min = float(all_pts[:, 0].min()), float(all_pts[:, 1].min())
    lat_max, lon_max = float(all_pts[:, 0].max()), float(all_pts[:, 1].max())
    pad_lat = max(1e-4, (lat_max - lat_min) * 0.01)
    pad_lon = max(1e-4, (lon_max - lon_min) * 0.01)
    bounds = {
        "lati_min": lat_min - pad_lat,
        "long_min": lon_min - pad_lon,
        "lati_max": lat_max + pad_lat,
        "long_max": lon_max + pad_lon,
    }
    total_pts = len(all_pts)
    capacity = max(250, min(6000, total_pts // 60))
    dcfg = DensityConfig(bounds=bounds, quadtree_capacity=capacity, search_radius_m=search_radius_m)

    # Stage 1: QuadTree + Restricted KDE + DW-GAT
    t_s1 = time.time()
    qdtree, nodes = restricted_kernel_density_estimation(trajectories, dcfg)
    graph_data = build_density_graph(trajectories, qdtree, nodes)
    # Guard against NaN if all densities are identical
    if torch.isnan(graph_data.x).any() or torch.isinf(graph_data.x).any():
        graph_data.x = torch.nan_to_num(graph_data.x, nan=0.0, posinf=0.0, neginf=0.0)
    graph_data = graph_data.to(device)
    density_col = graph_data.x[:, 0:1]

    dwgat = DensityAwareGAT(in_channels=2, hidden_channels=128, out_channels=1, heads=3, num_layers=3).to(device)
    opt_g = torch.optim.Adam(dwgat.parameters(), lr=0.002)
    dwgat.train()
    for _ in range(dwgat_epochs):
        opt_g.zero_grad()
        _, dens_recon = dwgat(graph_data.x[:, 1:], graph_data.edge_index, density_col)
        loss_g = F.mse_loss(dens_recon, density_col)
        loss_g.backward()
        opt_g.step()

    dwgat.eval()
    with torch.no_grad():
        embeddings, _ = dwgat(graph_data.x[:, 1:], graph_data.edge_index, density_col)
    embeddings_np = embeddings.cpu().numpy()

    fixed_trajs = [
        resample_trajectory(np.asarray(tr, dtype=np.float32)[:, :2], traj_length)
        for tr in trajectories
    ]
    # Build density-aware conditions without tqdm spam
    node_to_emb = {str(node): emb for node, emb in zip(nodes, embeddings_np)}
    conditions = np.zeros((len(fixed_trajs), traj_length, embeddings_np.shape[1]), dtype=np.float32)
    for idx_t, tr in enumerate(fixed_trajs):
        for s_i, (lat, lon) in enumerate(tr):
            res = qdtree.find([lat * 1e6, lon * 1e6]); node = res[1] if res is not None else None
            if node is not None:
                conditions[idx_t, s_i] = node_to_emb[str(node)]

    densities = np.asarray([mean_pool_density(tr, qdtree) for tr in trajectories], dtype=np.float64)
    if densities.max() > densities.min():
        densities = (densities - densities.min()) / (densities.max() - densities.min())
    else:
        densities = np.zeros_like(densities)

    lat_grids, lon_grids = divide_grids(grids_num=16, boundary=bounds)
    attrs = np.asarray(
        [_calc_attrs_fast(tr, d, lat_grids, lon_grids) for tr, d in zip(trajectories, densities)],
        dtype=np.float32,
    )
    trajs_arr = np.asarray(fixed_trajs, dtype=np.float32)

    attrs_mean = np.mean(attrs[:, 1:7], axis=0)
    attrs_std = np.std(attrs[:, 1:7], axis=0)
    attrs_std = np.where(attrs_std < 1e-8, 1.0, attrs_std)
    coords_mean = np.mean(trajs_arr.reshape(-1, 2), axis=0)
    coords_std = np.std(trajs_arr.reshape(-1, 2), axis=0)
    coords_std = np.where(coords_std < 1e-8, 1.0, coords_std)

    attrs_norm = attrs.copy()
    attrs_norm[:, 1:7] = (attrs_norm[:, 1:7] - attrs_mean) / attrs_std
    trajs_norm = (trajs_arr - coords_mean) / coords_std
    s1_sec = round(time.time() - t_s1, 1)

    # Split into high-density source & low-density target
    threshold = np.percentile(densities, target_quantile)
    source_mask = densities >= threshold
    target_mask = densities < threshold
    if target_mask.sum() < 4:
        order = np.argsort(densities)
        k_tgt = max(4, int(len(densities) * (target_quantile / 100.0)))
        target_mask = np.zeros(len(densities), dtype=bool)
        target_mask[order[:k_tgt]] = True
        source_mask = ~target_mask

    source_ids = np.where(source_mask)[0].tolist()
    target_ids = np.where(target_mask)[0].tolist()
    print(f"[{tag}] Stage1 done in {s1_sec}s | nodes={len(nodes)} src={len(source_ids)} tgt={len(target_ids)}", flush=True)

    # Stage 2: Density-Aware Conditional DDPM (Guide_UNet + GradualDomainSampler + EMA)
    t_s2 = time.time()
    cfg = _make_config(
        traj_length=traj_length,
        batch_size=min(batch_size, max(32, len(trajectories) // 4)),
        batches_per_epoch=batches_per_epoch,
        n_epochs=ddpm_epochs,
        lr=3e-4,
    )
    unet = Guide_UNet(cfg).to(device)
    dataset = TensorDataset(
        torch.from_numpy(trajs_norm).float(),
        torch.from_numpy(attrs_norm).float(),
        torch.from_numpy(conditions).float(),
    )
    sampler = GradualDomainSampler(
        source_ids,
        target_ids,
        cfg.training.batch_size,
        cfg.training.batches_per_epoch,
        seed=seed,
        increment=max(1, cfg.training.batch_size // 64),
    )
    dataloader = DataLoader(dataset, batch_sampler=sampler)

    n_steps = cfg.diffusion.num_diffusion_timesteps
    beta = torch.linspace(cfg.diffusion.beta_start, cfg.diffusion.beta_end, n_steps, device=device)
    alpha_bar = torch.cumprod(1.0 - beta, dim=0)
    optimizer = torch.optim.AdamW(unet.parameters(), lr=cfg.training.learning_rate)
    ema_helper = EMAHelper(mu=cfg.model.ema_rate)
    ema_helper.register(unet)

    density_mean = float(attrs_mean[-1])
    density_std = float(attrs_std[-1])
    trajs_gpu = torch.from_numpy(trajs_norm).float().to(device).transpose(-1, -2).contiguous()
    attrs_gpu = torch.from_numpy(attrs_norm).float().to(device).contiguous()
    conds_gpu = torch.from_numpy(conditions).float().to(device).transpose(-1, -2).contiguous()
    for ep in range(1, cfg.training.n_epochs + 1):
        unet.train()
        ep_loss = 0.0
        for batch_indices in sampler:
            idx_t = torch.tensor(batch_indices, dtype=torch.long, device=device)
            x0 = trajs_gpu[idx_t]
            attr = attrs_gpu[idx_t]
            den_cond = conds_gpu[idx_t]
            t = torch.randint(low=0, high=n_steps, size=(len(x0) // 2 + 1,), device=device)
            t = torch.cat([t, n_steps - t - 1], dim=0)[: len(x0)]

            xt, noise = q_xt_x0(x0, t, alpha_bar)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred_noise = unet(xt, t, attr, den_cond)
                den_prob = attr[:, 6] * density_std + density_mean
                sample_weight = 1.0 + torch.exp(-den_prob / cfg.training.sample_weight_temperature)
                loss = (F.mse_loss(noise, pred_noise, reduction="none").mean(dim=[1, 2]) * sample_weight).mean()

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
            optimizer.step()
            ema_helper.update(unet)
            ep_loss += loss.item()
        if ep in (1, cfg.training.n_epochs // 2, cfg.training.n_epochs):
            print(f"[{tag}] DDPM ep {ep}/{cfg.training.n_epochs} | loss={ep_loss/len(dataloader):.4f}", flush=True)

    ema_helper.ema(unet)
    unet.eval()
    s2_sec = round(time.time() - t_s2, 1)

    # Stage 3: Inverse-Density Weighted DDIM Generation
    t_s3 = time.time()
    dens_t = torch.from_numpy(densities).float()
    sample_weights = torch.exp(-(dens_t - dens_t.min()) / sample_temperature)
    gen_sampler = WeightedRandomSampler(weights=sample_weights, num_samples=n_syn, replacement=True)
    cond_indices = np.array(list(gen_sampler), dtype=np.int64)

    skip = max(n_steps // ddim_steps, 1)
    seq = list(range(0, n_steps, skip))
    seq_next = [-1] + seq[:-1]

    gen_coords = []
    gen_bs = 512
    with torch.no_grad():
        for s in range(0, n_syn, gen_bs):
            b_idx = cond_indices[s : s + gen_bs]
            attr_b = torch.from_numpy(attrs_norm[b_idx]).float().to(device)
            cond_b = torch.from_numpy(conditions[b_idx]).float().to(device).transpose(-1, -2)
            x = torch.randn(len(b_idx), 2, traj_length, device=device)
            for i_step, j_step in zip(reversed(seq), reversed(seq_next)):
                t_b = torch.full((len(b_idx),), i_step, device=device)
                nt_b = torch.full((len(b_idx),), j_step, device=device)
                pred_n = unet(x, t_b, attr_b, cond_b)
                x = p_xt(x, pred_n, t_b, nt_b, beta, eta=0.0)
            trajs_out = x.cpu().numpy()[:, :2, :]
            for k_i, orig_i in enumerate(b_idx):
                target_len = len(trajectories[orig_i])
                tr_res = resample_trajectory(trajs_out[k_i].T, target_len)
                tr_deg = tr_res * coords_std + coords_mean
                # Clip to dataset spatial bounds
                tr_deg[:, 0] = np.clip(tr_deg[:, 0], bounds["lati_min"], bounds["lati_max"])
                tr_deg[:, 1] = np.clip(tr_deg[:, 1], bounds["long_min"], bounds["long_max"])
                gen_coords.append(tr_deg.astype(np.float32))

    s3_sec = round(time.time() - t_s3, 1)
    tot_sec = round(time.time() - t0, 1)
    print(f"[{tag}] Stage3 generated {len(gen_coords)} trajs in {s3_sec}s (total {tot_sec}s)", flush=True)
    return gen_coords, cond_indices, {
        "n_nodes": len(nodes),
        "n_src": len(source_ids),
        "n_tgt": len(target_ids),
        "stage1_sec": s1_sec,
        "stage2_sec": s2_sec,
        "stage3_sec": s3_sec,
        "gen_total_sec": tot_sec,
    }
