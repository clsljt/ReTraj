import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repo root
from retraj_paths import DATA_DIR, RAW_DIR, GPU
import datetime
import os
import pickle
from collections import Counter, defaultdict

import numpy as np
from run_rotan_multi_iter import run_multi

out_pkl = f"{DATA_DIR}/gowalla_sparse.pkl"
if not os.path.exists(out_pkl):
    print("Preparing Gowalla sparse check-in pkl (strict per-user 70/10/20 temporal split)...", flush=True)
    raw_path = f"{RAW_DIR}/gowalla/Checkins_Unknown.txt"
    # Read first 1.2M check-ins (rich Austin/US users) and filter for clean sparse benchmark
    user_recs = defaultdict(list)
    poi_coords_raw = {}
    with open(raw_path) as f:
        for idx, line in enumerate(f):
            if idx >= 1200000:
                break
            parts = line.strip().split("\t")
            if len(parts) < 5:
                continue
            try:
                uid, ts_str, lat, lon, pid = parts[0], parts[1], float(parts[2]), float(parts[3]), parts[4]
            except ValueError:
                continue
            if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                continue
            try:
                dt = datetime.datetime.strptime(ts_str, "%Y-%m-%dT%H:%M:%SZ")
                ts = int(dt.timestamp())
                tslot = dt.hour * 2 + (1 if dt.minute >= 30 else 0)
            except Exception:
                continue
            user_recs[uid].append((pid, tslot, ts))
            if pid not in poi_coords_raw:
                poi_coords_raw[pid] = (lat, lon)

    # Filter POIs >= 15, users >= 15 & <= 200 (truly sparse!)
    poi_cnt = Counter(r[0] for recs in user_recs.values() for r in recs)
    valid_pois = {p for p, c in poi_cnt.items() if c >= 15}
    poi2id = {p: i + 1 for i, p in enumerate(sorted(valid_pois))}

    users_dict = {}
    uid_new = 0
    for uid, recs in user_recs.items():
        recs = [r for r in recs if r[0] in poi2id]
        if len(recs) < 15 or len(recs) > 200:
            continue
        recs.sort(key=lambda x: x[2])
        # Split into 72h sessions
        sessions, cur = [], [recs[0]]
        for r in recs[1:]:
            if r[2] - cur[-1][2] > 72 * 3600:
                if len(cur) >= 2:
                    sessions.append([(poi2id[x[0]], x[1], x[2]) for x in cur])
                cur = [r]
            else:
                cur.append(r)
        if len(cur) >= 2:
            sessions.append([(poi2id[x[0]], x[1], x[2]) for x in cur])
        if len(sessions) < 5:
            continue
        n = len(sessions)
        n_tr = max(3, int(n * 0.7))
        n_va = max(1, int(n * 0.1))
        if n_tr + n_va >= n:
            n_tr = n - 2
            n_va = 1
        users_dict[uid_new] = {
            "train": sessions[:n_tr],
            "val": sessions[n_tr : n_tr + n_va],
            "test": sessions[n_tr + n_va :],
        }
        uid_new += 1
        if uid_new >= 2500:
            break

    poi_coords = {poi2id[p]: poi_coords_raw[p] for p in poi2id}
    data = {
        "users": users_dict,
        "num_users": uid_new,
        "num_locs": len(poi2id) + 1,
        "num_times": 48,
        "poi_coords": poi_coords,
        "meta": {"source": "gowalla", "users": uid_new, "locs": len(poi2id)},
    }
    pickle.dump(data, open(out_pkl, "wb"))
    print(f"Saved {out_pkl}: users={uid_new}, locs={len(poi2id)}", flush=True)

run_multi("gowalla", out_pkl, gpu=GPU, seed=42, iters=3)
