import argparse
import os
import pickle
from datetime import timedelta
import numpy as np
import pandas as pd


def haversine_matrix(coords_deg: np.ndarray) -> np.ndarray:
    """coords_deg: (N, 2) [lat, lon] in degrees -> (N, N) distance in km."""
    lat = np.radians(coords_deg[:, 0:1])
    lon = np.radians(coords_deg[:, 1:2])
    dlat = lat - lat.T
    dlon = lon - lon.T
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat) * np.cos(lat.T) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return 6371.0 * c


def build_geo_neighbors(coords_deg: np.ndarray, radius_km: float = 10.0, max_k: int = 200, min_k: int = 50):
    """For each POI (1..N, index 0 is PAD), build spatial neighbor lists."""
    n = len(coords_deg)
    dist_mat = haversine_matrix(coords_deg)
    neighbors = {0: np.array([], dtype=np.int64)}
    for i in range(n):
        d = dist_mat[i]
        order = np.argsort(d)
        # exclude self
        order = order[order != i]
        within = order[d[order] <= radius_km]
        if len(within) >= min_k:
            chosen = within[:max_k]
        else:
            chosen = order[:min(max_k, max(min_k, len(order)))]
        # +1 because loc_id 0 is reserved for PAD
        neighbors[i + 1] = (chosen + 1).astype(np.int64)
    return neighbors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--min_poi_freq", type=int, default=5)
    parser.add_argument("--min_user_records", type=int, default=10)
    parser.add_argument("--min_session_len", type=int, default=2)
    parser.add_argument("--min_sessions", type=int, default=5)
    parser.add_argument("--session_gap_hours", type=float, default=72.0)
    parser.add_argument("--dedup_minutes", type=float, default=10.0)
    parser.add_argument("--radius_km", type=float, default=10.0)
    args = parser.parse_args()

    print(f"Loading {args.csv}...")
    df = pd.read_csv(args.csv)
    df = df.dropna(subset=["user", "venue_id", "utc_time", "lat", "lon", "time"]).copy()

    # Convert UTC + offset(minutes) to local time
    utc_dt = pd.to_datetime(df["utc_time"], format="%a %b %d %H:%M:%S +0000 %Y", errors="coerce")
    if utc_dt.isna().mean() > 0.1:
        utc_dt = pd.to_datetime(df["utc_time"], errors="coerce")
    df["local_dt"] = utc_dt + pd.to_timedelta(df["time"].astype(float), unit="m")
    df = df.dropna(subset=["local_dt"]).copy()
    df["ts"] = df["local_dt"].astype("datetime64[s]").astype("int64")
    df = df.sort_values(["user", "ts"]).reset_index(drop=True)

    # Deduplicate consecutive same-POI check-ins within dedup_minutes
    if args.dedup_minutes > 0:
        same_user = df["user"] == df["user"].shift(1)
        same_poi = df["venue_id"] == df["venue_id"].shift(1)
        close_time = (df["ts"] - df["ts"].shift(1)) <= args.dedup_minutes * 60.0
        df = df[~(same_user & same_poi & close_time)].reset_index(drop=True)

    # Iterative k-core-like filtering
    for _ in range(3):
        poi_cnt = df["venue_id"].value_counts()
        df = df[df["venue_id"].isin(poi_cnt[poi_cnt >= args.min_poi_freq].index)]
        usr_cnt = df["user"].value_counts()
        df = df[df["user"].isin(usr_cnt[usr_cnt >= args.min_user_records].index)]
    df = df.sort_values(["user", "ts"]).reset_index(drop=True)

    # Time slot: 48 slots (0-23 weekday, 24-47 weekend)
    hour = df["local_dt"].dt.hour.to_numpy()
    is_wknd = (df["local_dt"].dt.dayofweek >= 5).to_numpy().astype(np.int64)
    df["time_slot"] = is_wknd * 24 + hour

    # Split sessions per user
    gap_sec = args.session_gap_hours * 3600.0
    user_sessions_raw = {}
    for uid_raw, g in df.groupby("user", sort=False):
        tss = g["ts"].to_numpy()
        locs = g["venue_id"].to_numpy()
        slots = g["time_slot"].to_numpy()
        lats = g["lat"].to_numpy()
        lons = g["lon"].to_numpy()
        sessions = []
        cur = [(locs[0], int(slots[0]), int(tss[0]), float(lats[0]), float(lons[0]))]
        for i in range(1, len(g)):
            if tss[i] - tss[i - 1] > gap_sec:
                if len(cur) >= args.min_session_len:
                    sessions.append(cur)
                cur = []
            cur.append((locs[i], int(slots[i]), int(tss[i]), float(lats[i]), float(lons[i])))
        if len(cur) >= args.min_session_len:
            sessions.append(cur)
        if len(sessions) >= args.min_sessions:
            user_sessions_raw[uid_raw] = sessions

    # Rebuild contiguous IDs ONLY from kept users & train-seen POIs
    # First split sessions per user: 70% train, 10% val, 20% test (at least 1 val and 1 test)
    train_pois = set()
    user_splits_raw = {}
    for u_raw, sess_list in user_sessions_raw.items():
        m = len(sess_list)
        n_test = max(1, int(round(0.2 * m)))
        n_val = max(1, int(round(0.1 * m)))
        n_train = m - n_val - n_test
        if n_train < 2:
            continue
        tr, va, te = sess_list[:n_train], sess_list[n_train:n_train + n_val], sess_list[n_train + n_val:]
        for s in tr:
            for ev in s:
                train_pois.add(ev[0])
        user_splits_raw[u_raw] = (tr, va, te)

    # Filter val/test events to train-known POIs to avoid OOV target leakage/distortion
    poi2id = {p: idx + 1 for idx, p in enumerate(sorted(train_pois))}  # 0 reserved for PAD
    uid2id = {u: idx for idx, u in enumerate(sorted(user_splits_raw.keys()))}

    poi_coords = np.zeros((len(poi2id) + 1, 2), dtype=np.float32)
    poi_coord_acc = {}

    users_data = {}
    n_tr_sess = n_va_sess = n_te_sess = 0
    n_tr_ev = n_va_ev = n_te_ev = 0

    for u_raw, (tr, va, te) in user_splits_raw.items():
        uid = uid2id[u_raw]

        def encode_sessions(s_list, record_coords=False):
            out = []
            for s in s_list:
                enc = []
                for venue_id, slot, ts, lat, lon in s:
                    if venue_id not in poi2id:
                        continue
                    lid = poi2id[venue_id]
                    if record_coords and lid not in poi_coord_acc:
                        poi_coord_acc[lid] = (lat, lon)
                    enc.append((lid, slot, ts))
                if len(enc) >= args.min_session_len:
                    out.append(enc)
            return out

        tr_enc = encode_sessions(tr, record_coords=True)
        va_enc = encode_sessions(va)
        te_enc = encode_sessions(te)
        if not tr_enc or not va_enc or not te_enc:
            continue
        users_data[uid] = {"train": tr_enc, "val": va_enc, "test": te_enc}
        n_tr_sess += len(tr_enc); n_va_sess += len(va_enc); n_te_sess += len(te_enc)
        n_tr_ev += sum(len(s) for s in tr_enc)
        n_va_ev += sum(len(s) for s in va_enc)
        n_te_ev += sum(len(s) for s in te_enc)

    # Re-index users densely in case any were skipped
    final_users = {}
    for new_uid, old_uid in enumerate(sorted(users_data.keys())):
        final_users[new_uid] = users_data[old_uid]

    for lid, (lat, lon) in poi_coord_acc.items():
        poi_coords[lid] = [lat, lon]

    print(f"Building geo neighbors for {len(poi2id)} POIs...")
    geo_neighbors = build_geo_neighbors(poi_coords[1:], radius_km=args.radius_km)

    dataset = {
        "users": final_users,
        "num_users": len(final_users),
        "num_locs": len(poi2id) + 1,  # 0 is PAD
        "num_times": 48,
        "poi_coords": poi_coords,
        "geo_neighbors": geo_neighbors,
        "meta": {
            "source_csv": args.csv,
            "min_poi_freq": args.min_poi_freq,
            "session_gap_hours": args.session_gap_hours,
            "train_sessions": n_tr_sess,
            "val_sessions": n_va_sess,
            "test_sessions": n_te_sess,
            "train_events": n_tr_ev,
            "val_events": n_va_ev,
            "test_events": n_te_ev,
        },
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump(dataset, f)
    print(f"Saved -> {args.out}")
    print(f"Users={dataset['num_users']}, Locs={dataset['num_locs']-1}, "
          f"Sessions(tr/va/te)={n_tr_sess}/{n_va_sess}/{n_te_sess}, "
          f"Events(tr/va/te)={n_tr_ev}/{n_va_ev}/{n_te_ev}")


if __name__ == "__main__":
    main()
