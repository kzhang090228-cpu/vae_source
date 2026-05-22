#!/usr/bin/env python3
"""
Generate synthetic CICFlowMeter-like flow CSV with:
  1) Normal traffic
  2) Beaconing traffic mixed in
and *additional temporal + host-aggregation features* that make beaconing easier to detect.

Output format:
- Numeric CICIDS-like columns + extra numeric temporal/host features.
- A Label column with BENIGN and BEACON.
- Optional leading spaces in column headers (to mimic CICIDS2017 quirks).



Example:
  python beacon_enhanced.py --out beacon_temporal.csv --n 300000 --beacon-frac 0.02
  python vae_cicids2017.py --csv beacon_temporal.csv --model all

"""

from __future__ import annotations

import argparse
import numpy as np
import pandas as pd


# -----------------------------
# Helpers
# -----------------------------
def safe_div(n: np.ndarray, d: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    return n / (d + eps)


def lognormal(rng: np.random.Generator, mean: float, sigma: float, size: int, low: float = 0.0) -> np.ndarray:
    x = rng.lognormal(mean, sigma, size=size)
    return np.clip(x, low, None)


def clipped_normal(rng: np.random.Generator, mean: float, std: float, size: int, low: float = 0.0) -> np.ndarray:
    x = rng.normal(mean, std, size=size)
    return np.clip(x, low, None)


def iat_stats_from_duration_packets(rng: np.random.Generator, duration_us: np.ndarray, total_pkts: np.ndarray):
    gaps = np.maximum(total_pkts - 1, 1)
    base_mean = safe_div(duration_us, gaps)
    iat_mean = base_mean * rng.lognormal(mean=0.0, sigma=0.25, size=len(duration_us))
    iat_std = iat_mean * rng.uniform(0.05, 0.8, size=len(duration_us))
    iat_min = np.clip(iat_mean - rng.uniform(0.3, 1.2, size=len(duration_us)) * iat_std, 0, None)
    iat_max = iat_mean + rng.uniform(0.3, 2.5, size=len(duration_us)) * iat_std
    return iat_mean, iat_std, iat_max, iat_min


def pkt_len_stats(rng: np.random.Generator, mean: np.ndarray, std_frac_range=(0.05, 0.5)):
    std = mean * rng.uniform(std_frac_range[0], std_frac_range[1], size=len(mean))
    pmin = np.clip(mean - rng.uniform(0.5, 1.5, size=len(mean)) * std, 0, None)
    pmax = mean + rng.uniform(0.5, 2.0, size=len(mean)) * std
    return pmax, pmin, mean, std


# -----------------------------
# Core generator
# -----------------------------
def generate_dataset(
    n: int,
    beacon_frac: float,
    n_hosts: int,
    beacon_host_frac: float,
    seed: int = 7,
    include_leading_spaces: bool = True,
    benign_web_heavy: float = 0.75,
    beacon_period_s: float = 60.0,
    beacon_jitter: float = 0.10,  # relative jitter of beacon period
    host_window_s: float = 300.0,  # aggregation window (5 minutes)
) -> pd.DataFrame:
    """
    Creates per-host sequences of flows with timestamps, then derives temporal + aggregation features.
    """
    rng = np.random.default_rng(seed)

    n_beacon = int(round(n * beacon_frac))
    n_benign = n - n_beacon

    # Choose which hosts are beaconing hosts
    hosts = np.arange(n_hosts, dtype=int)
    n_beacon_hosts = max(1, int(round(n_hosts * beacon_host_frac)))
    beacon_hosts = set(rng.choice(hosts, size=n_beacon_hosts, replace=False).tolist())
    non_beacon_hosts = np.array([h for h in hosts if h not in beacon_hosts], dtype=int)

    # Assign each flow to a host
    # - Benign flows spread across all hosts
    # - Beacon flows only from beacon_hosts
    host_b = rng.integers(0, n_hosts, size=n_benign, endpoint=False)
    host_a = rng.choice(np.array(list(beacon_hosts), dtype=int), size=n_beacon, replace=True)

    # -------------------------
    # Generate per-flow "timestamps" (seconds since start) per host
    # -------------------------
    # Benign: Poisson-ish arrivals per host with variable rate
    # Beacon: near-periodic arrivals per host (period ~ beacon_period_s) with jitter

    # For benign, sample interarrival times from lognormal to mimic burstiness
    # We'll generate per-host sequences by first allocating counts per host, then cumulatively summing interarrivals.
    def make_benign_times_for_host(count: int) -> np.ndarray:
        if count <= 0:
            return np.empty(0, dtype=float)
        # Many short interarrivals + occasional long gaps
        mix = rng.random(count)
        ia = np.empty(count)
        ia[mix < benign_web_heavy] = lognormal(rng, mean=0.0, sigma=0.9, size=(mix < benign_web_heavy).sum())   # median ~1s
        ia[mix >= benign_web_heavy] = lognormal(rng, mean=2.0, sigma=1.0, size=(mix >= benign_web_heavy).sum()) # occasional long gaps
        t = np.cumsum(ia)
        return t

    def make_beacon_times_for_host(count: int) -> np.ndarray:
        if count <= 0:
            return np.empty(0, dtype=float)
        # Near-periodic with jitter (relative)
        base = beacon_period_s
        jitter = rng.normal(0.0, beacon_jitter * base, size=count)
        ia = np.clip(base + jitter, 1.0, None)
        # Add occasional missed beacon (simulate stealthy drift)
        miss = rng.random(count) < 0.03
        ia[miss] *= rng.uniform(1.5, 3.5, size=miss.sum())
        return np.cumsum(ia)

    # Count per host
    b_counts = np.bincount(host_b, minlength=n_hosts)
    a_counts = np.bincount(host_a, minlength=n_hosts)

    # Build times arrays and then map back to flow rows
    benign_times = np.empty(n_benign, dtype=float)
    beacon_times = np.empty(n_beacon, dtype=float)

    # For each host, generate times and assign to the flows for that host
    b_idx_by_host = [np.where(host_b == h)[0] for h in range(n_hosts)]
    a_idx_by_host = [np.where(host_a == h)[0] for h in range(n_hosts)]

    for h in range(n_hosts):
        # benign times
        idxs = b_idx_by_host[h]
        if len(idxs):
            t = make_benign_times_for_host(len(idxs))
            # randomize ordering within host
            rng.shuffle(t)
            benign_times[idxs] = t
        # beacon times
        idxs2 = a_idx_by_host[h]
        if len(idxs2):
            t2 = make_beacon_times_for_host(len(idxs2))
            rng.shuffle(t2)
            beacon_times[idxs2] = t2

    # Combine a global start-time offset per host so different hosts are not aligned
    host_offsets = rng.uniform(0.0, 3600.0, size=n_hosts)  # start within first hour
    benign_ts = benign_times + host_offsets[host_b]
    beacon_ts = beacon_times + host_offsets[host_a]

    # -------------------------
    # Generate CICIDS-like flow feature distributions
    # -------------------------
    common_ports = np.array([80, 443, 53, 123, 22, 25, 110, 143, 3389, 445, 8080, 8443])
    beacon_ports = np.array([443, 80, 53, 8080])

    # BENIGN ports
    dp_b = rng.choice(common_ports, size=n_benign, replace=True)
    ep_mask = rng.random(n_benign) < 0.25
    dp_b[ep_mask] = rng.integers(1024, 65535, size=ep_mask.sum(), endpoint=False)

    # BENIGN durations (us) mixture: short/medium/long
    mix = rng.random(n_benign)
    dur_b = np.empty(n_benign)
    dur_b[mix < 0.60] = lognormal(rng, mean=11.0, sigma=0.6, size=(mix < 0.60).sum())
    dur_b[(mix >= 0.60) & (mix < 0.90)] = lognormal(rng, mean=13.0, sigma=0.7, size=((mix >= 0.60) & (mix < 0.90)).sum())
    dur_b[mix >= 0.90] = lognormal(rng, mean=15.0, sigma=0.7, size=(mix >= 0.90).sum())
    dur_b = np.clip(dur_b, 1e3, 3e7)

    # BENIGN packets
    fwd_pkts_b = np.clip((dur_b / 1e5) * rng.lognormal(0.0, 0.5, size=n_benign) + rng.integers(1, 6, size=n_benign), 1, None).astype(int)
    bwd_pkts_b = np.clip((fwd_pkts_b * rng.uniform(0.2, 1.1, size=n_benign)) + rng.integers(0, 3, size=n_benign), 0, None).astype(int)

    # BENIGN pkt lengths
    fwd_pl_mean_b = clipped_normal(rng, mean=520, std=260, size=n_benign, low=40)
    bwd_pl_mean_b = clipped_normal(rng, mean=640, std=300, size=n_benign, low=40)
    fwd_pl_max_b, fwd_pl_min_b, fwd_pl_mean_b2, fwd_pl_std_b = pkt_len_stats(rng, fwd_pl_mean_b)
    bwd_pl_max_b, bwd_pl_min_b, bwd_pl_mean_b2, bwd_pl_std_b = pkt_len_stats(rng, bwd_pl_mean_b)

    tot_len_fwd_b = (fwd_pl_mean_b2 * fwd_pkts_b * rng.uniform(0.8, 1.2, size=n_benign)).astype(float)
    tot_len_bwd_b = (bwd_pl_mean_b2 * bwd_pkts_b * rng.uniform(0.8, 1.2, size=n_benign)).astype(float)

    dur_s_b = dur_b / 1e6
    flow_bytes_s_b = safe_div(tot_len_fwd_b + tot_len_bwd_b, dur_s_b)
    flow_pkts_s_b = safe_div(fwd_pkts_b + bwd_pkts_b, dur_s_b)

    iat_mean_b, iat_std_b, iat_max_b, iat_min_b = iat_stats_from_duration_packets(rng, dur_b, (fwd_pkts_b + bwd_pkts_b))
    down_up_b = safe_div(tot_len_bwd_b, tot_len_fwd_b + 1e-9)
    avg_pkt_size_b = safe_div(tot_len_fwd_b + tot_len_bwd_b, fwd_pkts_b + bwd_pkts_b)

    # BEACON ports/durations
    dp_a = rng.choice(beacon_ports, size=n_beacon, replace=True, p=[0.60, 0.28, 0.10, 0.02])
    dur_a = lognormal(rng, mean=12.1, sigma=0.35, size=n_beacon)
    dur_a = np.clip(dur_a, 2e4, 8e5)

    # BEACON packets: low and consistent
    fwd_pkts_a = rng.integers(2, 7, size=n_beacon)
    bwd_pkts_a = np.clip(fwd_pkts_a - rng.integers(0, 3, size=n_beacon), 1, None)

    # BEACON sizes: small and consistent
    fwd_pl_mean_a = clipped_normal(rng, mean=170, std=30, size=n_beacon, low=60)
    bwd_pl_mean_a = clipped_normal(rng, mean=230, std=40, size=n_beacon, low=60)
    fwd_pl_max_a, fwd_pl_min_a, fwd_pl_mean_a2, fwd_pl_std_a = pkt_len_stats(rng, fwd_pl_mean_a, std_frac_range=(0.02, 0.12))
    bwd_pl_max_a, bwd_pl_min_a, bwd_pl_mean_a2, bwd_pl_std_a = pkt_len_stats(rng, bwd_pl_mean_a, std_frac_range=(0.02, 0.12))

    tot_len_fwd_a = (fwd_pl_mean_a2 * fwd_pkts_a * rng.uniform(0.95, 1.05, size=n_beacon)).astype(float)
    tot_len_bwd_a = (bwd_pl_mean_a2 * bwd_pkts_a * rng.uniform(0.95, 1.05, size=n_beacon)).astype(float)

    dur_s_a = dur_a / 1e6
    flow_bytes_s_a = safe_div(tot_len_fwd_a + tot_len_bwd_a, dur_s_a)
    flow_pkts_s_a = safe_div(fwd_pkts_a + bwd_pkts_a, dur_s_a)

    iat_mean_a, iat_std_a, iat_max_a, iat_min_a = iat_stats_from_duration_packets(rng, dur_a, (fwd_pkts_a + bwd_pkts_a))
    # Make beacon within-flow timing a bit more regular
    iat_std_a *= rng.uniform(0.15, 0.55, size=n_beacon)
    iat_min_a = np.clip(iat_mean_a - rng.uniform(0.1, 0.6, size=n_beacon) * iat_std_a, 0, None)
    iat_max_a = iat_mean_a + rng.uniform(0.1, 1.2, size=n_beacon) * iat_std_a

    down_up_a = safe_div(tot_len_bwd_a, tot_len_fwd_a + 1e-9)
    avg_pkt_size_a = safe_div(tot_len_fwd_a + tot_len_bwd_a, fwd_pkts_a + bwd_pkts_a)

    # -------------------------
    # Build combined DataFrame (with timestamps & host id)
    # -------------------------
    df_b = pd.DataFrame({
        "Host ID": host_b.astype(int),
        "Timestamp (s)": benign_ts.astype(float),

        "Destination Port": dp_b.astype(int),
        "Flow Duration": dur_b.astype(float),
        "Total Fwd Packets": fwd_pkts_b.astype(int),
        "Total Backward Packets": bwd_pkts_b.astype(int),
        "Total Length of Fwd Packets": tot_len_fwd_b.astype(float),
        "Total Length of Bwd Packets": tot_len_bwd_b.astype(float),

        "Fwd Packet Length Max": fwd_pl_max_b.astype(float),
        "Fwd Packet Length Min": fwd_pl_min_b.astype(float),
        "Fwd Packet Length Mean": fwd_pl_mean_b2.astype(float),
        "Fwd Packet Length Std": fwd_pl_std_b.astype(float),
        "Bwd Packet Length Max": bwd_pl_max_b.astype(float),
        "Bwd Packet Length Min": bwd_pl_min_b.astype(float),
        "Bwd Packet Length Mean": bwd_pl_mean_b2.astype(float),
        "Bwd Packet Length Std": bwd_pl_std_b.astype(float),

        "Flow Bytes/s": flow_bytes_s_b.astype(float),
        "Flow Packets/s": flow_pkts_s_b.astype(float),
        "Flow IAT Mean": iat_mean_b.astype(float),
        "Flow IAT Std": iat_std_b.astype(float),
        "Flow IAT Max": iat_max_b.astype(float),
        "Flow IAT Min": iat_min_b.astype(float),

        "Down/Up Ratio": down_up_b.astype(float),
        "Average Packet Size": avg_pkt_size_b.astype(float),

        "Label": np.array(["BENIGN"] * n_benign, dtype=object),
    })

    df_a = pd.DataFrame({
        "Host ID": host_a.astype(int),
        "Timestamp (s)": beacon_ts.astype(float),

        "Destination Port": dp_a.astype(int),
        "Flow Duration": dur_a.astype(float),
        "Total Fwd Packets": fwd_pkts_a.astype(int),
        "Total Backward Packets": bwd_pkts_a.astype(int),
        "Total Length of Fwd Packets": tot_len_fwd_a.astype(float),
        "Total Length of Bwd Packets": tot_len_bwd_a.astype(float),

        "Fwd Packet Length Max": fwd_pl_max_a.astype(float),
        "Fwd Packet Length Min": fwd_pl_min_a.astype(float),
        "Fwd Packet Length Mean": fwd_pl_mean_a2.astype(float),
        "Fwd Packet Length Std": fwd_pl_std_a.astype(float),
        "Bwd Packet Length Max": bwd_pl_max_a.astype(float),
        "Bwd Packet Length Min": bwd_pl_min_a.astype(float),
        "Bwd Packet Length Mean": bwd_pl_mean_a2.astype(float),
        "Bwd Packet Length Std": bwd_pl_std_a.astype(float),

        "Flow Bytes/s": flow_bytes_s_a.astype(float),
        "Flow Packets/s": flow_pkts_s_a.astype(float),
        "Flow IAT Mean": iat_mean_a.astype(float),
        "Flow IAT Std": iat_std_a.astype(float),
        "Flow IAT Max": iat_max_a.astype(float),
        "Flow IAT Min": iat_min_a.astype(float),

        "Down/Up Ratio": down_up_a.astype(float),
        "Average Packet Size": avg_pkt_size_a.astype(float),

        "Label": np.array(["BEACON"] * n_beacon, dtype=object),
    })

    df = pd.concat([df_b, df_a], ignore_index=True)

    # Sort by (Host ID, Timestamp) so we can compute temporal/aggregation features
    df = df.sort_values(["Host ID", "Timestamp (s)"], kind="mergesort").reset_index(drop=True)

    # -------------------------
    # Temporal features (per host, derived from timestamps)
    # -------------------------
    # 1) Inter-flow gap for this host
    df["Inter-Flow Gap (s)"] = df.groupby("Host ID")["Timestamp (s)"].diff().fillna(0.0).clip(lower=0.0)

    # 2) Rolling window stats of inter-flow gap (mean/std/cv) for last k flows
    # Use a small flow-count window as a proxy; complements time window.
    k = 10
    g = df.groupby("Host ID")["Inter-Flow Gap (s)"]
    df["Gap Mean LastK (s)"] = g.rolling(window=k, min_periods=1).mean().reset_index(level=0, drop=True)
    df["Gap Std LastK (s)"] = g.rolling(window=k, min_periods=1).std(ddof=0).reset_index(level=0, drop=True).fillna(0.0)
    df["Gap CV LastK"] = safe_div(df["Gap Std LastK (s)"].to_numpy(), df["Gap Mean LastK (s)"].to_numpy() + 1e-9)

    # 3) Periodicity proximity score: how close is gap to known beacon periods?
    # This is intentionally a *feature* that makes beaconing easier to detect.
    # If you want a more "unsupervised" feel, you can remove this column later.
    candidate_periods = np.array([30.0, 60.0, 120.0, 300.0], dtype=float)
    gap = df["Inter-Flow Gap (s)"].to_numpy()
    # distance to nearest candidate period (normalized)
    dist = np.min(np.abs(gap[:, None] - candidate_periods[None, :]), axis=1)
    df["Periodicity Dist (s)"] = dist
    df["Periodicity Score"] = np.exp(-dist / 10.0)  # high when close to a canonical period

    # -------------------------
    # Host-based aggregation features (time-windowed)
    # -------------------------
    # We'll compute within a sliding time window (host_window_s):
    # - flow_count_window
    # - beacon_port_ratio_window (ratio of flows to 80/443/53/8080)
    # - mean_bytes_per_s_window
    # - mean_pkt_rate_window
    #
    # Efficient per-row time-window aggregation is complex; we do it per host with two pointers.

    flow_bytes_s = df["Flow Bytes/s"].to_numpy()
    flow_pkts_s = df["Flow Packets/s"].to_numpy()
    dport = df["Destination Port"].to_numpy()
    ts = df["Timestamp (s)"].to_numpy()
    host = df["Host ID"].to_numpy()

    is_beacon_like_port = np.isin(dport, np.array([80, 443, 53, 8080]))

    flow_count_w = np.zeros(len(df), dtype=float)
    port_ratio_w = np.zeros(len(df), dtype=float)
    mean_bytes_w = np.zeros(len(df), dtype=float)
    mean_pkts_w = np.zeros(len(df), dtype=float)

    # Iterate per host
    start = 0
    while start < len(df):
        h = host[start]
        end = start
        while end < len(df) and host[end] == h:
            end += 1

        # Two-pointer window for [i_start, i] where ts[i] - ts[i_start] <= host_window_s
        i_start = start
        # prefix sums for fast window means
        pref_ports = np.cumsum(is_beacon_like_port[start:end].astype(float))
        pref_bytes = np.cumsum(flow_bytes_s[start:end])
        pref_pkts = np.cumsum(flow_pkts_s[start:end])

        for i in range(start, end):
            while ts[i] - ts[i_start] > host_window_s:
                i_start += 1

            # window indices in local coords
            l0 = i_start - start
            l1 = i - start
            # inclusive window [l0..l1]
            cnt = (l1 - l0 + 1)
            flow_count_w[i] = float(cnt)

            ports_sum = pref_ports[l1] - (pref_ports[l0 - 1] if l0 > 0 else 0.0)
            bytes_sum = pref_bytes[l1] - (pref_bytes[l0 - 1] if l0 > 0 else 0.0)
            pkts_sum = pref_pkts[l1] - (pref_pkts[l0 - 1] if l0 > 0 else 0.0)

            port_ratio_w[i] = float(ports_sum / max(cnt, 1))
            mean_bytes_w[i] = float(bytes_sum / max(cnt, 1))
            mean_pkts_w[i] = float(pkts_sum / max(cnt, 1))

        start = end

    df["Host Flow Count (5m)"] = flow_count_w
    df["Host BeaconPort Ratio (5m)"] = port_ratio_w
    df["Host Mean Flow Bytes/s (5m)"] = mean_bytes_w
    df["Host Mean Flow Packets/s (5m)"] = mean_pkts_w

    # One more aggregation: how "steady" is the host traffic rate recently?
    # Use CV of Flow Bytes/s over last K flows.
    k2 = 20
    gb = df.groupby("Host ID")["Flow Bytes/s"]
    df["Host FlowBytes/s Mean LastK"] = gb.rolling(window=k2, min_periods=1).mean().reset_index(level=0, drop=True)
    df["Host FlowBytes/s Std LastK"] = gb.rolling(window=k2, min_periods=1).std(ddof=0).reset_index(level=0, drop=True).fillna(0.0)
    df["Host FlowBytes/s CV LastK"] = safe_div(
        df["Host FlowBytes/s Std LastK"].to_numpy(),
        df["Host FlowBytes/s Mean LastK"].to_numpy() + 1e-9,
    )

    # Finally, shuffle rows (optional) OR keep sorted (useful for sequence models).
    # Your current AE benchmark treats rows as i.i.d.; shuffling is fine and avoids ordering artifacts in splits.
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    # Optionally mimic CICIDS2017 leading spaces in column names
    if include_leading_spaces:
        df.columns = [(" " + c) if not c.startswith(" ") else c for c in df.columns]

    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="Output CSV path")
    ap.add_argument("--n", type=int, default=200000, help="Total number of flows")
    ap.add_argument("--beacon-frac", type=float, default=0.02, help="Fraction of flows that are beaconing anomalies")
    ap.add_argument("--n-hosts", type=int, default=500, help="Number of distinct hosts")
    ap.add_argument("--beacon-host-frac", type=float, default=0.10, help="Fraction of hosts that beacon")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--no-leading-spaces", action="store_true", help="Do not add leading spaces to headers")

    # Controls for difficulty
    ap.add_argument("--benign-web-heavy", type=float, default=0.75, help="Higher -> benign has more short/rapid flows")
    ap.add_argument("--beacon-period", type=float, default=60.0, help="Beacon period in seconds")
    ap.add_argument("--beacon-jitter", type=float, default=0.10, help="Relative jitter of beacon period (0.10=10%)")
    ap.add_argument("--host-window-s", type=float, default=300.0, help="Host aggregation window in seconds (default 300)")

    args = ap.parse_args()

    if not (0.0 < args.beacon_frac < 1.0):
        raise ValueError("--beacon-frac must be between 0 and 1")
    if not (0.0 < args.beacon_host_frac <= 1.0):
        raise ValueError("--beacon-host-frac must be in (0,1]")
    if args.n_hosts < 2:
        raise ValueError("--n-hosts must be >= 2")
    if args.beacon_period <= 1.0:
        raise ValueError("--beacon-period must be > 1s")
    if args.beacon_jitter < 0.0 or args.beacon_jitter > 1.0:
        raise ValueError("--beacon-jitter must be in [0,1]")

    df = generate_dataset(
        n=args.n,
        beacon_frac=args.beacon_frac,
        n_hosts=args.n_hosts,
        beacon_host_frac=args.beacon_host_frac,
        seed=args.seed,
        include_leading_spaces=not args.no_leading_spaces,
        benign_web_heavy=args.benign_web_heavy,
        beacon_period_s=args.beacon_period,
        beacon_jitter=args.beacon_jitter,
        host_window_s=args.host_window_s,
    )

    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df):,} flows to {args.out}")
    # Find the label column regardless of leading spaces
    label_col = [c for c in df.columns if c.strip().lower() == "label"][0]
    print("Label counts:")
    print(df[label_col].value_counts())


if __name__ == "__main__":
    main()