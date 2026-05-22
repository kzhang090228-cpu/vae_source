#!/usr/bin/env python3
"""
Generate artificial (but meaningful) flow-level network traffic in a CICFlowMeter-like CSV format,
with periodic "beaconing" mixed into normal traffic.

- Produces numeric columns similar to CICIDS2017 MachineLearningCSV.
- Includes a 'Label' column with 'BENIGN' and 'BEACON'.
- Designed to work with the AE/DAE/VAE benchmark script you used (it expects a Label column).

Example:
  python beacon.py --out beacon_synth.csv --n 500000 --beacon-frac 0.02
  python vae_cicids.py --csv beacon_synth.csv --model all

Notes:
- This is synthetic flow data (not packets). Values are sampled from distributions chosen to mimic
  common flow patterns and beaconing behavior (periodic, low-and-slow, consistent sizes).
"""

from __future__ import annotations

import argparse
import math
import numpy as np
import pandas as pd


# -----------------------------
# Utilities
# -----------------------------
def clipped_normal(rng: np.random.Generator, mean: float, std: float, size: int, low: float = 0.0) -> np.ndarray:
    x = rng.normal(mean, std, size=size)
    return np.clip(x, low, None)


def lognormal(rng: np.random.Generator, mean: float, sigma: float, size: int, low: float = 0.0) -> np.ndarray:
    # mean/sigma here are parameters of underlying normal
    x = rng.lognormal(mean, sigma, size=size)
    return np.clip(x, low, None)


def safe_div(n: np.ndarray, d: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    return n / (d + eps)


def iat_stats_from_duration_packets(rng: np.random.Generator, duration_us: np.ndarray, total_pkts: np.ndarray):
    """
    Generate IAT (inter-arrival time) summary stats in microseconds consistent with duration and packet count.
    """
    # If total packets <= 1, IAT stats are near duration.
    gaps = np.maximum(total_pkts - 1, 1)

    # Mean IAT approx duration / gaps with jitter
    base_mean = safe_div(duration_us, gaps)
    iat_mean = base_mean * rng.lognormal(mean=0.0, sigma=0.25, size=len(duration_us))

    # Std is fraction of mean
    iat_std = iat_mean * rng.uniform(0.05, 0.8, size=len(duration_us))

    # Min/Max around mean +/- multiples of std (clipped >= 0)
    iat_min = np.clip(iat_mean - rng.uniform(0.3, 1.2, size=len(duration_us)) * iat_std, 0, None)
    iat_max = iat_mean + rng.uniform(0.3, 2.5, size=len(duration_us)) * iat_std

    return iat_mean, iat_std, iat_max, iat_min


def pkt_len_stats(rng: np.random.Generator, mean: np.ndarray, std_frac_range=(0.05, 0.5)):
    """
    Generate packet length min/max/mean/std around a provided mean.
    """
    std = mean * rng.uniform(std_frac_range[0], std_frac_range[1], size=len(mean))
    pmin = np.clip(mean - rng.uniform(0.5, 1.5, size=len(mean)) * std, 0, None)
    pmax = mean + rng.uniform(0.5, 2.0, size=len(mean)) * std
    return pmax, pmin, mean, std


# -----------------------------
# Main synthetic generator
# -----------------------------
def generate_synthetic_flows(
    n: int,
    beacon_frac: float,
    seed: int = 7,
    include_leading_spaces: bool = True,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    n_beacon = int(round(n * beacon_frac))
    n_benign = n - n_beacon

    # -------------------------
    # BENIGN traffic
    # -------------------------
    # Destination Port: typical web + some random ephemeral
    common_ports = np.array([80, 443, 53, 123, 22, 25, 110, 143, 3389, 445, 139, 8080, 8443])
    dp_b = rng.choice(common_ports, size=n_benign, replace=True)
    # Add some ephemeral ports
    ep_mask = rng.random(n_benign) < 0.25
    dp_b[ep_mask] = rng.integers(1024, 65535, size=ep_mask.sum(), endpoint=False)

    # Flow Duration (microseconds): mixture for short/medium/long flows
    mix = rng.random(n_benign)
    dur_b = np.empty(n_benign)
    dur_b[mix < 0.60] = lognormal(rng, mean=11.0, sigma=0.6, size=(mix < 0.60).sum())   # ~ tens of ms
    dur_b[(mix >= 0.60) & (mix < 0.90)] = lognormal(rng, mean=13.0, sigma=0.7, size=((mix >= 0.60) & (mix < 0.90)).sum())  # ~ hundreds ms
    dur_b[mix >= 0.90] = lognormal(rng, mean=15.0, sigma=0.7, size=(mix >= 0.90).sum())  # seconds+
    dur_b = np.clip(dur_b, 1e3, 3e7)  # 1ms..30s in us

    # Packets: correlated with duration (roughly)
    fwd_pkts_b = np.clip((dur_b / 1e5) * rng.lognormal(0.0, 0.5, size=n_benign) + rng.integers(1, 6, size=n_benign), 1, None).astype(int)
    bwd_pkts_b = np.clip((fwd_pkts_b * rng.uniform(0.2, 1.1, size=n_benign)) + rng.integers(0, 3, size=n_benign), 0, None).astype(int)

    # Packet length means (bytes)
    fwd_pl_mean_b = clipped_normal(rng, mean=500, std=250, size=n_benign, low=40)
    bwd_pl_mean_b = clipped_normal(rng, mean=600, std=280, size=n_benign, low=40)

    fwd_pl_max_b, fwd_pl_min_b, fwd_pl_mean_b2, fwd_pl_std_b = pkt_len_stats(rng, fwd_pl_mean_b)
    bwd_pl_max_b, bwd_pl_min_b, bwd_pl_mean_b2, bwd_pl_std_b = pkt_len_stats(rng, bwd_pl_mean_b)

    tot_len_fwd_b = (fwd_pl_mean_b2 * fwd_pkts_b * rng.uniform(0.8, 1.2, size=n_benign)).astype(float)
    tot_len_bwd_b = (bwd_pl_mean_b2 * bwd_pkts_b * rng.uniform(0.8, 1.2, size=n_benign)).astype(float)

    # Flow rates
    dur_s_b = dur_b / 1e6
    flow_bytes_s_b = safe_div(tot_len_fwd_b + tot_len_bwd_b, dur_s_b)
    flow_pkts_s_b = safe_div(fwd_pkts_b + bwd_pkts_b, dur_s_b)

    # IAT stats
    iat_mean_b, iat_std_b, iat_max_b, iat_min_b = iat_stats_from_duration_packets(rng, dur_b, (fwd_pkts_b + bwd_pkts_b))

    # Add a couple more "CIC-like" derived columns that are often useful
    # Down/Up ratio and Avg packet size
    down_up_b = safe_div(tot_len_bwd_b, tot_len_fwd_b + 1e-9)
    avg_pkt_size_b = safe_div(tot_len_fwd_b + tot_len_bwd_b, fwd_pkts_b + bwd_pkts_b)

    # -------------------------
    # BEACON traffic
    # -------------------------
    # Beaconing: low-and-slow, periodic-ish, consistent sizes.
    # Often uses 80/443/DNS; we choose mostly 443/80 with some 53.
    beacon_ports = np.array([443, 80, 53, 8080])
    dp_a = rng.choice(beacon_ports, size=n_beacon, replace=True, p=[0.55, 0.30, 0.10, 0.05])

    # Duration: beacons are short connections but repeated; per-flow duration often small (e.g., 50ms–400ms)
    dur_a = lognormal(rng, mean=12.2, sigma=0.35, size=n_beacon)
    dur_a = np.clip(dur_a, 2e4, 8e5)  # 20ms..0.8s (us)

    # Packets: few packets, often asymmetric (client request, small server response)
    fwd_pkts_a = rng.integers(2, 8, size=n_beacon)
    bwd_pkts_a = np.clip(fwd_pkts_a - rng.integers(0, 3, size=n_beacon), 1, None)

    # Packet sizes: consistent, small-ish
    fwd_pl_mean_a = clipped_normal(rng, mean=180, std=35, size=n_beacon, low=60)
    bwd_pl_mean_a = clipped_normal(rng, mean=220, std=45, size=n_beacon, low=60)

    fwd_pl_max_a, fwd_pl_min_a, fwd_pl_mean_a2, fwd_pl_std_a = pkt_len_stats(rng, fwd_pl_mean_a, std_frac_range=(0.02, 0.15))
    bwd_pl_max_a, bwd_pl_min_a, bwd_pl_mean_a2, bwd_pl_std_a = pkt_len_stats(rng, bwd_pl_mean_a, std_frac_range=(0.02, 0.15))

    tot_len_fwd_a = (fwd_pl_mean_a2 * fwd_pkts_a * rng.uniform(0.95, 1.05, size=n_beacon)).astype(float)
    tot_len_bwd_a = (bwd_pl_mean_a2 * bwd_pkts_a * rng.uniform(0.95, 1.05, size=n_beacon)).astype(float)

    dur_s_a = dur_a / 1e6
    flow_bytes_s_a = safe_div(tot_len_fwd_a + tot_len_bwd_a, dur_s_a)
    flow_pkts_s_a = safe_div(fwd_pkts_a + bwd_pkts_a, dur_s_a)

    # IAT: within a flow, beacons are often regular (lower std fraction)
    iat_mean_a, iat_std_a, iat_max_a, iat_min_a = iat_stats_from_duration_packets(rng, dur_a, (fwd_pkts_a + bwd_pkts_a))
    iat_std_a *= rng.uniform(0.2, 0.6, size=n_beacon)  # tighten variability
    iat_min_a = np.clip(iat_mean_a - rng.uniform(0.1, 0.6, size=n_beacon) * iat_std_a, 0, None)
    iat_max_a = iat_mean_a + rng.uniform(0.1, 1.2, size=n_beacon) * iat_std_a

    down_up_a = safe_div(tot_len_bwd_a, tot_len_fwd_a + 1e-9)
    avg_pkt_size_a = safe_div(tot_len_fwd_a + tot_len_bwd_a, fwd_pkts_a + bwd_pkts_a)

    # Add a "beacon period" proxy feature: simulate the time since last similar beacon (seconds)
    # CICFlowMeter doesn't have this, but you can include it; your benchmark script will keep numeric columns.
    # To keep it closer to CICIDS2017, we name it like a duration feature.
    # Benign: irregular; Beacon: clustered around a period (e.g., 60s, 120s).
    benign_gap_s = lognormal(rng, mean=3.7, sigma=1.0, size=n_benign)  # wide: ~ 40s median-ish but very spread
    beacon_period_choices = np.array([30.0, 60.0, 120.0, 300.0])
    beacon_base = rng.choice(beacon_period_choices, size=n_beacon, p=[0.15, 0.55, 0.25, 0.05])
    beacon_gap_s = np.clip(beacon_base + rng.normal(0.0, 3.0, size=n_beacon), 1.0, None)  # tight around period

    # -------------------------
    # Combine
    # -------------------------
    df_b = pd.DataFrame({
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
        "Inter-Flow Gap (s)": benign_gap_s.astype(float),
        "Label": np.array(["BENIGN"] * n_benign, dtype=object),
    })

    df_a = pd.DataFrame({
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
        "Inter-Flow Gap (s)": beacon_gap_s.astype(float),
        "Label": np.array(["BEACON"] * n_beacon, dtype=object),
    })

    df = pd.concat([df_b, df_a], axis=0, ignore_index=True)

    # Shuffle rows
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    # Optional: mimic CICIDS2017 leading spaces in column headers
    if include_leading_spaces:
        # Add a single leading space to most columns (like CICIDS2017), keep Label with one leading space too
        df.columns = [(" " + c) if not c.startswith(" ") else c for c in df.columns]

    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="Output CSV path")
    ap.add_argument("--n", type=int, default=200000, help="Total number of flows")
    ap.add_argument("--beacon-frac", type=float, default=0.02, help="Fraction of flows that are beaconing anomalies")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--no-leading-spaces", action="store_true", help="Do not add leading spaces to headers")
    args = ap.parse_args()

    if not (0.0 < args.beacon_frac < 1.0):
        raise ValueError("--beacon-frac must be between 0 and 1")

    df = generate_synthetic_flows(
        n=args.n,
        beacon_frac=args.beacon_frac,
        seed=args.seed,
        include_leading_spaces=not args.no_leading_spaces,
    )

    # Save
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df):,} flows to {args.out}")
    print("Label counts:")
    print(df[[c for c in df.columns if c.strip().lower() == "label"][0]].value_counts())


if __name__ == "__main__":
    main()