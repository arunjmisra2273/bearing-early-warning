#!/usr/bin/env python3
"""
Phase 3: Degradation Timeline Audit, Cross-Run Shift Comparison (Joint 44-D vs
Bearing-Agnostic 11-D), and Static ISO-Style RMS Alarm Baseline Audit.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"

PER_BEARING_FEATS = [
    "rms", "p2p", "kurtosis", "crest", "skew",
    "fft_low", "fft_mid", "fft_high",
    "bpfo_env", "bpfi_env", "bsf_env",
]
LOG_FEATS = {"rms", "p2p", "fft_low", "fft_mid", "fft_high", "bpfo_env", "bpfi_env", "bsf_env"}


def load_active(name: str) -> pd.DataFrame:
    df = pd.read_csv(PROC_DIR / f"{name}_features.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    rms_cols = [f"b{b}_rms" for b in range(1, 5)]
    active_mask = df[rms_cols].max(axis=1) >= 0.02
    n_dropped = int((~active_mask).sum())
    df = df.loc[active_mask].reset_index(drop=True)
    print(f"[{name}] Active rows: {len(df)} (dropped {n_dropped} rig-off rows) | End: {df['timestamp'].iloc[-1]}")
    return df


def print_window_progression(name: str, df: pd.DataFrame, target_b: int, n_bins: int = 12) -> None:
    print(f"\n=== {name} Progression (Target Bearing B{target_b}, {n_bins} equal-row segments) ===")
    print(f"{'Seg':>3} | {'Rows':>11} | {'Start Date':>16} | {'RMS med':>8} | {'RMS max':>8} | {'Kurt med':>8} | {'FFTHigh':>9} | {'BPFO_env':>9} | {'BPFI_env':>9}")
    edges = np.linspace(0, len(df), n_bins + 1, dtype=int)
    for i in range(n_bins):
        sub = df.iloc[edges[i]:edges[i + 1]]
        b = target_b
        print(
            f"{i+1:>3} | {edges[i]:>4}-{edges[i+1]-1:<5} | "
            f"{sub['timestamp'].iloc[0].strftime('%Y-%m-%d %H:%M')} | "
            f"{sub[f'b{b}_rms'].median():8.4f} | {sub[f'b{b}_rms'].max():8.4f} | "
            f"{sub[f'b{b}_kurtosis'].median():8.3f} | {sub[f'b{b}_fft_high'].median():9.6f} | "
            f"{sub[f'b{b}_bpfo_env'].median():9.6f} | {sub[f'b{b}_bpfi_env'].median():9.6f}"
        )


def transform_11(arr: np.ndarray) -> np.ndarray:
    """Apply log1p to positive scale/energy features for robust shift inspection."""
    out = arr.copy()
    for j, f in enumerate(PER_BEARING_FEATS):
        if f in LOG_FEATS:
            out[:, j] = np.log1p(np.maximum(out[:, j], 0.0) * 1e3)
    return out


def audit_cross_run_shift(df1x: pd.DataFrame, df1y: pd.DataFrame, df2: pd.DataFrame, df3: pd.DataFrame) -> None:
    print("\n=== Cross-Run Healthy Shift Audit: Set 2 First 24h vs Training Healthy Pool ===")
    print("Training healthy pool = Set 1 (X & Y, first 40% active rows) + Set 3 (first 30% active rows)")

    s1x_h = df1x.iloc[:int(len(df1x) * 0.40)]
    s1y_h = df1y.iloc[:int(len(df1y) * 0.40)]
    s3_h = df3.iloc[:int(len(df3) * 0.30)]
    s2_d1 = df2.iloc[:144]  # First 24h of locked Set 2 (healthy)

    feat_cols = [f"b{b}_{f}" for b in range(1, 5) for f in PER_BEARING_FEATS]

    # 1. Joint 44-D channel-specific robust z-scores on Set 2 Day 1
    train_44 = pd.concat([s1x_h[feat_cols], s1y_h[feat_cols], s3_h[feat_cols]], axis=0).to_numpy()
    test_44 = s2_d1[feat_cols].to_numpy()
    # Apply log transform per column
    for c_idx, col in enumerate(feat_cols):
        if any(col.endswith(f"_{lf}") for lf in LOG_FEATS):
            train_44[:, c_idx] = np.log1p(np.maximum(train_44[:, c_idx], 0.0) * 1e3)
            test_44[:, c_idx] = np.log1p(np.maximum(test_44[:, c_idx], 0.0) * 1e3)

    med_44 = np.median(train_44, axis=0)
    iqr_44 = np.percentile(train_44, 75, axis=0) - np.percentile(train_44, 25, axis=0)
    iqr_44 = np.maximum(iqr_44, 1e-6)
    z_44 = np.abs(test_44 - med_44) / (iqr_44 / 1.349)
    med_z_per_col = np.median(z_44, axis=0)
    top5_44 = np.argsort(med_z_per_col)[::-1][:8]
    print("\n[A] Joint 44-D Channel-Specific Robust |Z| on Healthy Set 2 (Day 1):")
    print(f"    Overall median |Z|: {np.median(z_44):.2f} | Max feature median |Z|: {np.max(med_z_per_col):.2f}")
    for idx in top5_44:
        print(f"    {feat_cols[idx]:15s}: median |Z| = {med_z_per_col[idx]:.2f}")

    # 2. Bearing-Agnostic Pooled 11-D robust z-scores on Set 2 Day 1
    def stack_bearings(df: pd.DataFrame) -> np.ndarray:
        blocks = []
        for b in range(1, 5):
            cols = [f"b{b}_{f}" for f in PER_BEARING_FEATS]
            blocks.append(transform_11(df[cols].to_numpy()))
        return np.vstack(blocks)

    train_11 = np.vstack([stack_bearings(s1x_h), stack_bearings(s1y_h), stack_bearings(s3_h)])
    med_11 = np.median(train_11, axis=0)
    iqr_11 = np.percentile(train_11, 75, axis=0) - np.percentile(train_11, 25, axis=0)
    iqr_11 = np.maximum(iqr_11, 1e-6)

    z_11_all = []
    per_b_max = {}
    for b in range(1, 5):
        cols = [f"b{b}_{f}" for f in PER_BEARING_FEATS]
        arr = transform_11(s2_d1[cols].to_numpy())
        zb = np.abs(arr - med_11) / (iqr_11 / 1.349)
        z_11_all.append(zb)
        med_zb = np.median(zb, axis=0)
        worst_j = int(np.argmax(med_zb))
        per_b_max[f"B{b}"] = (PER_BEARING_FEATS[worst_j], float(med_zb[worst_j]))

    z_11_concat = np.vstack(z_11_all)
    print("\n[B] Bearing-Agnostic Pooled 11-D Robust |Z| on Healthy Set 2 (Day 1):")
    print(f"    Overall median |Z|: {np.median(z_11_concat):.2f} | Worst feature per bearing:")
    for bk, (fname, val) in per_b_max.items():
        print(f"    {bk}: worst = {fname:10s} (median |Z| = {val:.2f})")


def audit_static_rms(name: str, df: pd.DataFrame, train_healthy_rms_med: float, train_healthy_rms_p95: float) -> None:
    print(f"\n=== Static ISO-Style RMS Alarm Audit on {name} (persistence = 3 consecutive steps / 30 min) ===")
    rms_cols = [f"b{b}_rms" for b in range(1, 5)]
    max_rms = df[rms_cols].max(axis=1).to_numpy()
    fail_ts = df["timestamp"].iloc[-1]

    for label, base_val in [("Pooled Healthy Median RMS", train_healthy_rms_med), ("Pooled Healthy P95 RMS", train_healthy_rms_p95)]:
        for mult in [2.0, 2.5, 3.0]:
            thresh = base_val * mult
            breach = (max_rms > thresh).astype(int)
            csum = np.concatenate(([0], np.cumsum(breach)))
            pers = np.zeros(len(breach), dtype=bool)
            pers[2:] = (csum[3:] - csum[:-3]) == 3
            if pers.any():
                first_idx = int(np.argmax(pers))
                trig_ts = df["timestamp"].iloc[first_idx]
                lead_h = (fail_ts - trig_ts).total_seconds() / 3600.0
                trig_b = int(np.argmax(df.loc[first_idx, rms_cols].to_numpy())) + 1
                print(
                    f"  {label} x {mult:.1f} ({thresh:.4f} g) -> Row {first_idx:4d} ({trig_ts}) | "
                    f"B{trig_b} | Lead: {lead_h:6.2f} h ({lead_h/24:.2f} d)"
                )
            else:
                print(f"  {label} x {mult:.1f} ({thresh:.4f} g) -> NEVER TRIGGERED")


def main() -> None:
    df1x = load_active("set1_x")
    df1y = load_active("set1_y")
    df2 = load_active("set2")
    df3 = load_active("set3")

    print_window_progression("set1_x", df1x, target_b=3, n_bins=10)
    print_window_progression("set1_x", df1x, target_b=4, n_bins=10)
    print_window_progression("set2", df2, target_b=1, n_bins=12)
    print_window_progression("set3", df3, target_b=3, n_bins=15)

    audit_cross_run_shift(df1x, df1y, df2, df3)

    # Compute pooled healthy RMS baseline strictly from Set 1 (first 40%) + Set 3 (first 30%)
    rms_cols = [f"b{b}_rms" for b in range(1, 5)]
    h_rms = np.concatenate([
        df1x.iloc[:int(len(df1x) * 0.40)][rms_cols].to_numpy().ravel(),
        df1y.iloc[:int(len(df1y) * 0.40)][rms_cols].to_numpy().ravel(),
        df3.iloc[:int(len(df3) * 0.30)][rms_cols].to_numpy().ravel(),
    ])
    med_rms = float(np.median(h_rms))
    p95_rms = float(np.percentile(h_rms, 95))
    print(f"\nPooled Training Healthy RMS: median={med_rms:.5f} g, p95={p95_rms:.5f} g, max={h_rms.max():.5f} g")
    audit_static_rms("set2 (LOCKED UNSEEN)", df2, med_rms, p95_rms)
    audit_static_rms("set3 (VALIDATION)", df3, med_rms, p95_rms)


if __name__ == "__main__":
    main()
