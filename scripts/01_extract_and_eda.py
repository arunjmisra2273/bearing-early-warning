#!/usr/bin/env python3
"""
Phase 2: NASA IMS Bearings Raw-Signal Extraction & Exploratory Data Analysis.
Extracts 44 domain-first physical features (11 per bearing x 4 bearings) per 10-min
20 kHz snapshot (20,480 samples) using parallel workers, audits data integrity,
rig stoppages, cross-run mounting offsets, and saves EDA figures.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal, stats

# ---------------------------------------------------------------------------
# Constants (NASA IMS / Rexnord ZA-2115 @ 2000 RPM)
# ---------------------------------------------------------------------------
FS = 20000.0
N_SAMPLES = 20480
HANN_WIN = np.hanning(N_SAMPLES)
HANN_ENERGY = float(np.sum(HANN_WIN ** 2))
FREQS = np.fft.rfftfreq(N_SAMPLES, d=1.0 / FS)

# Bandpass 1-8 kHz for Hilbert envelope demodulation of bearing impact harmonics
BP_SOS = signal.butter(4, [1000.0, 8000.0], btype="bandpass", fs=FS, output="sos")

# Precomputed frequency masks
MASK_LOW = (FREQS >= 10.0) & (FREQS < 1000.0)
MASK_MID = (FREQS >= 1000.0) & (FREQS < 4000.0)
MASK_HIGH = (FREQS >= 4000.0) & (FREQS <= 9500.0)


def _harmonic_mask(f0: float, n_harmonics: int = 3, tol_hz: float = 4.0) -> np.ndarray:
    mask = np.zeros_like(FREQS, dtype=bool)
    for h in range(1, n_harmonics + 1):
        center = h * f0
        mask |= (FREQS >= center - tol_hz) & (FREQS <= center + tol_hz)
    return mask


# Rexnord ZA-2115 @ 2000 RPM (fr = 33.333 Hz, N=16, d=0.331", D=2.815", alpha=15.17 deg)
MASK_BPFO = _harmonic_mask(236.4, n_harmonics=3, tol_hz=4.0)
MASK_BPFI = _harmonic_mask(296.9, n_harmonics=3, tol_hz=4.0)
MASK_BSF = _harmonic_mask(139.9, n_harmonics=3, tol_hz=4.0)

PER_BEARING_FEATURES = [
    "rms",
    "p2p",
    "kurtosis",
    "crest",
    "skew",
    "fft_low",
    "fft_mid",
    "fft_high",
    "bpfo_env",
    "bpfi_env",
    "bsf_env",
]

ROOT = Path(__file__).resolve().parents[1]
RAW_BASE = ROOT / "data" / "raw" / "ims_unpacked" / "IMS"
OUT_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "reports" / "figures"


def parse_ims_timestamp(filename: str) -> str:
    dt = datetime.strptime(filename, "%Y.%m.%d.%H.%M.%S")
    return dt.strftime("%Y-%m-%d %H:%M:%S")


def extract_channel_features(x_raw: np.ndarray) -> Tuple[List[float], float]:
    dc_mean = float(np.mean(x_raw))
    x = x_raw - dc_mean
    rms = float(np.sqrt(np.mean(x * x)))

    if rms < 1e-12:
        return [0.0] * len(PER_BEARING_FEATURES), dc_mean

    p2p = float(np.max(x) - np.min(x))
    crest = float(np.max(np.abs(x)) / rms)
    kurt = float(stats.kurtosis(x, fisher=True, bias=False))
    skw = float(stats.skew(x, bias=False))

    # Hann-windowed one-sided Parseval PSD (units: g^2, sums to ~rms^2)
    X = np.fft.rfft(x * HANN_WIN)
    psd = (X.real ** 2 + X.imag ** 2) / (N_SAMPLES * HANN_ENERGY)
    psd[1:-1] *= 2.0

    fft_low = float(np.sum(psd[MASK_LOW]))
    fft_mid = float(np.sum(psd[MASK_MID]))
    fft_high = float(np.sum(psd[MASK_HIGH]))

    # Hilbert envelope spectrum on 1-8 kHz bandpass signal
    x_bp = signal.sosfiltfilt(BP_SOS, x)
    env = np.abs(signal.hilbert(x_bp))
    env = env - np.mean(env)
    E = np.fft.rfft(env * HANN_WIN)
    env_psd = (E.real ** 2 + E.imag ** 2) / (N_SAMPLES * HANN_ENERGY)
    env_psd[1:-1] *= 2.0

    bpfo_env = float(np.sum(env_psd[MASK_BPFO]))
    bpfi_env = float(np.sum(env_psd[MASK_BPFI]))
    bsf_env = float(np.sum(env_psd[MASK_BSF]))

    feats = [
        rms, p2p, kurt, crest, skw,
        fft_low, fft_mid, fft_high,
        bpfo_env, bpfi_env, bsf_env,
    ]
    return feats, dc_mean


def process_file(args: Tuple[str, int, List[int]]) -> Tuple[str, int, List[float], List[float]]:
    filepath, expected_cols, selected_cols = args
    p = Path(filepath)
    raw = np.fromfile(filepath, sep="\t", dtype=np.float64)
    if raw.size != N_SAMPLES * expected_cols:
        # Fallback if whitespace separator differs
        df_tmp = pd.read_csv(filepath, sep=r"\s+", header=None, dtype=np.float64)
        arr = df_tmp.to_numpy()
    else:
        arr = raw.reshape(N_SAMPLES, expected_cols)

    ts = parse_ims_timestamp(p.name)
    all_feats: List[float] = []
    dc_means: List[float] = []
    for col_idx in selected_cols:
        feats, dc = extract_channel_features(arr[:, col_idx])
        all_feats.extend(feats)
        dc_means.append(dc)
    return ts, arr.shape[0], all_feats, dc_means


def extract_dataset(
    name: str,
    folder: Path,
    expected_cols: int,
    selected_cols: List[int],
    workers: int,
) -> pd.DataFrame:
    files = sorted([f for f in folder.iterdir() if f.is_file()])
    t0 = time.perf_counter()
    tasks = [(str(f), expected_cols, selected_cols) for f in files]

    rows = []
    dc_rows = []
    bad_lengths = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for ts, n_rows, feats, dcs in ex.map(process_file, tasks, chunksize=32):
            if n_rows != N_SAMPLES:
                bad_lengths += 1
            rows.append([ts] + feats)
            dc_rows.append(dcs)

    feature_cols = [
        f"b{b}_{feat}"
        for b in range(1, 5)
        for feat in PER_BEARING_FEATURES
    ]
    df = pd.DataFrame(rows, columns=["timestamp"] + feature_cols)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    # Save DC means for EDA inspection (separate from active features)
    dc_arr = np.array(dc_rows)
    for b in range(4):
        df[f"_dc_b{b+1}"] = dc_arr[:, b]

    elapsed = time.perf_counter() - t0
    print(f"[{name}] Extracted {len(df)} snapshots x {len(feature_cols)} features in {elapsed:.1f}s (non-20480 files: {bad_lengths})")
    return df


def audit_dataset(name: str, df: pd.DataFrame) -> Dict:
    diffs_min = df["timestamp"].diff().dropna().dt.total_seconds() / 60.0
    n_gaps_gt_15m = int((diffs_min > 15.0).sum())
    max_gap_hrs = float(diffs_min.max() / 60.0) if len(diffs_min) else 0.0
    median_step_min = float(diffs_min.median()) if len(diffs_min) else 0.0
    span_days = float((df["timestamp"].iloc[-1] - df["timestamp"].iloc[0]).total_seconds() / 86400.0)

    # Check low-vibration / stopped-rig rows (all 4 bearings RMS < 0.02g)
    rms_cols = [f"b{b}_rms" for b in range(1, 5)]
    max_rms = df[rms_cols].max(axis=1)
    stopped_mask = max_rms < 0.02
    stopped_indices = df.index[stopped_mask].tolist()

    # Healthy baseline stats (first 24h = first 144 rows, excluding stopped rows)
    early = df.iloc[:144]
    early_active = early[~stopped_mask.iloc[:144]]
    early_rms_med = {c: round(float(early_active[c].median()), 5) for c in rms_cols}
    early_kurt_med = {f"b{b}_kurtosis": round(float(early_active[f"b{b}_kurtosis"].median()), 4) for b in range(1, 5)}
    dc_med = {f"b{b}": round(float(early_active[f"_dc_b{b}"].median()), 5) for b in range(1, 5)}

    # Peak values at end of run
    tail_peak_rms = {c: round(float(df[c].max()), 4) for c in rms_cols}
    tail_last5 = df[["timestamp"] + rms_cols].tail(5).copy()
    tail_last5["timestamp"] = tail_last5["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")

    # NaN / Inf check
    feat_cols = [c for c in df.columns if c != "timestamp" and not c.startswith("_dc_")]
    n_nan = int(df[feat_cols].isna().sum().sum())
    n_inf = int(np.isinf(df[feat_cols].to_numpy()).sum())

    summary = {
        "name": name,
        "rows": int(len(df)),
        "start": df["timestamp"].iloc[0].strftime("%Y-%m-%d %H:%M:%S"),
        "end": df["timestamp"].iloc[-1].strftime("%Y-%m-%d %H:%M:%S"),
        "span_days": round(span_days, 2),
        "median_step_min": round(median_step_min, 2),
        "gaps_gt_15m": n_gaps_gt_15m,
        "max_gap_hours": round(max_gap_hrs, 2),
        "nan_count": n_nan,
        "inf_count": n_inf,
        "stopped_rig_rows_count": len(stopped_indices),
        "stopped_rig_indices_sample": stopped_indices[:10] + (stopped_indices[-5:] if len(stopped_indices) > 10 else []),
        "early_24h_median_rms": early_rms_med,
        "early_24h_median_kurtosis": early_kurt_med,
        "early_24h_median_dc_offset": dc_med,
        "overall_max_rms": tail_peak_rms,
    }

    print(f"\n--- EDA Audit: {name} ---")
    print(f"  Rows: {summary['rows']} | Span: {summary['start']} -> {summary['end']} ({summary['span_days']} days)")
    print(f"  Cadence median: {summary['median_step_min']} min | Gaps >15m: {summary['gaps_gt_15m']} (max gap: {summary['max_gap_hours']} h)")
    print(f"  NaNs: {n_nan} | Infs: {n_inf} | Stopped-rig rows (max RMS < 0.02g): {len(stopped_indices)} -> {summary['stopped_rig_indices_sample']}")
    print(f"  First-24h median AC RMS (g):   {early_rms_med}")
    print(f"  First-24h median Kurtosis:     {early_kurt_med}")
    print(f"  First-24h median DC bias (g):  {dc_med}")
    print(f"  Overall peak AC RMS (g):       {tail_peak_rms}")
    print("  Last 5 rows (timestamp + AC RMS):")
    for _, r in tail_last5.iterrows():
        print(f"    {r['timestamp']} | B1={r['b1_rms']:.4f} B2={r['b2_rms']:.4f} B3={r['b3_rms']:.4f} B4={r['b4_rms']:.4f}")

    # List largest timestamp gaps if any
    if n_gaps_gt_15m > 0:
        gap_idx = diffs_min[diffs_min > 60.0].sort_values(ascending=False).head(5)
        if len(gap_idx) > 0:
            print("  Major gaps (>1 hour):")
            for idx, mins in gap_idx.items():
                t_prev = df["timestamp"].iloc[idx - 1].strftime("%Y-%m-%d %H:%M")
                t_curr = df["timestamp"].iloc[idx].strftime("%Y-%m-%d %H:%M")
                print(f"    row {idx-1}->{idx}: {t_prev} -> {t_curr} ({mins/60.0:.1f} h)")

    return summary


def make_eda_figures(dfs: Dict[str, pd.DataFrame]) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "font.size": 10,
    })

    # Figure 1: Full AC RMS timelines across Set 1 (X), Set 2, Set 3
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=False)
    specs = [
        ("set1_x", "Set 1 (X-axis) — B3 Inner Race & B4 Roller Element Failure (2,156 snapshots)"),
        ("set2", "Set 2 (Locked Unseen Test) — B1 Outer Race Failure (984 snapshots, 6.8 days)"),
        ("set3", "Set 3 — B3 Outer Race Failure (6,324 snapshots, 44.7 days)"),
    ]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    for ax, (key, title) in zip(axes, specs):
        df = dfs[key]
        for b in range(1, 5):
            ax.plot(df["timestamp"], df[f"b{b}_rms"], label=f"Bearing {b}", lw=1.1, color=colors[b - 1], alpha=0.9)
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel("AC RMS (g)")
        ax.legend(loc="upper left", ncol=4, frameon=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_01_rms_timelines.png", dpi=150)
    plt.close(fig)

    # Figure 2: Cross-run healthy baseline comparison (First 24h active snapshots)
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.2))
    compare_feats = [
        ("rms", "AC RMS (g)"),
        ("kurtosis", "Excess Kurtosis"),
        ("fft_high", "FFT High Band 4-9.5 kHz (g²)"),
        ("bpfo_env", "BPFO Envelope Energy (g²)"),
    ]
    run_labels = ["Set1-X", "Set1-Y", "Set2", "Set3"]
    run_keys = ["set1_x", "set1_y", "set2", "set3"]

    for ax, (feat, ylabel) in zip(axes, compare_feats):
        data_boxes = []
        for rk in run_keys:
            df = dfs[rk].iloc[:144]
            vals = np.concatenate([df[f"b{b}_{feat}"].to_numpy() for b in range(1, 5)])
            data_boxes.append(vals)
        ax.boxplot(data_boxes, tick_labels=run_labels, showfliers=False)
        ax.set_title(ylabel, fontweight="bold")
        ax.tick_params(axis="x", rotation=15)
    fig.suptitle("Cross-Run Healthy Baseline Distribution (First 24h Pooled Across B1–B4)", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_02_cross_run_baselines.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Figure 3: Set 2 Bearing 1 Early-Warning Physical Precursors (RMS vs Kurtosis vs FFT High vs BPFO Envelope)
    df2 = dfs["set2"]
    # Filter out dead/stopped rows at the very end for clean visual scale
    active2 = df2[df2[[f"b{b}_rms" for b in range(1, 5)]].max(axis=1) >= 0.02].copy()
    fig, axes = plt.subplots(4, 1, figsize=(13, 10), sharex=True)
    panels = [
        ("b1_rms", "Bearing 1 AC RMS (g)", "#1f77b4"),
        ("b1_kurtosis", "Bearing 1 Excess Kurtosis (impulsiveness)", "#ff7f0e"),
        ("b1_fft_high", "Bearing 1 High-Freq FFT Energy 4–9.5 kHz (g²)", "#2ca02c"),
        ("b1_bpfo_env", "Bearing 1 BPFO Envelope Energy 236.4 Hz 1x–3x (g²)", "#d62728"),
    ]
    b1_base_rms = float(active2["b1_rms"].iloc[:144].median())
    for ax, (col, label, color) in zip(axes, panels):
        ax.plot(active2["timestamp"], active2[col], color=color, lw=1.2)
        if col == "b1_rms":
            ax.axhline(b1_base_rms * 3.0, color="black", ls="--", lw=1.1, label=f"3x Baseline RMS ({b1_base_rms*3:.3f} g)")
            ax.legend(loc="upper left")
        ax.set_ylabel(label, fontsize=9)
    axes[0].set_title("Set 2 (Bearing 1 Outer Race Failure) — Early Physical Precursors vs. Static 3x RMS", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_03_set2_early_physics.png", dpi=150)
    plt.close(fig)
    print(f"\nSaved 3 EDA figures to {FIG_DIR}/")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    workers = max(1, min(os.cpu_count() or 4, 8))
    print(f"Using {workers} parallel worker processes...")

    configs = [
        ("set1_x", RAW_BASE / "1st_test" / "1st_test", 8, [0, 2, 4, 6]),
        ("set1_y", RAW_BASE / "1st_test" / "1st_test", 8, [1, 3, 5, 7]),
        ("set2", RAW_BASE / "2nd_test" / "2nd_test", 4, [0, 1, 2, 3]),
        ("set3", RAW_BASE / "3rd_test" / "4th_test" / "txt", 4, [0, 1, 2, 3]),
    ]

    dfs: Dict[str, pd.DataFrame] = {}
    eda_summary = {}

    for name, folder, expected_cols, sel_cols in configs:
        df = extract_dataset(name, folder, expected_cols, sel_cols, workers=workers)
        eda_summary[name] = audit_dataset(name, df)
        dfs[name] = df

        # Save clean feature CSV (drop diagnostic _dc_* columns from processed feature files)
        clean_cols = [c for c in df.columns if not c.startswith("_dc_")]
        df_out = df[clean_cols].copy()
        df_out["timestamp"] = df_out["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
        out_path = OUT_DIR / f"{name}_features.csv"
        df_out.to_csv(out_path, index=False, float_format="%.6g")
        print(f"  Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")

    with open(OUT_DIR / "eda_summary.json", "w") as f:
        json.dump(eda_summary, f, indent=2)

    make_eda_figures(dfs)
    print("\nPhase 2 complete.")


if __name__ == "__main__":
    main()
