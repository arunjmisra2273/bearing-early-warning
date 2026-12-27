#!/usr/bin/env python3
"""
Phase 5: Exhaustive Evaluation, Sensitivity Sweeps & 6 Publication-Grade Charts
for all 4 Candidate Models on the NASA IMS Bearings Benchmark.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
ART_DIR = ROOT / "artifacts"
FIG_DIR = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

PER_BEARING_FEATS = [
    "rms", "p2p", "kurtosis", "crest", "skew",
    "fft_low", "fft_mid", "fft_high",
    "bpfo_env", "bpfi_env", "bsf_env",
]
ACTIVE_FEATURES = [f"b{b}_{f}" for b in range(1, 5) for f in PER_BEARING_FEATS]
MODEL_ORDER = ["mahalanobis", "cnn1d_ae", "pca", "mlp_ae"]
MODEL_COLORS = {
    "mahalanobis": "#1b7837",
    "cnn1d_ae": "#2166ac",
    "pca": "#e08214",
    "mlp_ae": "#b2182b",
}
MODEL_SHORT = {
    "mahalanobis": "Ledoit-Wolf Mahalanobis (JSON)",
    "cnn1d_ae": "Causal 1D-CNN AE (ONNX)",
    "pca": "PCA Reconstruction (JSON)",
    "mlp_ae": "MLP Autoencoder (ONNX)",
}


def _apply_persistence(breach_mask: np.ndarray, persistence_steps: int) -> np.ndarray:
    b = np.asarray(breach_mask, dtype=np.int32)
    n = len(b)
    if persistence_steps <= 1:
        return b.astype(bool)
    out = np.zeros(n, dtype=bool)
    if n < persistence_steps:
        return out
    csum = np.concatenate(([0], np.cumsum(b)))
    out[persistence_steps - 1 :] = (
        csum[persistence_steps:] - csum[:-persistence_steps]
    ) == persistence_steps
    return out


def group_episodes(timestamps: pd.Series, alert_mask: np.ndarray, cooldown_hours: float = 6.0) -> List[Dict]:
    idx = np.flatnonzero(alert_mask)
    if len(idx) == 0:
        return []
    episodes = []
    s = e = int(idx[0])
    for cur in idx[1:]:
        cur = int(cur)
        if (timestamps.iloc[cur] - timestamps.iloc[e]).total_seconds() / 3600.0 > cooldown_hours:
            episodes.append({"start_idx": s, "end_idx": e})
            s = e = cur
        else:
            e = cur
    episodes.append({"start_idx": s, "end_idx": e})
    return episodes


def load_active(name: str) -> pd.DataFrame:
    df = pd.read_csv(PROC_DIR / f"{name}_features.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    rms_cols = [f"b{b}_rms" for b in range(1, 5)]
    return df.loc[df[rms_cols].max(axis=1) >= 0.02].reset_index(drop=True)


def run_sensitivity_sweep(
    df_s2: pd.DataFrame,
    df_hc: pd.DataFrame,
    eval_npz: Dict[str, Dict[str, np.ndarray]],
) -> pd.DataFrame:
    rows = []
    fail_ts = df_s2["timestamp"].iloc[-1]
    early_cut = df_s2["timestamp"].iloc[0] + pd.Timedelta(hours=48)
    hc_weeks = (df_hc["timestamp"].iloc[-1] - df_hc["timestamp"].iloc[0]).total_seconds() / (86400.0 * 7.0)

    thresholds = [50.0, 55.0, 60.0, 65.0, 70.0, 75.0, 80.0]
    persistences = [1, 2, 3, 6]

    for mkey in MODEL_ORDER:
        h_s2 = eval_npz[mkey]["s2_health"]
        h_hc = eval_npz[mkey]["hc_health"]
        for p in persistences:
            for th in thresholds:
                a_s2 = _apply_persistence(h_s2 < th, p)
                eps_s2 = group_episodes(df_s2["timestamp"], a_s2, 6.0)
                early_fa = int(np.sum(a_s2[df_s2["timestamp"] < early_cut]))
                if eps_s2:
                    lead_h = (fail_ts - df_s2["timestamp"].iloc[eps_s2[0]["start_idx"]]).total_seconds() / 3600.0
                else:
                    lead_h = 0.0

                a_hc = _apply_persistence(h_hc < th, p)
                eps_hc = group_episodes(df_hc["timestamp"], a_hc, 6.0)
                fa_wk = len(eps_hc) / hc_weeks

                rows.append({
                    "model": mkey,
                    "persistence_steps": p,
                    "persistence_min": p * 10,
                    "alert_threshold": th,
                    "set2_lead_hours": round(lead_h, 2),
                    "set2_episodes": len(eps_s2),
                    "set2_early48h_alerts": early_fa,
                    "hc_episodes": len(eps_hc),
                    "hc_fa_per_week": round(fa_wk, 3),
                })
    return pd.DataFrame(rows)


def main() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.28,
        "font.size": 10,
    })

    with open(ART_DIR / "benchmark_summary.json") as f:
        bench = json.load(f)

    df_s2 = load_active("set2")
    df_s3 = load_active("set3")
    df_hc = df_s3.iloc[4241:5681].reset_index(drop=True)

    eval_npz = {}
    for mkey in MODEL_ORDER:
        d = np.load(ART_DIR / f"eval_outputs_{mkey}.npz")
        eval_npz[mkey] = {k: d[k] for k in d.files}

    # ------------------------------------------------------------------
    # 1. Print Exact Episode Timelines on Locked Unseen Set 2
    # ------------------------------------------------------------------
    print("=== Exact Alert Episodes on Locked Unseen Set 2 (Default: Threshold=65, Persistence=3 / 30m, Cooldown=6h) ===")
    for mkey in MODEL_ORDER:
        eps = bench["models"][mkey]["unseen_set2"]["episodes"]
        print(f"\n[{mkey.upper()}] {len(eps)} episode(s):")
        for idx, ep in enumerate(eps, 1):
            print(f"  Ep #{idx}: {ep['start_ts']} -> {ep['end_ts']} ({ep['alert_steps']} alert steps / {ep['alert_steps']*10} min)")

    # ------------------------------------------------------------------
    # 2. Sensitivity Sweep Table (Persistence = 3 steps across Thresholds)
    # ------------------------------------------------------------------
    sens_df = run_sensitivity_sweep(df_s2, df_hc, eval_npz)
    sens_df.to_csv(ART_DIR / "sensitivity_sweep.csv", index=False)

    print("\n=== Threshold Sensitivity Sweep (Persistence = 3 steps / 30 min) ===")
    sub = sens_df[sens_df["persistence_steps"] == 3]
    print(f"{'Model':13s} | {'Thresh':>6} | {'Set2 Lead(h)':>12} | {'Set2 Eps':>8} | {'Early48h':>8} | {'HC FA/wk':>8}")
    for _, r in sub.iterrows():
        print(
            f"{r['model']:13s} | {r['alert_threshold']:6.1f} | {r['set2_lead_hours']:12.2f} | "
            f"{int(r['set2_episodes']):8d} | {int(r['set2_early48h_alerts']):8d} | {r['hc_fa_per_week']:8.3f}"
        )

    # ------------------------------------------------------------------
    # Figure 1: 4-Model Health Index Comparison on Locked Unseen Set 2
    # ------------------------------------------------------------------
    static_ts = pd.to_datetime(bench["static_rms_results"]["unseen_set2"]["timestamp"])
    fail_ts = pd.to_datetime(bench["models"]["mahalanobis"]["unseen_set2"]["failure_timestamp"])

    fig, axes = plt.subplots(4, 1, figsize=(13.5, 11.5), sharex=True)
    for ax, mkey in zip(axes, MODEL_ORDER):
        h = eval_npz[mkey]["s2_health"]
        mres = bench["models"][mkey]["unseen_set2"]
        ax.axhspan(80, 102, color="#e6f4ea", alpha=0.55)
        ax.axhspan(65, 80, color="#fef7e0", alpha=0.55)
        ax.axhspan(0, 65, color="#fce8e6", alpha=0.55)
        ax.axhline(65.0, color="#c5221f", ls="--", lw=1.0, alpha=0.8)
        ax.plot(df_s2["timestamp"], h, color=MODEL_COLORS[mkey], lw=1.6, label=MODEL_SHORT[mkey])

        ai_ts = pd.to_datetime(mres["ai_alert_timestamp"]) if mres["ai_alert_timestamp"] else None
        if ai_ts is not None:
            ax.axvline(ai_ts, color=MODEL_COLORS[mkey], ls="-.", lw=1.5,
                       label=f"AI Alert ({mres['ai_lead_time_hours']:.1f} h lead)")
        ax.axvline(static_ts, color="#555555", ls=":", lw=1.5, label="Static 3x RMS (2.5 h lead)")
        ax.axvline(fail_ts, color="#000000", ls="-", lw=1.6, label="Confirmed B1 Failure")

        status = "DISQUALIFIED (Day-0 False Alarm on B3)" if mkey == "mlp_ae" else f"Lead: {mres['ai_lead_time_hours']:.2f} h | B1 Share: {mres['ep1_target_bearing_share_pct']:.1f}% | Mono: {mres['monotonicity_tail_spearman']:.3f}"
        ax.set_title(f"{MODEL_SHORT[mkey]} — {status}", fontweight="bold", fontsize=10.5)
        ax.set_ylabel("Health (0–100)")
        ax.set_ylim(-2, 103)
        ax.legend(loc="lower left", ncol=4, fontsize=8.5, frameon=True)

    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d\n%H:%M"))
    fig.suptitle("Locked Unseen Set 2 (Bearing 1 Outer-Race Failure) — 4-Model Health Index Comparison", fontweight="bold", fontsize=12.5, y=0.995)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eval_01_set2_health_comparison.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Locked Unseen 10-Day Healthy Control (Zero False Alarms)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(13, 4.6))
    ax.axhspan(80, 102, color="#e6f4ea", alpha=0.45)
    ax.axhspan(65, 80, color="#fef7e0", alpha=0.45)
    ax.axhspan(0, 65, color="#fce8e6", alpha=0.45)
    ax.axhline(65.0, color="#c5221f", ls="--", lw=1.2, label="Alert Threshold (65.0)")
    for mkey in MODEL_ORDER:
        h_hc = eval_npz[mkey]["hc_health"]
        min_h = bench["models"][mkey]["unseen_healthy_control_10d"]["min_health"]
        ax.plot(df_hc["timestamp"], h_hc, color=MODEL_COLORS[mkey], lw=1.35, alpha=0.9,
                label=f"{MODEL_SHORT[mkey]} (0 alerts | Min H={min_h:.1f})")
    ax.set_ylim(55, 102)
    ax.set_ylabel("Calibrated Health Index (0–100)")
    ax.set_title("Locked Unseen 10-Day Healthy Control (Set 3 Rows 4241–5680, 1,440 Snapshots) — 0.0 False Alarms / Week Across All Models", fontweight="bold")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.legend(loc="lower left", ncol=2, fontsize=9, frameon=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eval_02_healthy_control_10d.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3: Root-Cause Attribution Accuracy at Episode #1 (Locked Set 2)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"width_ratios": [1.1, 1.3]})
    b_colors = ["#1b7837", "#762a83", "#d95f02", "#7570b3"]
    x = np.arange(len(MODEL_ORDER))
    bottom = np.zeros(len(MODEL_ORDER))
    for b_idx, b_name in enumerate(["B1", "B2", "B3", "B4"]):
        vals = [bench["models"][m]["unseen_set2"]["ep1_bearing_shares_pct"][b_name] for m in MODEL_ORDER]
        ax1.bar(x, vals, bottom=bottom, label=f"{b_name}" + (" (TRUE FAULT)" if b_name == "B1" else ""),
                color=b_colors[b_idx], alpha=0.9, edgecolor="white")
        for xi, v, bt in zip(x, vals, bottom):
            if v >= 9.0:
                ax1.text(xi, bt + v / 2, f"{v:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9)
        bottom += np.array(vals)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Mahalanobis\n(JSON)", "1D-CNN AE\n(ONNX)", "PCA\n(JSON)", "MLP AE\n(ONNX)"])
    ax1.set_ylabel("Attribution Share at Episode #1 (%)")
    ax1.set_title("Per-Bearing Root-Cause Share at Alert Onset", fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.5)
    ax1.set_ylim(0, 108)

    # Right panel: Champion Top-5 features at Episode #1
    ep1_idx = bench["models"]["mahalanobis"]["unseen_set2"]["episodes"][0]["start_idx"]
    e_vec = eval_npz["mahalanobis"]["s2_err44"][ep1_idx]
    shares = 100.0 * e_vec / (np.sum(e_vec) + 1e-12)
    top6 = np.argsort(shares)[::-1][:6]
    fnames = [ACTIVE_FEATURES[i] for i in top6][::-1]
    fvals = [shares[i] for i in top6][::-1]
    bar_cols = ["#1b7837" if f.startswith("b1_") else "#999999" for f in fnames]
    bars = ax2.barh(fnames, fvals, color=bar_cols, alpha=0.9)
    for bar, v in zip(bars, fvals):
        ax2.text(v + 0.6, bar.get_y() + bar.get_height() / 2, f"{v:.2f}%", va="center", fontsize=9, fontweight="bold")
    ax2.set_xlim(0, max(fvals) * 1.22)
    ax2.set_xlabel("Attribution Share (%)")
    ax2.set_title("Champion (Mahalanobis ZCA) — Top-6 Driving Features at Ep #1", fontweight="bold")
    fig.suptitle("Explainable Root-Cause Attribution at Episode #1 Onset (Locked Unseen Set 2 — B1 Outer Race)", fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eval_03_attribution_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 4: Champion Style-A Showroom Preview (Mahalanobis ZCA on Set 2)
    # ------------------------------------------------------------------
    h_champ = eval_npz["mahalanobis"]["s2_health"]
    err_champ = eval_npz["mahalanobis"]["s2_err44"]
    ai_ts = pd.to_datetime(bench["models"]["mahalanobis"]["unseen_set2"]["ai_alert_timestamp"])
    static_thresh = bench["static_rms_baseline"]["static_rms_threshold_g"]

    fig, axes = plt.subplots(3, 1, figsize=(13.5, 10.2), sharex=True, gridspec_kw={"height_ratios": [1.3, 1.1, 0.9]})
    # Subplot 1: Health Index
    ax = axes[0]
    ax.axhspan(80, 102, color="#e6f4ea", alpha=0.6)
    ax.axhspan(65, 80, color="#fef7e0", alpha=0.6)
    ax.axhspan(0, 65, color="#fce8e6", alpha=0.6)
    ax.axhline(65.0, color="#c5221f", ls="--", lw=1.1, label="Alert Threshold (65.0)")
    ax.plot(df_s2["timestamp"], h_champ, color="#1b7837", lw=2.0, label="Asset Health Index (Mahalanobis ZCA)")
    ax.axvline(ai_ts, color="#1b7837", ls="-.", lw=1.6, label="AI Persistent Alert (46.2 h / 1.92 d lead)")
    ax.axvline(static_ts, color="#555555", ls=":", lw=1.6, label=f"Static 3x RMS Alarm (2.5 h lead)")
    ax.axvline(fail_ts, color="#000000", ls="-", lw=1.8, label="Confirmed Bearing 1 Failure")
    ax.annotate("Initial spall\nonset (Ep #1)", xy=(ai_ts, 65), xytext=(ai_ts - pd.Timedelta(hours=26), 42),
                arrowprops=dict(arrowstyle="->", color="#1b7837", lw=1.2), fontsize=9, fontweight="bold", color="#1b7837")
    ax.annotate("Spall-edge\nsmoothing dip", xy=(pd.to_datetime("2004-02-17 17:00"), 84),
                xytext=(pd.to_datetime("2004-02-16 14:00"), 18),
                arrowprops=dict(arrowstyle="->", color="#555555", lw=1.1), fontsize=8.5, color="#444444")
    ax.set_ylabel("Health Index (0–100)")
    ax.set_ylim(-2, 103)
    ax.legend(loc="lower left", ncol=3, fontsize=8.5, frameon=True)
    ax.set_title("Sub-Pack 1B Style-A Showroom Replay — Champion Model (Ledoit-Wolf Mahalanobis ZCA) on Locked Set 2", fontweight="bold")

    # Subplot 2: Physical Sensor Overlay (B1 RMS + B1 Kurtosis)
    ax2 = axes[1]
    l1 = ax2.plot(df_s2["timestamp"], df_s2["b1_rms"], color="#1f77b4", lw=1.4, label="Bearing 1 AC RMS (g)")
    l2 = ax2.axhline(static_thresh, color="#555555", ls=":", lw=1.4, label=f"Static 3x RMS Limit ({static_thresh:.3f} g)")
    ax2.set_ylabel("Bearing 1 AC RMS (g)", color="#1f77b4")
    ax2_r = ax2.twinx()
    l3 = ax2_r.plot(df_s2["timestamp"], df_s2["b1_kurtosis"], color="#d95f02", lw=1.2, alpha=0.85, label="Bearing 1 Kurtosis")
    ax2_r.set_ylabel("Excess Kurtosis", color="#d95f02")
    ax2_r.grid(False)
    lines = l1 + [l2] + l3
    ax2.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=8.5, frameon=True)
    ax2.axvline(ai_ts, color="#1b7837", ls="-.", lw=1.3, alpha=0.7)
    ax2.axvline(static_ts, color="#555555", ls=":", lw=1.3, alpha=0.7)
    ax2.axvline(fail_ts, color="#000000", ls="-", lw=1.4, alpha=0.7)

    # Subplot 3: Continuous Per-Bearing Attribution Share (%)
    ax3 = axes[2]
    b_tot = np.column_stack([err_champ[:, b*11:(b+1)*11].sum(axis=1) for b in range(4)])
    b_pct = 100.0 * b_tot / (b_tot.sum(axis=1, keepdims=True) + 1e-12)
    # Smooth lightly with 6-step trailing rolling mean purely for clean stacked visualization
    b_pct_s = pd.DataFrame(b_pct).rolling(6, min_periods=1).mean().to_numpy()
    ax3.stackplot(df_s2["timestamp"], b_pct_s.T, labels=["B1 (Faulty)", "B2", "B3", "B4"],
                  colors=["#1b7837", "#a6cee3", "#fdbf6f", "#cab2d6"], alpha=0.88)
    ax3.axvline(ai_ts, color="#000000", ls="-.", lw=1.3)
    ax3.set_ylabel("Bearing Share (%)")
    ax3.set_ylim(0, 100)
    ax3.legend(loc="upper left", ncol=4, fontsize=8.5, frameon=True)
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%b %d\n%H:%M"))
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eval_04_champion_dashboard.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 5: Sensitivity Sweep (Threshold vs Lead Time & Healthy FA/wk)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6))
    sub3 = sens_df[sens_df["persistence_steps"] == 3]
    for mkey in ["mahalanobis", "cnn1d_ae", "pca"]:
        d = sub3[sub3["model"] == mkey]
        ax1.plot(d["alert_threshold"], d["set2_lead_hours"], marker="o", lw=1.8,
                 color=MODEL_COLORS[mkey], label=MODEL_SHORT[mkey])
        ax2.plot(d["alert_threshold"], d["hc_fa_per_week"], marker="s", lw=1.8,
                 color=MODEL_COLORS[mkey], label=MODEL_SHORT[mkey])
    ax1.axvline(65.0, color="#c5221f", ls="--", lw=1.1, label="Default Threshold (65)")
    ax1.axhline(bench["static_rms_results"]["unseen_set2"]["lead_time_hours"], color="#555555", ls=":", lw=1.3, label="Static 3x RMS (2.5 h)")
    ax1.set_xlabel("Alert Threshold (Health Index)")
    ax1.set_ylabel("Set 2 Advance Lead Time (Hours)")
    ax1.set_title("Lead Time Stability Across Alert Thresholds (P=3 / 30 min)", fontweight="bold")
    ax1.legend(fontsize=8.5)

    ax2.axvline(65.0, color="#c5221f", ls="--", lw=1.1, label="Default Threshold (65)")
    ax2.set_xlabel("Alert Threshold (Health Index)")
    ax2.set_ylabel("Healthy Control False Alarms / Week")
    ax2.set_title("False-Alarm Rate on 10-Day Healthy Control (P=3 / 30 min)", fontweight="bold")
    ax2.set_ylim(-0.05, max(1.0, sub3["hc_fa_per_week"].max() + 0.2))
    ax2.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eval_05_threshold_sensitivity.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 6: Multi-Run Lead-Time Generalization (Set 2, Set 3, Set 1)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    runs = ["Locked Unseen Set 2\n(B1 Outer Race)", "Val Set 3 Failure\n(B3 Outer Race)", "Val Set 1 Failure\n(B3 Inner / B4 Roller)"]
    x = np.arange(len(runs))
    w = 0.20

    static_vals = [
        bench["static_rms_results"]["unseen_set2"]["lead_time_hours"],
        bench["static_rms_results"]["val_set3_fail"]["lead_time_hours"],
        bench["static_rms_results"]["val_set1x_fail"]["lead_time_hours"],
    ]
    mah_vals = [
        bench["models"]["mahalanobis"]["unseen_set2"]["ai_lead_time_hours"],
        bench["models"]["mahalanobis"]["val_set3_fail"]["ai_lead_time_hours"],
        bench["models"]["mahalanobis"]["val_set1x_fail"]["ai_lead_time_hours"],
    ]
    cnn_vals = [
        bench["models"]["cnn1d_ae"]["unseen_set2"]["ai_lead_time_hours"],
        bench["models"]["cnn1d_ae"]["val_set3_fail"]["ai_lead_time_hours"],
        bench["models"]["cnn1d_ae"]["val_set1x_fail"]["ai_lead_time_hours"],
    ]
    pca_vals = [
        bench["models"]["pca"]["unseen_set2"]["ai_lead_time_hours"],
        bench["models"]["pca"]["val_set3_fail"]["ai_lead_time_hours"],
        bench["models"]["pca"]["val_set1x_fail"]["ai_lead_time_hours"],
    ]

    for offset, vals, label, col in [
        (-1.5 * w, static_vals, "Static 3x RMS Baseline", "#777777"),
        (-0.5 * w, mah_vals, "Mahalanobis ZCA (Champion)", MODEL_COLORS["mahalanobis"]),
        (0.5 * w, cnn_vals, "Causal 1D-CNN AE", MODEL_COLORS["cnn1d_ae"]),
        (1.5 * w, pca_vals, "PCA Reconstruction", MODEL_COLORS["pca"]),
    ]:
        bars = ax.bar(x + offset, vals, width=w, label=label, color=col, alpha=0.92)
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 2.0, f"{h:.1f}h", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(runs, fontweight="bold")
    ax.set_ylabel("Advance Warning Lead Time (Hours)")
    ax.set_title("Cross-Run Generalization: Advance Warning Lead Time vs. Static 3x RMS Baseline", fontweight="bold")
    ax.set_ylim(0, max(mah_vals + cnn_vals) * 1.15)
    ax.legend(loc="upper left", ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eval_06_multi_run_generalization.png", dpi=150)
    plt.close(fig)

    print(f"\nSaved 6 evaluation figures to {FIG_DIR}/ and sensitivity table to {ART_DIR / 'sensitivity_sweep.csv'}")


if __name__ == "__main__":
    main()
