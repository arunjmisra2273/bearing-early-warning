#!/usr/bin/env python3
"""Standalone Pure-NumPy Inference, Attribution & Static-RMS Engine for Sub-Pack 1B (pump_1b)."""

from __future__ import annotations
import json
import time
from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd


def _causal_ema(values: np.ndarray, span: int) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if span <= 1 or len(arr) == 0:
        return arr.copy()
    alpha = 2.0 / (span + 1.0)
    one_minus = 1.0 - alpha
    out = np.empty_like(arr)
    out[0] = arr[0]
    for i in range(1, len(arr)):
        out[i] = alpha * arr[i] + one_minus * out[i - 1]
    return out


def _apply_persistence(breach_mask: np.ndarray, persistence_steps: int) -> np.ndarray:
    b = np.asarray(breach_mask, dtype=np.int32)
    n = len(b)
    if persistence_steps <= 1:
        return b.astype(bool)
    out = np.zeros(n, dtype=bool)
    if n < persistence_steps:
        return out
    csum = np.concatenate(([0], np.cumsum(b)))
    out[persistence_steps - 1 :] = (csum[persistence_steps:] - csum[:-persistence_steps]) == persistence_steps
    return out


def group_episodes(timestamps: pd.Series, alert_mask: np.ndarray, cooldown_hours: float) -> List[Dict]:
    idx = np.flatnonzero(alert_mask)
    if len(idx) == 0:
        return []
    eps, s, e = [], int(idx[0]), int(idx[0])
    for cur in idx[1:]:
        cur = int(cur)
        if (timestamps.iloc[cur] - timestamps.iloc[e]).total_seconds() / 3600.0 > cooldown_hours:
            eps.append({"start_idx": s, "end_idx": e, "start_ts": timestamps.iloc[s].strftime("%Y-%m-%d %H:%M:%S"),
                        "end_ts": timestamps.iloc[e].strftime("%Y-%m-%d %H:%M:%S"),
                        "alert_steps": int(np.sum(alert_mask[s : e + 1]))})
            s = e = cur
        else:
            e = cur
    eps.append({"start_idx": s, "end_idx": e, "start_ts": timestamps.iloc[s].strftime("%Y-%m-%d %H:%M:%S"),
                "end_ts": timestamps.iloc[e].strftime("%Y-%m-%d %H:%M:%S"),
                "alert_steps": int(np.sum(alert_mask[s : e + 1]))})
    return eps


def score_csv(csv_path: Path, bundle_dir: Path) -> Dict:
    prep = json.loads((bundle_dir / "preprocessing.json").read_text())
    model = json.loads((bundle_dir / "model.json").read_text())
    cal = json.loads((bundle_dir / "calibrator.json").read_text())

    df = pd.read_csv(csv_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    rms_cols = [f"b{b}_rms" for b in range(1, 5)]
    df = df.loc[df[rms_cols].max(axis=1) >= float(prep["rig_off_rms_threshold_g"])].reset_index(drop=True)

    # 1. Preprocess & Scale (matching float32 input contract)
    feats = prep["active_features"]
    X = df[feats].ffill(limit=int(prep["imputation"]["ffill_limit"])).to_numpy(dtype=np.float64, copy=True)
    meds = np.asarray(prep["imputation"]["frozen_medians"], dtype=np.float64)
    nans = np.isnan(X)
    if nans.any():
        X[nans] = np.take(meds, np.where(nans)[1])
    X4 = X.reshape(-1, 4, 11)
    log_idx = prep["log_transform"]["per_bearing_feature_indices"]
    X4[:, :, log_idx] = np.log(np.maximum(X4[:, :, log_idx], float(prep["log_transform"]["eps"])))
    center = np.asarray(prep["scaler"]["center"], dtype=np.float64)
    scale = np.asarray(prep["scaler"]["scale"], dtype=np.float64)
    Z = np.clip((X4.reshape(-1, 44) - center) / scale, -float(prep["scaler"]["clip_bound"]), float(prep["scaler"]["clip_bound"])).astype(np.float32)

    # 2. Forward Pass: Ledoit-Wolf Mahalanobis ZCA Whitening
    mu = np.asarray(model["mean_11"], dtype=np.float64)
    W = np.asarray(model["zca_whitening_11x11"], dtype=np.float64)
    whitened = (Z.astype(np.float64).reshape(-1, 4, 11) - mu) @ W.T
    err_44 = (whitened ** 2).reshape(-1, 44)
    raw_score = err_44.sum(axis=1)

    # 3. Calibrated 0-100 Health Index + Persistence + Episodes
    z_cal = (raw_score - float(cal["p50"])) / float(cal["scale"])
    z_smooth = _causal_ema(z_cal, span=int(cal["ema_span_steps"]))
    health = np.clip(100.0 * np.exp(-float(cal["k"]) * np.maximum(0.0, z_smooth)), 0.0, 100.0).astype(np.float32)
    alert = _apply_persistence(health < float(cal["alert_threshold"]), int(cal["persistence_steps"]))
    episodes = group_episodes(df["timestamp"], alert, float(cal["cooldown_hours"]))

    # 4. Per-Feature Attribution Shares (N, 44) summing to 100%
    shares_44 = 100.0 * err_44 / (err_44.sum(axis=1, keepdims=True) + 1e-12)
    ep1_top3 = []
    if episodes:
        row_s = shares_44[episodes[0]["start_idx"]]
        top3_i = np.argsort(row_s)[::-1][:3]
        ep1_top3 = [{"feature": feats[i], "share_pct": round(float(row_s[i]), 2)} for i in top3_i]

    # 5. Static ISO-Style RMS Alarm Benchmark
    st_cfg = cal["static_rms_baseline"]
    max_rms = df[rms_cols].max(axis=1).to_numpy(dtype=np.float64)
    st_alert = _apply_persistence(max_rms > float(st_cfg["static_rms_threshold_g"]), int(st_cfg["persistence_steps"]))
    st_eps = group_episodes(df["timestamp"], st_alert, float(cal["cooldown_hours"]))

    fail_ts = df["timestamp"].iloc[-1]
    ai_lead_h = round((fail_ts - df["timestamp"].iloc[episodes[0]["start_idx"]]).total_seconds() / 3600.0, 2) if episodes else 0.0
    st_lead_h = round((fail_ts - df["timestamp"].iloc[st_eps[0]["start_idx"]]).total_seconds() / 3600.0, 2) if st_eps else 0.0

    return {
        "csv": csv_path.name,
        "rows_processed": int(len(df)),
        "time_span_start": df["timestamp"].iloc[0].strftime("%Y-%m-%d %H:%M:%S"),
        "time_span_end": fail_ts.strftime("%Y-%m-%d %H:%M:%S"),
        "min_health_score": round(float(np.min(health)), 2),
        "median_health_score": round(float(np.median(health)), 2),
        "alert_episodes_count": len(episodes),
        "total_alert_steps": int(np.sum(alert)),
        "total_alert_minutes": int(np.sum(alert) * int(prep["sampling_interval_minutes"])),
        "ai_alert_timestamp": episodes[0]["start_ts"] if episodes else None,
        "ai_lead_time_hours": ai_lead_h,
        "ai_lead_time_days": round(ai_lead_h / 24.0, 2),
        "static_alarm_timestamp": st_eps[0]["start_ts"] if st_eps else None,
        "static_lead_time_hours": st_lead_h,
        "ep1_top3_features": ep1_top3,
        "episodes": episodes,
    }


if __name__ == "__main__":
    bdir = Path(__file__).resolve().parent
    out = {}
    for sp in sorted((bdir / "unseen_test_samples").glob("*.csv")):
        t0 = time.perf_counter()
        res = score_csv(sp, bdir)
        res["end_to_end_csv_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        out[sp.name] = res
    print(json.dumps(out, indent=2))
