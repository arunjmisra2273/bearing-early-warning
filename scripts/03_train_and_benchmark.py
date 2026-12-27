#!/usr/bin/env python3
"""
Phase 4: Train, Calibrate, Export (Zero-PyTorch JSON/ONNX), and Exhaustively Benchmark
4 Candidate Unsupervised Anomaly Detection Models on NASA IMS Bearings:
  1. PCA Reconstruction Error (pure JSON/NumPy)
  2. Regularized Mahalanobis Distance — Ledoit-Wolf ZCA Whitening (pure JSON/NumPy)
  3. MLP Autoencoder (ONNX export, single-snapshot)
  4. Lightweight Causal 1D-CNN Autoencoder (ONNX export, 6-step / 60-min trailing window)

All 4 models share identical zero-leakage splits, identical bearing-agnostic 11-D
physical preprocessing (yielding exact 44-feature additive attributions), and the
exact demo_engine causal EMA + persistence + episode calibration formula.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA

# ---------------------------------------------------------------------------
# Reproducibility & Paths
# ---------------------------------------------------------------------------
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(2)

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
ART_DIR = ROOT / "artifacts"
ART_DIR.mkdir(parents=True, exist_ok=True)

PER_BEARING_FEATS = [
    "rms", "p2p", "kurtosis", "crest", "skew",
    "fft_low", "fft_mid", "fft_high",
    "bpfo_env", "bpfi_env", "bsf_env",
]
LOG_FEATS = {"rms", "p2p", "fft_low", "fft_mid", "fft_high", "bpfo_env", "bpfi_env", "bsf_env"}
LOG_IDX = [i for i, f in enumerate(PER_BEARING_FEATS) if f in LOG_FEATS]
ACTIVE_FEATURES = [f"b{b}_{f}" for b in range(1, 5) for f in PER_BEARING_FEATS]
LOG_EPS = 1e-10
CLIP_BOUND = 15.0

# Exact demo_engine calibration & alerting hyperparameters (10-min cadence)
SAMPLING_INTERVAL_MIN = 10
EMA_SPAN_STEPS = 6         # 60 min causal EMA
PERSISTENCE_STEPS = 3      # 30 min consecutive breach
COOLDOWN_HOURS = 6.0
ALERT_THRESHOLD = 65.0
CNN_WINDOW_LEN = 6         # 60 min causal trailing window
Z_ALERT_MARGIN = 1.20      # 20% headroom above worst Validation Healthy z_smooth


# ---------------------------------------------------------------------------
# Exact demo_engine Calibration & Episode Logic
# ---------------------------------------------------------------------------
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
    out[persistence_steps - 1 :] = (
        csum[persistence_steps:] - csum[:-persistence_steps]
    ) == persistence_steps
    return out


def group_episodes(
    timestamps: pd.Series, alert_mask: np.ndarray, cooldown_hours: float = COOLDOWN_HOURS
) -> List[Dict]:
    idx = np.flatnonzero(alert_mask)
    if len(idx) == 0:
        return []
    episodes = []
    start_i = int(idx[0])
    end_i = int(idx[0])
    for cur in idx[1:]:
        cur = int(cur)
        gap_h = (timestamps.iloc[cur] - timestamps.iloc[end_i]).total_seconds() / 3600.0
        if gap_h > cooldown_hours:
            episodes.append({
                "start_idx": start_i,
                "end_idx": end_i,
                "start_ts": timestamps.iloc[start_i].strftime("%Y-%m-%d %H:%M:%S"),
                "end_ts": timestamps.iloc[end_i].strftime("%Y-%m-%d %H:%M:%S"),
                "alert_steps": int(np.sum(alert_mask[start_i : end_i + 1])),
            })
            start_i = cur
            end_i = cur
        else:
            end_i = cur
    episodes.append({
        "start_idx": start_i,
        "end_idx": end_i,
        "start_ts": timestamps.iloc[start_i].strftime("%Y-%m-%d %H:%M:%S"),
        "end_ts": timestamps.iloc[end_i].strftime("%Y-%m-%d %H:%M:%S"),
        "alert_steps": int(np.sum(alert_mask[start_i : end_i + 1])),
    })
    return episodes


def apply_calibration(
    raw_score: np.ndarray,
    cal: Dict,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    z = (raw_score.astype(np.float64) - cal["p50"]) / cal["scale"]
    z_smooth = _causal_ema(z, span=int(cal["ema_span_steps"]))
    health = np.clip(
        100.0 * np.exp(-cal["k"] * np.maximum(0.0, z_smooth)), 0.0, 100.0
    ).astype(np.float32)
    alert = _apply_persistence(
        health < float(cal["alert_threshold"]), int(cal["persistence_steps"])
    )
    return health, alert, z_smooth


def fit_calibrator(
    train_raw_scores_list: List[np.ndarray],
    val_healthy_raw_list: List[np.ndarray],
    static_rms_info: Dict,
) -> Dict:
    # Fit p50 and robust scale (IQR / 1.349) strictly on balanced Train Healthy scores
    all_tr = np.concatenate(train_raw_scores_list)
    p50 = float(np.median(all_tr))
    q75, q25 = np.percentile(all_tr, [75, 25])
    iqr_scale = float((q75 - q25) / 1.349)
    mad_scale = float(np.median(np.abs(all_tr - p50)) * 1.4826)
    scale = max(iqr_scale, mad_scale, 1e-6)

    # Calibrate z_alert strictly on Validation Healthy runs (zero failure labels used)
    val_max_z = []
    val_p995_z = []
    for arr in val_healthy_raw_list:
        z = (arr.astype(np.float64) - p50) / scale
        zs = _causal_ema(z, span=EMA_SPAN_STEPS)
        val_max_z.append(float(np.max(zs)))
        val_p995_z.append(float(np.percentile(zs, 99.5)))

    z_alert = max(max(val_max_z) * Z_ALERT_MARGIN, max(val_p995_z) * 1.35, 4.0)
    k = float(-np.log(ALERT_THRESHOLD / 100.0) / z_alert)

    return {
        "p50": round(p50, 6),
        "scale": round(scale, 6),
        "z_alert": round(z_alert, 6),
        "k": round(k, 6),
        "ema_span_steps": EMA_SPAN_STEPS,
        "ema_span_minutes": EMA_SPAN_STEPS * SAMPLING_INTERVAL_MIN,
        "alert_threshold": ALERT_THRESHOLD,
        "persistence_steps": PERSISTENCE_STEPS,
        "persistence_minutes": PERSISTENCE_STEPS * SAMPLING_INTERVAL_MIN,
        "cooldown_hours": COOLDOWN_HOURS,
        "val_healthy_max_z_smooth": round(max(val_max_z), 4),
        "static_rms_baseline": static_rms_info,
    }


# ---------------------------------------------------------------------------
# Data Loading & Bearing-Agnostic Preprocessing
# ---------------------------------------------------------------------------
def load_active(name: str) -> pd.DataFrame:
    df = pd.read_csv(PROC_DIR / f"{name}_features.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    rms_cols = [f"b{b}_rms" for b in range(1, 5)]
    df = df.loc[df[rms_cols].max(axis=1) >= 0.02].reset_index(drop=True)
    return df


def fit_preprocessing(train_dfs: Dict[str, pd.DataFrame]) -> Dict:
    """Fit bearing-agnostic 11-D robust scaler with 50/50 Set 1 vs Set 3 weighting."""
    def stack_11(df: pd.DataFrame) -> np.ndarray:
        arr = df[ACTIVE_FEATURES].to_numpy(dtype=np.float64, copy=True).reshape(-1, 4, 11)
        arr = arr.reshape(-1, 11)
        arr[:, LOG_IDX] = np.log(np.maximum(arr[:, LOG_IDX], LOG_EPS))
        return arr

    s1x_11 = stack_11(train_dfs["set1_x"])
    s1y_11 = stack_11(train_dfs["set1_y"])
    s3_11 = stack_11(train_dfs["set3"])

    # Balance Set 1 (X+Y) and Set 3 equally so neither run dominates baseline stats
    s1_all = np.vstack([s1x_11, s1y_11])
    rng = np.random.default_rng(SEED)
    n_target = max(len(s1_all), len(s3_11))
    idx1 = rng.choice(len(s1_all), size=n_target, replace=(len(s1_all) < n_target))
    idx3 = rng.choice(len(s3_11), size=n_target, replace=(len(s3_11) < n_target))
    pooled = np.vstack([s1_all[idx1], s3_11[idx3]])

    center_11 = np.median(pooled, axis=0)
    q75, q25 = np.percentile(pooled, [75, 25], axis=0)
    scale_11 = np.maximum((q75 - q25) / 1.349, 1e-6)

    # Also compute raw feature medians for NaN imputation policy
    raw_s1 = np.vstack([
        train_dfs["set1_x"][ACTIVE_FEATURES].to_numpy().reshape(-1, 11),
        train_dfs["set1_y"][ACTIVE_FEATURES].to_numpy().reshape(-1, 11),
    ])
    raw_s3 = train_dfs["set3"][ACTIVE_FEATURES].to_numpy().reshape(-1, 11)
    raw_pooled = np.vstack([raw_s1[idx1], raw_s3[idx3]])
    raw_med_11 = np.median(raw_pooled, axis=0)

    return {
        "active_features": ACTIVE_FEATURES,
        "per_bearing_features": PER_BEARING_FEATS,
        "num_bearings": 4,
        "features_per_bearing": 11,
        "dropped_columns": ["timestamp", "machine_status"],
        "sampling_interval_minutes": SAMPLING_INTERVAL_MIN,
        "rig_off_rms_threshold_g": 0.02,
        "imputation": {
            "ffill_limit": 3,
            "frozen_medians": [round(float(x), 8) for x in np.tile(raw_med_11, 4)],
        },
        "log_transform": {
            "enabled": True,
            "eps": LOG_EPS,
            "per_bearing_feature_indices": LOG_IDX,
            "feature_names": [f"b{b}_{f}" for b in range(1, 5) for f in PER_BEARING_FEATS if f in LOG_FEATS],
        },
        "scaler": {
            "type": "robust_median_iqr_bearing_agnostic",
            "center_11": [round(float(x), 8) for x in center_11],
            "scale_11": [round(float(x), 8) for x in scale_11],
            "center": [round(float(x), 8) for x in np.tile(center_11, 4)],
            "scale": [round(float(x), 8) for x in np.tile(scale_11, 4)],
            "clip_bound": CLIP_BOUND,
        },
    }


def preprocess_df(df: pd.DataFrame, prep: Dict) -> np.ndarray:
    X = df[prep["active_features"]].copy()
    ffill_lim = prep["imputation"]["ffill_limit"]
    X = X.ffill(limit=ffill_lim)
    meds = np.asarray(prep["imputation"]["frozen_medians"], dtype=np.float64)
    arr = X.to_numpy(dtype=np.float64, copy=True)
    nan_mask = np.isnan(arr)
    if nan_mask.any():
        arr[nan_mask] = np.take(meds, np.where(nan_mask)[1])

    arr4 = arr.reshape(-1, 4, 11)
    log_idx = prep["log_transform"]["per_bearing_feature_indices"]
    eps = prep["log_transform"]["eps"]
    arr4[:, :, log_idx] = np.log(np.maximum(arr4[:, :, log_idx], eps))
    arr = arr4.reshape(-1, 44)

    center = np.asarray(prep["scaler"]["center"], dtype=np.float64)
    scale = np.asarray(prep["scaler"]["scale"], dtype=np.float64)
    clip_b = float(prep["scaler"]["clip_bound"])
    Z = np.clip((arr - center) / scale, -clip_b, clip_b)
    return Z.astype(np.float32)


def make_causal_windows(X_44: np.ndarray, window_len: int) -> np.ndarray:
    """Create causal trailing windows of shape (N, 44, window_len) with left-edge repeat padding."""
    N, F = X_44.shape
    pad = np.repeat(X_44[0:1], window_len - 1, axis=0)
    Xp = np.vstack([pad, X_44])
    # Sliding window: out[i] = Xp[i : i + window_len].T
    out = np.empty((N, F, window_len), dtype=np.float32)
    for i in range(N):
        out[i] = Xp[i : i + window_len].T
    return out


# ---------------------------------------------------------------------------
# Model 1: PCA Reconstruction Error (JSON)
# ---------------------------------------------------------------------------
def train_pca(X_bal_11: np.ndarray, val_healthy_X: List[np.ndarray], val_fail_X: List[np.ndarray]) -> Dict:
    # Select n_components (5..8) strictly on Validation split (max fail/healthy separation)
    best_cfg = None
    best_ratio = -1.0
    for n_comp in [5, 6, 7, 8]:
        pca = PCA(n_components=n_comp, random_state=SEED)
        pca.fit(X_bal_11)
        P = (pca.components_.T @ pca.components_).astype(np.float64)
        mu = pca.mean_.astype(np.float64)

        def _score(X44: np.ndarray) -> np.ndarray:
            x = X44.reshape(-1, 4, 11) - mu
            err = (x - x @ P) ** 2
            return err.reshape(-1, 44).sum(axis=1)

        vh_max = max(float(np.percentile(_score(v), 99)) for v in val_healthy_X)
        vf_p90 = np.mean([float(np.percentile(_score(v), 90)) for v in val_fail_X])
        ratio = vf_p90 / max(vh_max, 1e-6)
        if ratio > best_ratio:
            best_ratio = ratio
            best_cfg = {
                "model_type": "pca_reconstruction_bearing_agnostic",
                "n_components": n_comp,
                "explained_variance_ratio_sum": round(float(np.sum(pca.explained_variance_ratio_)), 5),
                "mean_11": [round(float(v), 8) for v in mu],
                "projection_11x11": [[round(float(v), 8) for v in row] for row in P],
                "components_kx11": [[round(float(v), 8) for v in row] for row in pca.components_],
            }
    with open(ART_DIR / "pca_model.json", "w") as f:
        json.dump(best_cfg, f, indent=2)
    print(f"[PCA] Selected n_components={best_cfg['n_components']} (var={best_cfg['explained_variance_ratio_sum']:.3f})")
    return best_cfg


def score_pca(X44: np.ndarray, cfg: Dict) -> Tuple[np.ndarray, np.ndarray]:
    mu = np.asarray(cfg["mean_11"], dtype=np.float64)
    P = np.asarray(cfg["projection_11x11"], dtype=np.float64)
    x = X44.astype(np.float64).reshape(-1, 4, 11) - mu
    recon = x @ P
    err_44 = ((x - recon) ** 2).reshape(-1, 44)
    raw = err_44.sum(axis=1)
    return raw, err_44


# ---------------------------------------------------------------------------
# Model 2: Regularized Mahalanobis Distance — Ledoit-Wolf ZCA Whitening (JSON)
# ---------------------------------------------------------------------------
def train_mahalanobis(X_bal_11: np.ndarray) -> Dict:
    lw = LedoitWolf(assume_centered=False)
    lw.fit(X_bal_11)
    mu = lw.location_.astype(np.float64)
    cov = lw.covariance_.astype(np.float64)

    # Symmetric ZCA whitening matrix W = Sigma^{-1/2} = U * diag(1/sqrt(lam)) * U^T
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals_clipped = np.maximum(eigvals, 1e-4)
    W = (eigvecs * (1.0 / np.sqrt(eigvals_clipped))) @ eigvecs.T

    cfg = {
        "model_type": "ledoit_wolf_mahalanobis_zca_bearing_agnostic",
        "shrinkage": round(float(lw.shrinkage_), 6),
        "mean_11": [round(float(v), 8) for v in mu],
        "zca_whitening_11x11": [[round(float(v), 8) for v in row] for row in W],
    }
    with open(ART_DIR / "mahalanobis_model.json", "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"[Mahalanobis] Ledoit-Wolf shrinkage={lw.shrinkage_:.5f}, min_eig={eigvals.min():.5f}")
    return cfg


def score_mahalanobis(X44: np.ndarray, cfg: Dict) -> Tuple[np.ndarray, np.ndarray]:
    mu = np.asarray(cfg["mean_11"], dtype=np.float64)
    W = np.asarray(cfg["zca_whitening_11x11"], dtype=np.float64)
    x = X44.astype(np.float64).reshape(-1, 4, 11) - mu
    whitened = x @ W.T
    err_44 = (whitened ** 2).reshape(-1, 44)
    raw = err_44.sum(axis=1)
    return raw, err_44


# ---------------------------------------------------------------------------
# Model 3: Bearing-Agnostic MLP Autoencoder (ONNX)
# ---------------------------------------------------------------------------
class BearingMLPAE(nn.Module):
    def __init__(self, in_dim: int = 11, hidden_dim: int = 24, latent_dim: int = 5):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 12),
            nn.SiLU(),
            nn.Linear(12, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 12),
            nn.SiLU(),
            nn.Linear(12, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, in_dim),
        )

    def forward(self, x44: torch.Tensor) -> torch.Tensor:
        # x44: (B, 44) -> (B*4, 11) -> shared AE -> (B, 44)
        b = x44.shape[0]
        x = x44.reshape(b * 4, 11)
        z = self.encoder(x)
        r = self.decoder(z)
        return r.reshape(b, 44)


def train_mlp_ae(X_bal_44: np.ndarray, val_healthy_X: List[np.ndarray]) -> Path:
    torch.manual_seed(SEED)
    model = BearingMLPAE(in_dim=11, hidden_dim=24, latent_dim=5)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=80)
    loss_fn = nn.MSELoss()

    X_tr = torch.from_numpy(X_bal_44.astype(np.float32))
    X_vh = torch.from_numpy(np.vstack(val_healthy_X).astype(np.float32))
    ds = torch.utils.data.TensorDataset(X_tr)
    dl = torch.utils.data.DataLoader(ds, batch_size=128, shuffle=True)

    best_val = float("inf")
    best_state = None
    for epoch in range(80):
        model.train()
        for (xb,) in dl:
            noise = torch.randn_like(xb) * 0.05
            recon = model(xb + noise)
            loss = loss_fn(recon, xb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            v_loss = float(loss_fn(model(X_vh), X_vh).item())
        if v_loss < best_val:
            best_val = v_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()

    onnx_path = ART_DIR / "mlp_autoencoder.onnx"
    dummy = torch.zeros((2, 44), dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["recon"],
        dynamic_axes={"input": {0: "batch"}, "recon": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    onnx.checker.check_model(str(onnx_path))
    print(f"[MLP-AE] Best Val Healthy MSE={best_val:.5f} | Exported {onnx_path.name} ({onnx_path.stat().st_size/1024:.1f} KB)")
    return onnx_path


def load_ort_session(onnx_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


def score_mlp_onnx(X44: np.ndarray, sess: ort.InferenceSession) -> Tuple[np.ndarray, np.ndarray]:
    inp = X44.astype(np.float32)
    recon = sess.run(["recon"], {"input": inp})[0].astype(np.float64)
    err_44 = (inp.astype(np.float64) - recon) ** 2
    raw = err_44.sum(axis=1)
    return raw, err_44


# ---------------------------------------------------------------------------
# Model 4: Lightweight Causal 1D-CNN Autoencoder (ONNX)
# ---------------------------------------------------------------------------
class BearingCNN1DAE(nn.Module):
    def __init__(self, in_ch: int = 11, window_len: int = CNN_WINDOW_LEN):
        super().__init__()
        self.window_len = window_len
        self.encoder = nn.Sequential(
            nn.Conv1d(in_ch, 16, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(16, 6, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.decoder = nn.Sequential(
            nn.Conv1d(6, 16, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(16, in_ch, kernel_size=3, padding=1),
        )

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        # x_seq: (B, 44, W) -> (B*4, 11, W) -> shared 1D-CNN AE -> (B, 44, W)
        b = x_seq.shape[0]
        w = x_seq.shape[2]
        x = x_seq.reshape(b * 4, 11, w)
        z = self.encoder(x)
        r = self.decoder(z)
        return r.reshape(b, 44, w)


def train_cnn1d_ae(
    train_seqs_list: List[np.ndarray],
    val_healthy_seqs: List[np.ndarray],
) -> Path:
    torch.manual_seed(SEED)
    model = BearingCNN1DAE(in_ch=11, window_len=CNN_WINDOW_LEN)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=80)
    loss_fn = nn.MSELoss()

    X_tr = torch.from_numpy(np.concatenate(train_seqs_list, axis=0).astype(np.float32))
    X_vh = torch.from_numpy(np.concatenate(val_healthy_seqs, axis=0).astype(np.float32))
    ds = torch.utils.data.TensorDataset(X_tr)
    dl = torch.utils.data.DataLoader(ds, batch_size=128, shuffle=True)

    best_val = float("inf")
    best_state = None
    for epoch in range(80):
        model.train()
        for (xb,) in dl:
            noise = torch.randn_like(xb) * 0.05
            recon = model(xb + noise)
            loss = loss_fn(recon, xb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            v_loss = float(loss_fn(model(X_vh), X_vh).item())
        if v_loss < best_val:
            best_val = v_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()

    onnx_path = ART_DIR / "cnn1d_autoencoder.onnx"
    dummy = torch.zeros((2, 44, CNN_WINDOW_LEN), dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["recon"],
        dynamic_axes={"input": {0: "batch"}, "recon": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    onnx.checker.check_model(str(onnx_path))
    print(f"[1D-CNN-AE] Best Val Healthy MSE={best_val:.5f} | Exported {onnx_path.name} ({onnx_path.stat().st_size/1024:.1f} KB)")
    return onnx_path


def score_cnn1d_onnx(X44: np.ndarray, sess: ort.InferenceSession) -> Tuple[np.ndarray, np.ndarray]:
    X_seq = make_causal_windows(X44, CNN_WINDOW_LEN)
    recon = sess.run(["recon"], {"input": X_seq})[0].astype(np.float64)
    # Per-feature squared error averaged across the causal trailing window -> (N, 44)
    err_44 = np.mean((X_seq.astype(np.float64) - recon) ** 2, axis=2)
    raw = err_44.sum(axis=1)
    return raw, err_44


# ---------------------------------------------------------------------------
# Evaluation Helpers
# ---------------------------------------------------------------------------
def evaluate_run(
    name: str,
    df: pd.DataFrame,
    raw: np.ndarray,
    err_44: np.ndarray,
    cal: Dict,
    has_failure: bool,
    target_bearing: int | None = None,
) -> Dict:
    health, alert, z_smooth = apply_calibration(raw, cal)
    episodes = group_episodes(df["timestamp"], alert, cooldown_hours=cal["cooldown_hours"])
    span_days = max((df["timestamp"].iloc[-1] - df["timestamp"].iloc[0]).total_seconds() / 86400.0, 1e-6)
    span_weeks = span_days / 7.0

    # Compute monotonicity (Spearman correlation with -time over the degradation half for failure runs)
    mono = None
    if has_failure:
        half = len(health) // 2
        rho, _ = spearmanr(np.arange(len(health) - half), -health[half:])
        mono = round(float(rho), 4)

    res = {
        "run": name,
        "rows": int(len(df)),
        "span_days": round(span_days, 2),
        "min_health": round(float(np.min(health)), 2),
        "median_health": round(float(np.median(health)), 2),
        "alert_steps": int(np.sum(alert)),
        "alert_minutes": int(np.sum(alert) * SAMPLING_INTERVAL_MIN),
        "episodes_count": len(episodes),
        "episodes": episodes,
        "monotonicity_tail_spearman": mono,
    }

    if has_failure:
        fail_ts = df["timestamp"].iloc[-1]
        res["failure_timestamp"] = fail_ts.strftime("%Y-%m-%d %H:%M:%S")
        if len(episodes) > 0:
            ep1 = episodes[0]
            ep1_idx = ep1["start_idx"]
            trig_ts = df["timestamp"].iloc[ep1_idx]
            lead_h = (fail_ts - trig_ts).total_seconds() / 3600.0
            res["ai_alert_timestamp"] = ep1["start_ts"]
            res["ai_lead_time_hours"] = round(lead_h, 2)
            res["ai_lead_time_days"] = round(lead_h / 24.0, 2)

            # Top-3 driving features at Episode #1 onset
            e_vec = err_44[ep1_idx]
            tot = float(np.sum(e_vec)) + 1e-12
            top3_idx = np.argsort(e_vec)[::-1][:3]
            res["ep1_top3_features"] = [
                {
                    "feature": ACTIVE_FEATURES[i],
                    "share_pct": round(100.0 * float(e_vec[i]) / tot, 2),
                }
                for i in top3_idx
            ]
            # Bearing-level share at Episode #1 onset
            b_shares = [
                round(100.0 * float(np.sum(e_vec[b * 11 : (b + 1) * 11])) / tot, 2)
                for b in range(4)
            ]
            res["ep1_bearing_shares_pct"] = {f"B{b+1}": b_shares[b] for b in range(4)}
            if target_bearing is not None:
                res["ep1_target_bearing_share_pct"] = b_shares[target_bearing - 1]
                # Also check if any alert fired in the early healthy phase (first 48h of Set 2)
                early_cut = df["timestamp"].iloc[0] + pd.Timedelta(hours=48)
                early_alerts = int(np.sum(alert[df["timestamp"] < early_cut]))
                res["early_48h_alert_steps"] = early_alerts
        else:
            res["ai_alert_timestamp"] = None
            res["ai_lead_time_hours"] = 0.0
            res["ai_lead_time_days"] = 0.0
            res["ep1_top3_features"] = []
    else:
        res["false_alarms_per_week"] = round(len(episodes) / span_weeks, 3)

    return res


def static_rms_alarm(df: pd.DataFrame, threshold_g: float, persistence_steps: int = PERSISTENCE_STEPS) -> Dict:
    rms_cols = [f"b{b}_rms" for b in range(1, 5)]
    max_rms = df[rms_cols].max(axis=1).to_numpy()
    alert = _apply_persistence(max_rms > threshold_g, persistence_steps)
    episodes = group_episodes(df["timestamp"], alert, cooldown_hours=COOLDOWN_HOURS)
    fail_ts = df["timestamp"].iloc[-1]
    if len(episodes) > 0:
        trig_ts = df["timestamp"].iloc[episodes[0]["start_idx"]]
        lead_h = (fail_ts - trig_ts).total_seconds() / 3600.0
        return {
            "triggered": True,
            "timestamp": episodes[0]["start_ts"],
            "lead_time_hours": round(lead_h, 2),
            "lead_time_days": round(lead_h / 24.0, 2),
            "episodes_count": len(episodes),
        }
    return {"triggered": False, "timestamp": None, "lead_time_hours": 0.0, "lead_time_days": 0.0, "episodes_count": 0}


def main() -> None:
    # 1. Load active datasets
    df1x = load_active("set1_x")
    df1y = load_active("set1_y")
    df2 = load_active("set2")
    df3 = load_active("set3")

    # 2. Strict Zero-Leakage Splits
    train_dfs = {
        "set1_x": df1x.iloc[:862].reset_index(drop=True),
        "set1_y": df1y.iloc[:862].reset_index(drop=True),
        "set3": df3.iloc[:2801].reset_index(drop=True),
    }
    val_healthy_dfs = {
        "val_s1x_healthy": df1x.iloc[862:1078].reset_index(drop=True),
        "val_s1y_healthy": df1y.iloc[862:1078].reset_index(drop=True),
        "val_s3_healthy_10d": df3.iloc[2801:4241].reset_index(drop=True),
    }
    val_fail_dfs = {
        "val_s1x_fail": df1x.iloc[1078:].reset_index(drop=True),
        "val_s3_fail": df3.iloc[5681:].reset_index(drop=True),
    }
    # LOCKED UNSEEN TEST SUITE (0 rows touched during fit/scale/calibration)
    unseen_set2 = df2.copy()
    unseen_healthy_10d = df3.iloc[4241:5681].reset_index(drop=True)

    # 3. Fit Preprocessing & Static RMS Baseline strictly on Train Healthy
    prep = fit_preprocessing(train_dfs)
    rms_cols = [f"b{b}_rms" for b in range(1, 5)]
    tr_rms_s1 = np.concatenate([
        train_dfs["set1_x"][rms_cols].to_numpy().ravel(),
        train_dfs["set1_y"][rms_cols].to_numpy().ravel(),
    ])
    tr_rms_s3 = train_dfs["set3"][rms_cols].to_numpy().ravel()
    # Balanced pooled healthy median RMS
    rng = np.random.default_rng(SEED)
    n_r = max(len(tr_rms_s1), len(tr_rms_s3))
    bal_rms = np.concatenate([
        rng.choice(tr_rms_s1, n_r, replace=True),
        rng.choice(tr_rms_s3, n_r, replace=True),
    ])
    base_rms_med = float(np.median(bal_rms))
    static_mult = 3.0
    static_thresh_g = round(base_rms_med * static_mult, 6)
    static_rms_info = {
        "rule": "any(b1_rms..b4_rms) > static_rms_threshold_g for persistence_steps consecutive rows",
        "healthy_baseline_median_rms_g": round(base_rms_med, 6),
        "static_rms_multiplier": static_mult,
        "static_rms_threshold_g": static_thresh_g,
        "persistence_steps": PERSISTENCE_STEPS,
        "persistence_minutes": PERSISTENCE_STEPS * SAMPLING_INTERVAL_MIN,
    }
    print(f"Static ISO-Style RMS Baseline: {static_mult}x {base_rms_med:.5f} g = {static_thresh_g:.5f} g (persistence={PERSISTENCE_STEPS} steps / 30 min)")

    # Save preprocessing.json
    with open(ART_DIR / "preprocessing.json", "w") as f:
        json.dump(prep, f, indent=2)

    # Preprocess all splits
    X_tr = {k: preprocess_df(v, prep) for k, v in train_dfs.items()}
    X_vh = {k: preprocess_df(v, prep) for k, v in val_healthy_dfs.items()}
    X_vf = {k: preprocess_df(v, prep) for k, v in val_fail_dfs.items()}
    X_unseen_s2 = preprocess_df(unseen_set2, prep)
    X_unseen_hc = preprocess_df(unseen_healthy_10d, prep)

    # Build 50/50 Set 1 vs Set 3 balanced training arrays
    X_s1_44 = np.vstack([X_tr["set1_x"], X_tr["set1_y"]])
    X_s3_44 = X_tr["set3"]
    n_bal = max(len(X_s1_44), len(X_s3_44))
    idx1 = rng.choice(len(X_s1_44), n_bal, replace=(len(X_s1_44) < n_bal))
    idx3 = rng.choice(len(X_s3_44), n_bal, replace=(len(X_s3_44) < n_bal))
    X_bal_44 = np.vstack([X_s1_44[idx1], X_s3_44[idx3]])
    X_bal_11 = X_bal_44.reshape(-1, 11)

    # Balanced causal windows for 1D-CNN (built per continuous run BEFORE resampling so no cross-run windows!)
    seq_s1x = make_causal_windows(X_tr["set1_x"], CNN_WINDOW_LEN)
    seq_s1y = make_causal_windows(X_tr["set1_y"], CNN_WINDOW_LEN)
    seq_s3 = make_causal_windows(X_tr["set3"], CNN_WINDOW_LEN)
    seq_s1 = np.concatenate([seq_s1x, seq_s1y], axis=0)
    idx1_s = rng.choice(len(seq_s1), n_bal, replace=(len(seq_s1) < n_bal))
    idx3_s = rng.choice(len(seq_s3), n_bal, replace=(len(seq_s3) < n_bal))
    train_seqs_bal = [seq_s1[idx1_s], seq_s3[idx3_s]]
    val_healthy_seqs = [make_causal_windows(v, CNN_WINDOW_LEN) for v in X_vh.values()]

    # 4. Train & Export All 4 Candidate Models
    print("\n--- Training & Exporting 4 Candidate Models ---")
    pca_cfg = train_pca(X_bal_11, list(X_vh.values()), list(X_vf.values()))
    mah_cfg = train_mahalanobis(X_bal_11)
    mlp_path = train_mlp_ae(X_bal_44, list(X_vh.values()))
    cnn_path = train_cnn1d_ae(train_seqs_bal, val_healthy_seqs)

    # Load ONNX Runtime sessions (CPU, 2 threads — zero PyTorch from this point on)
    mlp_sess = load_ort_session(mlp_path)
    cnn_sess = load_ort_session(cnn_path)

    models = {
        "pca": {
            "label": "PCA Reconstruction (JSON)",
            "artifact_file": "pca_model.json",
            "artifact_kb": round((ART_DIR / "pca_model.json").stat().st_size / 1024.0, 2),
            "scorer": lambda X: score_pca(X, pca_cfg),
        },
        "mahalanobis": {
            "label": "Ledoit-Wolf Mahalanobis ZCA (JSON)",
            "artifact_file": "mahalanobis_model.json",
            "artifact_kb": round((ART_DIR / "mahalanobis_model.json").stat().st_size / 1024.0, 2),
            "scorer": lambda X: score_mahalanobis(X, mah_cfg),
        },
        "mlp_ae": {
            "label": "MLP Autoencoder (ONNX)",
            "artifact_file": "mlp_autoencoder.onnx",
            "artifact_kb": round(mlp_path.stat().st_size / 1024.0, 2),
            "scorer": lambda X: score_mlp_onnx(X, mlp_sess),
        },
        "cnn1d_ae": {
            "label": "Causal 1D-CNN Autoencoder (ONNX)",
            "artifact_file": "cnn1d_autoencoder.onnx",
            "artifact_kb": round(cnn_path.stat().st_size / 1024.0, 2),
            "scorer": lambda X: score_cnn1d_onnx(X, cnn_sess),
        },
    }

    # Static RMS benchmark on locked unseen Set 2 & Healthy Control & Val Failures
    static_s2 = static_rms_alarm(unseen_set2, static_thresh_g)
    static_hc = static_rms_alarm(unseen_healthy_10d, static_thresh_g)
    static_s3_val = static_rms_alarm(val_fail_dfs["val_s3_fail"], static_thresh_g)
    static_s1_val = static_rms_alarm(val_fail_dfs["val_s1x_fail"], static_thresh_g)

    print(f"\nStatic 3x RMS on LOCKED Set 2: {static_s2}")
    print(f"Static 3x RMS on LOCKED Healthy Control (10d): episodes={static_hc['episodes_count']}")

    # 5. Calibrate & Evaluate All 4 Models Strictly Using CPU NumPy/ONNX
    benchmark_results = {
        "static_rms_baseline": static_rms_info,
        "static_rms_results": {
            "unseen_set2": static_s2,
            "unseen_healthy_control_10d": static_hc,
            "val_set3_fail": static_s3_val,
            "val_set1x_fail": static_s1_val,
        },
        "models": {},
    }

    print("\n" + "=" * 105)
    print("EXHAUSTIVE 4-MODEL BENCHMARK (ZERO-PYTORCH CPU SCORING ON LOCKED UNSEEN TEST SUITE)")
    print("=" * 105)

    for mkey, minfo in models.items():
        scorer = minfo["scorer"]

        # Score Train Healthy (balanced) & Validation Healthy for calibration
        tr_s1x_r, _ = scorer(X_tr["set1_x"])
        tr_s1y_r, _ = scorer(X_tr["set1_y"])
        tr_s3_r, _ = scorer(X_tr["set3"])
        tr_s1_r = np.concatenate([tr_s1x_r, tr_s1y_r])
        tr_bal_list = [
            rng.choice(tr_s1_r, n_bal, replace=True),
            rng.choice(tr_s3_r, n_bal, replace=True),
        ]
        vh_raw_list = [scorer(v)[0] for v in X_vh.values()]
        cal = fit_calibrator(tr_bal_list, vh_raw_list, static_rms_info)

        with open(ART_DIR / f"calibrator_{mkey}.json", "w") as f:
            json.dump(cal, f, indent=2)

        # Time CPU inference on locked unseen Set 2 (average of 5 runs after 1 warmup)
        _ = scorer(X_unseen_s2)
        t0 = time.perf_counter()
        for _ in range(5):
            raw_s2, err_s2 = scorer(X_unseen_s2)
            _ = apply_calibration(raw_s2, cal)
        cpu_ms_s2 = (time.perf_counter() - t0) / 5.0 * 1000.0

        raw_hc, err_hc = scorer(X_unseen_hc)
        raw_vs1, err_vs1 = scorer(X_vf["val_s1x_fail"])
        raw_vs3, err_vs3 = scorer(X_vf["val_s3_fail"])

        eval_s2 = evaluate_run("unseen_set2", unseen_set2, raw_s2, err_s2, cal, has_failure=True, target_bearing=1)
        eval_hc = evaluate_run("unseen_healthy_control_10d", unseen_healthy_10d, raw_hc, err_hc, cal, has_failure=False)
        eval_vs1 = evaluate_run("val_set1x_fail", val_fail_dfs["val_s1x_fail"], raw_vs1, err_vs1, cal, has_failure=True, target_bearing=4)
        eval_vs3 = evaluate_run("val_set3_fail", val_fail_dfs["val_s3_fail"], raw_vs3, err_vs3, cal, has_failure=True, target_bearing=3)

        # Save per-model predictions on locked unseen runs for Phase 5 charting
        h_s2, a_s2, z_s2 = apply_calibration(raw_s2, cal)
        h_hc, a_hc, z_hc = apply_calibration(raw_hc, cal)
        np.savez_compressed(
            ART_DIR / f"eval_outputs_{mkey}.npz",
            s2_raw=raw_s2, s2_health=h_s2, s2_alert=a_s2, s2_z=z_s2, s2_err44=err_s2,
            hc_raw=raw_hc, hc_health=h_hc, hc_alert=a_hc, hc_z=z_hc,
        )

        gain_h = round(eval_s2["ai_lead_time_hours"] - static_s2["lead_time_hours"], 2)
        benchmark_results["models"][mkey] = {
            "label": minfo["label"],
            "artifact_file": minfo["artifact_file"],
            "artifact_kb": minfo["artifact_kb"],
            "cpu_score_set2_ms": round(cpu_ms_s2, 2),
            "calibrator": cal,
            "unseen_set2": eval_s2,
            "unseen_set2_gain_vs_static_hours": gain_h,
            "unseen_healthy_control_10d": eval_hc,
            "val_set1x_fail": eval_vs1,
            "val_set3_fail": eval_vs3,
        }

        top3_str = ", ".join(f"{x['feature']} ({x['share_pct']}%)" for x in eval_s2.get("ep1_top3_features", []))
        print(
            f"\n[{mkey.upper()}] {minfo['label']} | Size: {minfo['artifact_kb']} KB | CPU Set2: {cpu_ms_s2:.2f} ms\n"
            f"  Calibrator: p50={cal['p50']:.3f}, scale={cal['scale']:.3f}, z_alert={cal['z_alert']:.3f}, k={cal['k']:.5f}\n"
            f"  LOCKED Set 2 (B1 Fail): Lead={eval_s2['ai_lead_time_hours']:.2f} h ({eval_s2['ai_lead_time_days']:.2f} d) "
            f"[+{gain_h:.2f} h vs Static 3x RMS] | Alert={eval_s2['ai_alert_timestamp']} | "
            f"Eps={eval_s2['episodes_count']} | Early48hAlerts={eval_s2.get('early_48h_alert_steps', 0)} | "
            f"MinH={eval_s2['min_health']} | MedH={eval_s2['median_health']} | Mono={eval_s2['monotonicity_tail_spearman']}\n"
            f"  LOCKED Set 2 Ep#1 Attribution: B1 share={eval_s2.get('ep1_target_bearing_share_pct', 0)}% | "
            f"All={eval_s2.get('ep1_bearing_shares_pct', {})} | Top3=[{top3_str}]\n"
            f"  LOCKED Healthy Control (10d): Alerts={eval_hc['alert_steps']} steps | Eps={eval_hc['episodes_count']} | "
            f"FA/wk={eval_hc['false_alarms_per_week']} | MinH={eval_hc['min_health']} | MedH={eval_hc['median_health']}\n"
            f"  VAL Set 3 Fail (B3): Lead={eval_vs3['ai_lead_time_hours']:.2f} h ({eval_vs3['ai_lead_time_days']:.2f} d) "
            f"[Static={static_s3_val['lead_time_hours']:.2f} h] | B3 share={eval_vs3.get('ep1_target_bearing_share_pct', 0)}%\n"
            f"  VAL Set 1x Fail (B3/B4): Lead={eval_vs1['ai_lead_time_hours']:.2f} h ({eval_vs1['ai_lead_time_days']:.2f} d) "
            f"[Static={static_s1_val['lead_time_hours']:.2f} h]"
        )

    with open(ART_DIR / "benchmark_summary.json", "w") as f:
        json.dump(benchmark_results, f, indent=2)
    print(f"\nSaved full benchmark results to {ART_DIR / 'benchmark_summary.json'}")


if __name__ == "__main__":
    main()
