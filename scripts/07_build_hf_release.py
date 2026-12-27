#!/usr/bin/env python3
"""
Assemble the Hugging Face Hub release folder (hf_release/) for Sub-Pack 1B (pump_1b):
- Frozen pure-JSON Ledoit-Wolf Mahalanobis ZCA weights (model.json)
- Preprocessing, calibrator, feature metadata, parity sheet, and reference_inference.py
- All 4 condensed unseen/validation CSV scenarios
- All 9 EDA & evaluation PNG charts (in figures/)
- Comprehensive Hugging Face Model Card (README.md)
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART_DIR = ROOT / "artifacts"
HANDOFF_DIR = ROOT / "handoff" / "pump_1b"
FIG_DIR = ROOT / "reports" / "figures"
HF_DIR = ROOT / "hf_release"

REPO_ID = "arunjmisra2273/nasa-ims-bearing-early-warning-mahalanobis"
GITHUB_URL = "https://github.com/arunjmisra2273/bearing-early-warning"
F = "`" * 3  # Avoids literal triple backticks in source


def build_usage_section() -> str:
    return (
        "\n---\n\n"
        "## 5. How to Use (Zero-PyTorch Pure NumPy)\n\n"
        "### Option A: Download from Hugging Face & Score Included Unseen Samples in 10 Seconds\n\n"
        f"{F}bash\n"
        "pip install huggingface_hub numpy pandas\n"
        f"{F}\n\n"
        f"{F}python\n"
        "from pathlib import Path\n"
        "import importlib.util\n"
        "from huggingface_hub import snapshot_download\n\n"
        "# 1. Download the lightweight frozen bundle (~3.5 MB incl. sample CSVs & figures)\n"
        f'local_dir = Path(snapshot_download(repo_id="{REPO_ID}"))\n\n'
        "# 2. Load the standalone pure-NumPy inference & attribution engine\n"
        'spec = importlib.util.spec_from_file_location("ref_inf", local_dir / "reference_inference.py")\n'
        "ref = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(ref)\n\n"
        "# 3. Score the locked unseen Set 2 run-to-failure CSV on CPU\n"
        'result = ref.score_csv(local_dir / "unseen_test_samples" / "unseen_set2_full.csv", local_dir)\n'
        'print("AI Alert Timestamp:    ", result["ai_alert_timestamp"])\n'
        'print("AI Lead Time (hours):  ", result["ai_lead_time_hours"], f"({result[\'ai_lead_time_days\']} days)")\n'
        'print("Static 3x RMS Lead (h):", result["static_lead_time_hours"])\n'
        'print("Episode #1 Top-3:      ", result["ep1_top3_features"])\n'
        f"{F}\n\n"
        "### Option B: Direct NumPy Forward Pass (Embed Inside FastAPI, Docker, or Edge Gateways)\n\n"
        f"{F}python\n"
        "import json\n"
        "import numpy as np\n\n"
        'prep = json.loads(open("preprocessing.json").read())\n'
        'model = json.loads(open("model.json").read())\n'
        'cal = json.loads(open("calibrator.json").read())\n\n'
        '# X_raw: float64 array of shape (N, 44) ordered by prep["active_features"]\n'
        "X4 = X_raw.copy().reshape(-1, 4, 11)\n"
        'log_idx = prep["log_transform"]["per_bearing_feature_indices"]\n'
        'X4[:, :, log_idx] = np.log(np.maximum(X4[:, :, log_idx], prep["log_transform"]["eps"]))\n\n'
        "Z = np.clip(\n"
        '    (X4.reshape(-1, 44) - np.asarray(prep["scaler"]["center"])) / np.asarray(prep["scaler"]["scale"]),\n'
        '    -prep["scaler"]["clip_bound"],\n'
        '    prep["scaler"]["clip_bound"],\n'
        ").astype(np.float32)\n\n"
        "# Exact Ledoit-Wolf Mahalanobis ZCA forward pass -> raw score & 44-feature attribution\n"
        'mu = np.asarray(model["mean_11"], dtype=np.float64)\n'
        'W = np.asarray(model["zca_whitening_11x11"], dtype=np.float64)\n'
        "whitened = (Z.astype(np.float64).reshape(-1, 4, 11) - mu) @ W.T\n"
        "err_44 = (whitened ** 2).reshape(-1, 44)                   # Per-feature squared whitened residuals\n"
        "raw_score = err_44.sum(axis=1)                             # Exact squared Mahalanobis distance\n"
        "share_pct = 100.0 * err_44 / (raw_score[:, None] + 1e-12)  # Sums to 100% at every timestamp\n\n"
        "# Causal 0-100 Asset Health Index (exact production calibration formula)\n"
        'z_cal = (raw_score - float(cal["p50"])) / float(cal["scale"])\n'
        'alpha = 2.0 / (int(cal["ema_span_steps"]) + 1.0)\n'
        "z_smooth = np.empty_like(z_cal)\n"
        "z_smooth[0] = z_cal[0]\n"
        "for i in range(1, len(z_cal)):\n"
        "    z_smooth[i] = alpha * z_cal[i] + (1.0 - alpha) * z_smooth[i - 1]\n\n"
        'health = np.clip(100.0 * np.exp(-float(cal["k"]) * np.maximum(0.0, z_smooth)), 0.0, 100.0)\n'
        f"{F}\n"
    )


def build_model_card(bench: dict, parity: dict, feat_meta: list, cal: dict) -> str:
    p = parity["default_parity_assertions"]
    st = cal["static_rms_baseline"]
    model_kb = parity["artifact_size_kb"]
    scens = {s["id"]: s for s in parity["recommended_manifest_scenarios"]}
    m_mah = bench["models"]["mahalanobis"]
    m_cnn = bench["models"]["cnn1d_ae"]
    m_pca = bench["models"]["pca"]
    m_mlp = bench["models"]["mlp_ae"]
    st_s2 = bench["static_rms_results"]["unseen_set2"]
    st_s3 = bench["static_rms_results"]["val_set3_fail"]
    st_s1 = bench["static_rms_results"]["val_set1x_fail"]

    feat_rows = "\n".join(
        f"| `b{{1..4}}_{m['column'].split('_', 1)[1]}` | {m['feature_name']} | `{m['unit']}` | "
        f"{'Yes (`log`)' if m['log_transformed'] else 'No'} | {m['description']} |"
        for m in feat_meta[:11]
    )

    part_top = f"""---
license: apache-2.0
tags:
  - predictive-maintenance
  - anomaly-detection
  - time-series
  - tabular
  - vibration-analysis
  - bearing-fault-detection
  - nasa-ims
  - mahalanobis
  - industrial-ai
  - explainable-ai
  - numpy
  - zero-pytorch
---

# Rotating Shaft Bearing Early-Warning Model (Ledoit-Wolf Mahalanobis ZCA — NASA IMS)

A lightweight (**{model_kb} KB**), deterministic, zero-PyTorch early-warning anomaly detection and root-cause attribution model for high-frequency rotating shaft bearings, trained and verified under strict zero-leakage rules on the **NASA IMS Run-to-Failure Bearing Dataset** (Rexnord ZA-2115 double-row bearings @ 2,000 RPM).

* **Model Artifact:** Pure JSON/NumPy mathematical parameters (`model.json`) — **zero PyTorch, zero TensorFlow, zero ONNX, and zero scikit-learn pickle dependencies** at inference time.
* **CPU Speed:** `0.65 ms` core scoring (`{p['end_to_end_csv_ms']} ms` full end-to-end CSV read + preprocessing + health index + attribution) for 982 snapshots on CPU.
* **Locked Unseen Performance:** **{p['ai_lead_time_hours']} hours ({p['ai_lead_time_days']} days)** advance warning before confirmed Bearing 1 outer-race failure — **+{p['lead_time_gain_vs_static_hours']} hours (18.5x earlier)** than a traditional static 3x RMS alarm (`{p['static_lead_time_hours']} h`), with **0.0 false alarms/week** across a locked 10-day healthy control (`1,440` snapshots) and **70.98%** root-cause attribution locked onto faulty Bearing 1.
* **Full Training, EDA & Reproducibility Repository:** [{GITHUB_URL}]({GITHUB_URL})

![Champion Style-A Dashboard](figures/eval_04_champion_dashboard.png)

---

## 1. What We Built and Why

### The Industrial Problem
Conventional plant SCADA vibration monitoring relies on static broadband RMS alarm limits (e.g., ISO-style 3x healthy RMS). On rolling-element bearings, broadband RMS often remains deceptively quiet until spalling enters its final catastrophic hours — leaving reliability and maintenance teams with only 2 to 3 hours of advance notice, far too late to stage spare bearings, schedule cranes, or plan an orderly outage. Conversely, black-box deep learning models trained on raw 20 kHz waveforms are heavy to deploy in air-gapped OT environments, opaque to plant engineers, and fragile under minor accelerometer remounting shifts between runs.

### Key Engineering Decisions & Signal Physics
1. **Domain-First Signal Condensation (20 kHz Raw Waveforms -> 44 Physical Features):** Rather than feeding 20,480-sample waveforms into heavy neural networks, every 1-second 20 kHz snapshot (recorded every 10 minutes across all 9,464 files / ~5.6 GB unpacked) is distilled into **11 physical features per bearing x 4 bearings (44 features total)**: AC RMS, Peak-to-Peak, Fisher Excess Kurtosis, Crest Factor, Skewness, 3 Hann-windowed Parseval FFT energy bands (Low `10-1000 Hz`, Mid `1-4 kHz`, High `4-9.5 kHz`), and 3 Hilbert-demodulated envelope fault harmonics (`BPFO 236.4 Hz`, `BPFI 296.9 Hz`, `BSF 139.9 Hz` 1x-3x) tuned to the Rexnord ZA-2115 geometry at 2,000 RPM.
2. **Hardware DC Bias Removal & Stopped-Rig Filtering:** Raw-signal EDA revealed a `-0.094 g` DC offset in Test Set 1 versus `-0.002 g` in Sets 2 and 3, plus post-trip coast-down/stopped files (`max RMS ~ 0.001 g`) at the tail of Sets 2 and 3. Every waveform is mean-centered before feature extraction, and inference automatically excludes idle/stopped rows (`max(b1..b4_rms) < 0.02 g`).
3. **Bearing-Agnostic Shared 11-D Manifold (Solving Cross-Run Mounting Shifts):** Remounting accelerometers between NASA IMS test runs shifts per-position baselines (healthy Set 2 Bearing 3 exhibits `|Z| = 5.57` drift against a rigid 44-D channel-specific scaler). Because all four shaft positions run identical bearings — and failures occur on different positions (`B3/B4` in Set 1, `B1` in Set 2, `B3` in Set 3) — we train a **shared 11-D healthy bearing manifold** (weighted 50/50 across Set 1 X+Y and Set 3 healthy windows) and evaluate `B1-B4` symmetrically in parallel. This removes channel-index bias while preserving exact **44-feature additive root-cause attribution**.
4. **Log-Scale Physics + Symmetric ZCA Whitening:** Applying `log(max(x, 1e-10))` to the 8 positive amplitude/energy features linearizes multiplicative spectral ratios (`BPFO/BPFI`, `FFT_High/RMS^2`). Fitting Ledoit-Wolf shrinkage covariance (`shrinkage = 0.00020`) and computing the symmetric ZCA whitening matrix `W = Sigma^(-1/2)` produces closed-form per-feature squared whitened residuals `e = (W (x - mu))^2` that sum exactly to the squared Mahalanobis distance `D^2` — giving instant **Top-3 driving features (`share_pct` summing to 100%)** at every timestamp without slow KernelSHAP.
5. **Strictly Causal 0-100 Asset Health Index & Alert-Fatigue Controls:**
   * Standardized score: `z = (raw_score - {cal['p50']}) / {cal['scale']}`
   * Causal smoothing (zero look-ahead): `z_smooth = causal_EMA(z, span={cal['ema_span_steps']})` ({cal['ema_span_minutes']} min)
   * Monotonic health score: `health = clip(100 * exp(-{cal['k']} * max(0, z_smooth)), 0, 100)` (`z_alert = {cal['z_alert']}` hits `alert_threshold = {cal['alert_threshold']}`)
   * Persistence & episode grouping: requires **{cal['persistence_steps']} consecutive breached snapshots ({cal['persistence_minutes']} min)** before alerting and merges events within a **{cal['cooldown_hours']}-hour cooldown**.

![Full AC RMS Timelines](figures/eda_01_rms_timelines.png)
![Cross-Run Healthy Baselines](figures/eda_02_cross_run_baselines.png)
![Set 2 Early Physical Precursors](figures/eda_03_set2_early_physics.png)

---

## 2. Strict Zero-Leakage Split & Exhaustive 4-Model Benchmark

> **Zero-Leakage Split Guarantee:** {parity['split_guarantee']}

We benchmarked **4 unsupervised architectures** (3 single-snapshot models + 1 sequential 1D-CNN model over a causal 6-step / 60-minute trailing window) on identical splits, identical preprocessing, and identical causal calibration — all scored strictly on CPU without PyTorch:

| Model | Artifact Size | CPU Time (Set 2) | Locked Set 2 Lead *(Static {st_s2['lead_time_hours']} h)* | Early-48h Alerts | Locked 10d Control (`FA/wk` / Min H) | Ep #1 B1 Share *(True Fault)* | Tail Monotonicity (Spearman) | Val Set 3 Lead *(Static {st_s3['lead_time_hours']} h)* | Val Set 1 Lead *(Static {st_s1['lead_time_hours']} h)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Static 3x RMS (`{st['static_rms_threshold_g']:.4f} g`)** | Rule | < 0.1 ms | {st_s2['lead_time_hours']} h ({st_s2['lead_time_days']} d) | 0 | 0.000 / — | — | — | {st_s3['lead_time_hours']} h | {st_s1['lead_time_hours']} h |
| **Ledoit-Wolf Mahalanobis ZCA (JSON)** *(Winner)* | **{model_kb} KB** | **{m_mah['cpu_score_set2_ms']} ms** | **{m_mah['unseen_set2']['ai_lead_time_hours']} h (+{m_mah['unseen_set2_gain_vs_static_hours']} h)** | **0** | **0.000 / {m_mah['unseen_healthy_control_10d']['min_health']}** | **{m_mah['unseen_set2']['ep1_target_bearing_share_pct']}%** *(Top-3 all B1)* | {m_mah['unseen_set2']['monotonicity_tail_spearman']} | **{m_mah['val_set3_fail']['ai_lead_time_hours']} h** | {m_mah['val_set1x_fail']['ai_lead_time_hours']} h |
| **Causal 1D-CNN Autoencoder (ONNX)** *(Runner-Up)* | {m_cnn['artifact_kb']} KB | {m_cnn['cpu_score_set2_ms']} ms | {m_cnn['unseen_set2']['ai_lead_time_hours']} h (+{m_cnn['unseen_set2_gain_vs_static_hours']} h) | 0 | 0.000 / **{m_cnn['unseen_healthy_control_10d']['min_health']}** | {m_cnn['unseen_set2']['ep1_target_bearing_share_pct']}% *(Top-3 all B1)* | **{m_cnn['unseen_set2']['monotonicity_tail_spearman']}** | {m_cnn['val_set3_fail']['ai_lead_time_hours']} h | **{m_cnn['val_set1x_fail']['ai_lead_time_hours']} h** |
| **PCA Reconstruction (JSON)** | {m_pca['artifact_kb']} KB | {m_pca['cpu_score_set2_ms']} ms | {m_pca['unseen_set2']['ai_lead_time_hours']} h (+{m_pca['unseen_set2_gain_vs_static_hours']} h) | 0 | 0.000 / {m_pca['unseen_healthy_control_10d']['min_health']} | {m_pca['unseen_set2']['ep1_target_bearing_share_pct']}% *(B3 in Top-3)* | {m_pca['unseen_set2']['monotonicity_tail_spearman']} | {m_pca['val_set3_fail']['ai_lead_time_hours']} h | {m_pca['val_set1x_fail']['ai_lead_time_hours']} h |
| **MLP Autoencoder (ONNX)** *(Disqualified)* | {m_mlp['artifact_kb']} KB | {m_mlp['cpu_score_set2_ms']} ms | *Disqualified* *(Day-0 FA)* | **{m_mlp['unseen_set2']['early_48h_alert_steps']}** *(6 eps)* | 0.000 / {m_mlp['unseen_healthy_control_10d']['min_health']} | {m_mlp['unseen_set2']['ep1_target_bearing_share_pct']}% *(blamed B3)* | {m_mlp['unseen_set2']['monotonicity_tail_spearman']} | {m_mlp['val_set3_fail']['ai_lead_time_hours']} h | {m_mlp['val_set1x_fail']['ai_lead_time_hours']} h |

### Why Ledoit-Wolf Mahalanobis ZCA Beat the Alternatives
* **Sharpest Root-Cause Localization:** At Episode #1 onset (`{p['ai_alert_timestamp']}`), **70.98%** of total anomaly energy lands directly on faulty **Bearing 1** (`b1_rms`: 29.86%, `b1_kurtosis`: 28.39%, `b1_crest`: 9.48%) — beating Causal 1D-CNN (61.05%) and PCA (54.65%, which leaked healthy `b3_fft_mid` into Top-3).
* **Widest Threshold Stability Plateau:** Sweeping `alert_threshold` from `50.0` to `70.0` (at `persistence=3` / 30 min), Mahalanobis holds steady `45.83-46.17 h` lead time with **0 early-48h alerts** and **0.000 FA/wk**. By contrast, Causal 1D-CNN breaks at `70.0` (`8` early-48h alerts), and the nonlinear MLP Autoencoder fails on Day 0 (`21` early alerts) due to overfitting training mounting baselines despite passing the Set 3 healthy control.
* **Real Bearing Spalling Physics Captured (2 Episodes):** Episode #1 (`2004-02-17 07:52` -> `17:42`) captures initial outer-race spall initiation; vibration temporarily subsides overnight as sharp spall edges roll smooth ("self-healing" phase well-documented in NASA IMS literature); Episode #2 (`2004-02-18 05:22` -> `2004-02-19 06:02`) locks continuously through catastrophic failure.
* **Zero-Friction Deployment:** `2.62 KB` pure JSON scoring 26x faster than the 1D-CNN ONNX model (`0.65 ms` vs `16.82 ms`) with zero external runtime fragility.

![4-Model Health Index Comparison](figures/eval_01_set2_health_comparison.png)
![10-Day Healthy Control Zero False Alarms](figures/eval_02_healthy_control_10d.png)
![Root-Cause Attribution Comparison](figures/eval_03_attribution_comparison.png)
![Threshold Sensitivity Sweep](figures/eval_05_threshold_sensitivity.png)
![Multi-Run Generalization](figures/eval_06_multi_run_generalization.png)

---

## 3. Where This Model Should (and Should NOT) Be Used

### Appropriate Use Cases
1. **Predictive Maintenance Benchmarks & Live Engineering Showrooms:** Deterministic, sub-20 ms CPU early-warning replays demonstrating how multivariate vibration physics outperforms static ISO-style RMS thresholds on unseen run-to-failure data with exact per-feature root-cause attribution.
2. **Air-Gapped OT / CPU-Only Edge Reference Architecture:** A drop-in blueprint for deploying sub-5 KB pure-JSON statistical anomaly models inside Dockerized FastAPI backends, plant historians, or industrial IPCs where PyTorch/GPU stacks are unacceptable.
3. **Methodology Template for Rotating Machinery Feasibility Audits:** The exact signal-condensation + bearing-agnostic Ledoit-Wolf Mahalanobis + causal EMA pipeline transfers directly to industrial pumps, compressors, fans, blowers, and motor-driven shafts once re-fitted to the specific target machine's own healthy history.

### Out-of-Scope / Where NOT to Deploy Directly Without Re-Calibration
* **Do NOT deploy these frozen NASA IMS weights blindly onto a live factory machine.** Different machines have different shaft speeds (RPM), bearing geometries (BPFO/BPFI/BSF frequencies), loads, accelerometer sensitivities (`mV/g`), and structural transfer paths.
* **Required Path for Plant Production:** Export 30-90 days of anonymized historical vibration/process data from the target asset (covering healthy operation and any past breakdown), align fault harmonics to its exact RPM and bearing geometry, and re-fit `preprocessing.json`, `model.json`, and `calibrator.json` strictly on that asset's own healthy baseline.
* **Advisory Tool Only (Not a Safety Interlock):** Outputs an explainable `0-100` Asset Health Index for human-in-the-loop reliability engineers. Never use as a replacement for hardware vibration trip switches or safety PLC interlocks.

---

## 4. Input Schema (44 Physical Features)

Input CSVs require a `timestamp` column (`YYYY-MM-DD HH:MM:SS`, 10-minute cadence) and the 44 columns `b1_<feat>` through `b4_<feat>`:

| Column Pattern | Physical Feature | Unit | Log-Scaled | Diagnostic Role |
| :--- | :--- | :--- | :---: | :--- |
{feat_rows}
"""

    part_bottom = f"""
---

## 6. Verified Parity Contract & Included Sample Files

Running `python reference_inference.py` inside the downloaded directory verifies 100% pure-NumPy parity across all four included CSV scenarios:

| Included Sample CSV | Size | Rows | Description | Verified Result |
| :--- | :---: | :---: | :--- | :--- |
| `unseen_set2_full.csv` | {scens['full_unseen_set2']['size_kb']} KB | 982 | Locked unseen Set 2 (6.81 d, B1 outer race) | **{p['ai_lead_time_hours']} h** lead, {p['alert_episodes_count']} episodes, min health `{p['min_health_score']}` |
| `unseen_set2_onset_zoom.csv` | {scens['set2_onset_zoom']['size_kb']} KB | 433 | Focused 72 h early-warning replay (exact Ep #1 parity) | **{p['ai_lead_time_hours']} h** lead (`{p['ai_alert_timestamp']}`) |
| `unseen_healthy_control_10d.csv` | {scens['healthy_control_10d']['size_kb']} KB | 1,440 | Locked unseen 10-day healthy control (Set 3) | **0 alerts (`0.0 FA/wk`)**, min health `{p['healthy_control_10d_min_health']}` |
| `val_set3_failure_window.csv` | {scens['val_set3_failure']['size_kb']} KB | 642 | Secondary Set 3 Bearing 3 failure (4.46 d) | **{m_mah['val_set3_fail']['ai_lead_time_hours']} h** lead vs. `{st_s3['lead_time_hours']} h` static |

---

## 7. Data Attribution & License

* **Dataset:** NASA IMS Bearing Dataset — Center for Intelligent Maintenance Systems (IMS), University of Cincinnati, hosted by NASA Prognostics Center of Excellence ([NASA Open Data Portal](https://data.nasa.gov/dataset/ims-bearings)).
* **Model Weights & Code License:** Apache 2.0.
* **Author:** Arun Misra ([GitHub]({GITHUB_URL}) | [Hugging Face](https://huggingface.co/arunjmisra2273)).
"""

    return part_top + build_usage_section() + part_bottom


def main() -> None:
    if HF_DIR.exists():
        shutil.rmtree(HF_DIR)
    HF_DIR.mkdir(parents=True)
    (HF_DIR / "figures").mkdir()

    bench = json.loads((ART_DIR / "benchmark_summary.json").read_text())
    parity = json.loads((HANDOFF_DIR / "parity_sheet.json").read_text())
    feat_meta = json.loads((HANDOFF_DIR / "feature_metadata.json").read_text())
    cal = json.loads((HANDOFF_DIR / "calibrator.json").read_text())

    for fname in [
        "model.json",
        "preprocessing.json",
        "calibrator.json",
        "feature_metadata.json",
        "parity_sheet.json",
        "reference_inference.py",
    ]:
        shutil.copy2(HANDOFF_DIR / fname, HF_DIR / fname)
    shutil.copytree(HANDOFF_DIR / "unseen_test_samples", HF_DIR / "unseen_test_samples")

    for fig in sorted(FIG_DIR.glob("*.png")):
        shutil.copy2(fig, HF_DIR / "figures" / fig.name)

    card = build_model_card(bench, parity, feat_meta, cal)
    (HF_DIR / "README.md").write_text(card)

    files = [p for p in sorted(HF_DIR.rglob("*")) if p.is_file()]
    print(f"Staged {len(files)} files in {HF_DIR}/ (README.md = {len(card) / 1024:.1f} KB)")
    for p in files:
        print(f"  {p.relative_to(HF_DIR)} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()