# Rotating Shaft Bearing Early-Warning Anomaly Detection (NASA IMS - Sub-Pack 1B)

Zero-leakage, domain-first predictive maintenance benchmark and CPU-only production artifact bundle for high-frequency rotating shaft bearings (**Rexnord ZA-2115 @ 2000 RPM**, NASA IMS Run-to-Failure Dataset).

This repository documents raw 20 kHz waveform EDA, bearing-agnostic physical feature extraction, strict zero-leakage splitting, exhaustive 4-model benchmarking (**PCA Reconstruction**, **Ledoit-Wolf Mahalanobis ZCA**, **MLP Autoencoder ONNX**, and **Causal 1D-CNN Autoencoder ONNX**), threshold sensitivity analysis, and the frozen zero-PyTorch production handoff bundle (`handoff/pump_1b/`).

---

## 1. Executive Summary & Winner Selection

| Criterion | Champion: Ledoit-Wolf Mahalanobis ZCA (`model.json`) | Static 3x RMS Baseline (`0.2360 g`) | Advantage |
| :--- | :--- | :--- | :--- |
| **Locked Unseen Set 2 Lead Time** *(B1 Outer Race)* | **46.17 hours (1.92 days)** | 2.5 hours (0.1 days) | **+43.67 h (18.5x earlier)** |
| **Locked 10-Day Healthy Control False Alarms** | **0 alerts (`0.000 FA/wk`, Min Health `90.78`)** | 0 alerts | Zero alert fatigue |
| **Early-48h False Alerts on Locked Set 2** | **0 steps** across Thresholds `50-70` | 0 steps | 20-point stability plateau |
| **Root-Cause Attribution at Ep #1 Onset** | **70.98% on Bearing 1** (Top-3 all B1: `b1_rms`, `b1_kurtosis`, `b1_crest`) | Global threshold only | Exact bearing & physics isolation |
| **Production Artifact & Runtime** | **`2.89 KB` pure JSON/NumPy** (`0.65 ms` core / `15.84 ms` full CSV) | Rule only | Zero PyTorch, ONNX, or pickle risk |

![Champion Style-A Showroom Preview](reports/figures/eval_04_champion_dashboard.png)

---

## 2. Dataset Audit & Raw-Signal EDA

The NASA IMS dataset records four Rexnord ZA-2115 double-row bearings loaded radially at 6,000 lbs on a shaft spinning at 2,000 RPM (`33.33 Hz`), capturing 1-second snapshots at **20 kHz** (`20,480` samples/channel) every 10 minutes across three run-to-failure experiments (**9,464 files**, ~5.6 GB unpacked):

| Test Set | Raw Files | Active Rows | Channel Layout | Calendar Span | Confirmed Failure Mode | Rig-Off Tail Rows |
| :--- | :---: | :---: | :--- | :--- | :--- | :---: |
| **`1st_test`** | 2,156 | 2,156 | 8 ch (2 orthogonal X/Y per bearing) | 34.48 days *(24 pauses)* | Bearing 3 inner race & Bearing 4 roller element | 0 |
| **`2nd_test`** *(Locked Unseen)* | 984 | **982** | 4 ch (1 per bearing) | **6.81 days** *(0 pauses)* | **Bearing 1 outer race** (`2004-02-19 06:02:39`) | 2 (`RMS ~ 0.001 g`) |
| **`3rd_test`** *(4th_test/txt)* | 6,324 | **6,323** | 4 ch (1 per bearing) | 44.72 days *(4 pauses)* | Bearing 3 outer race (`2004-04-18 02:32:55`) | 1 (`RMS ~ 0.001 g`) |

### Key Physical Findings from EDA
1. **Hardware DC Bias Eliminated:** `1st_test` accelerometers carried a `-0.094 g` DC offset versus `-0.002 g` in `2nd_test` and `3rd_test`. Every 20,480-sample waveform is mean-centered before computing AC RMS, kurtosis, FFT bands, and Hilbert envelopes.
2. **Cross-Run Mounting Shifts Exposed Channel-Index Fragility:** Even after DC removal, remounting accelerometers between runs shifts per-position baselines (e.g., healthy `set2` Bearing 3 sits at `0.1045 g` RMS / `1.40` kurtosis vs. `0.0687 g` / `0.35` in `set3`), causing rigid 44-D channel-specific scalers to suffer `|Z| = 5.57` drift on Day 1 of healthy `set2`.
3. **Rig-Off Tail Detection:** `2nd_test` ends with two post-trip coast-down files (`rows 982-983`, `max RMS ~ 0.0015 g`) immediately after Bearing 1 trips at `2004-02-19 06:02:39`. Filtering `max(b1..b4_rms) >= 0.02 g` isolates active operating timestamps cleanly.

![Full AC RMS Timelines](reports/figures/eda_01_rms_timelines.png)
![Cross-Run Healthy Baselines](reports/figures/eda_02_cross_run_baselines.png)
![Set 2 Early Physical Precursors](reports/figures/eda_03_set2_early_physics.png)

---

## 3. Domain-First Feature Engineering & Zero-Leakage Protocol

Each 10-minute snapshot is distilled into **44 physical features** (**11 identical features x 4 bearings**), yielding downloadable CSVs under ~1 MB:

| Column Pattern | Physical Feature | Unit | Log-Scaled | Diagnostic Role |
| :--- | :--- | :--- | :---: | :--- |
| `b{1..4}_rms` | AC Vibration RMS | `g (RMS)` | Yes (`log`) | Broadband vibration energy (DC-removed) |
| `b{1..4}_p2p` | Peak-to-Peak Amplitude | `g (Peak-to-Peak)` | Yes (`log`) | Maximum shock excursion within 1s snapshot |
| `b{1..4}_kurtosis` | Excess Kurtosis (Fisher) | `dimensionless` | No | Impulsiveness / early spall impact indicator |
| `b{1..4}_crest` | Crest Factor (Peak/RMS) | `dimensionless` | No | Sharp transient impact ratio |
| `b{1..4}_skew` | Skewness | `dimensionless` | No | Waveform asymmetry |
| `b{1..4}_fft_low` | FFT Low-Band Energy | `g^2 (10-1000 Hz)` | Yes (`log`) | Shaft speed harmonics & structural band |
| `b{1..4}_fft_mid` | FFT Mid-Band Energy | `g^2 (1-4 kHz)` | Yes (`log`) | Mid-frequency bearing resonance band |
| `b{1..4}_fft_high` | FFT High-Band Energy | `g^2 (4-9.5 kHz)` | Yes (`log`) | High-frequency stress-wave / micro-spall band |
| `b{1..4}_bpfo_env` | BPFO Envelope Energy | `g^2 (Envelope 236.4 Hz 1x-3x)` | Yes (`log`) | Outer-race fault harmonics (Rexnord ZA-2115 @ 2000 RPM) |
| `b{1..4}_bpfi_env` | BPFI Envelope Energy | `g^2 (Envelope 296.9 Hz 1x-3x)` | Yes (`log`) | Inner-race fault harmonics (Rexnord ZA-2115 @ 2000 RPM) |
| `b{1..4}_bsf_env` | BSF Envelope Energy | `g^2 (Envelope 139.9 Hz 1x-3x)` | Yes (`log`) | Ball/roller spin harmonics (Rexnord ZA-2115 @ 2000 RPM) |

### Bearing-Agnostic Shared Modeling & Strict Zero-Leakage Split
> All scalers, Ledoit-Wolf covariance parameters, health calibration constants (p50, scale, z_alert, k), and static 3x RMS thresholds were fitted strictly on early healthy baselines from NASA IMS Test Sets 1 and 3; 100% of Test Set 2 (Bearing 1 outer-race run-to-failure, 982 active snapshots) and a 10-day Test Set 3 healthy control window (1,440 snapshots) were locked out prior to preprocessing, training, and calibration.

* **Train Healthy:** `set1_x` [0:862], `set1_y` [0:862], `set3` [0:2801] (50/50 Set 1 vs. Set 3 balanced) -> fits log-robust scaler, model weights, `p50`, `scale`, and Static 3x RMS threshold (`0.2360 g`).
* **Validation Healthy:** `set1_x` [862:1078], `set1_y` [862:1078], `set3` [2801:4241] (~13 days) -> calibrates `z_alert` and decay constant `k` strictly without touching failure labels.
* **Locked Unseen Test Suite (0 rows seen prior to evaluation):** 100% of `set2` (`982` rows, `6.81` days, B1 outer-race failure) + `set3` [4241:5681] (`1,440` rows, `10.03` days, zero-failure healthy control).

---

## 4. Exhaustive 4-Model Benchmark (Zero-PyTorch CPU Scoring)

All four models use the exact production `demo_engine` causal calibration pipeline (`ema_span_steps=6` / 60 min, `persistence_steps=3` / 30 min, `alert_threshold=65.0`, `cooldown_hours=6.0`) and are evaluated strictly on CPU using **NumPy** or **ONNX Runtime (2 threads)**.

| Model | Artifact Size | CPU Latency (Set 2) | Locked Set 2 Lead *(vs. Static 2.50 h)* | Early-48h Alerts | Locked 10d Control (`FA/wk` / Min H) | Ep #1 B1 Share | Tail Monotonicity (Spearman) | Val Set 3 Lead *(Static 9.83 h)* | Val Set 1 Lead *(Static 9.71 h)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Static 3x RMS (`0.2360 g`)** | - | < 0.1 ms | 2.50 h (0.10 d) | 0 | 0.000 / - | - | - | 9.83 h | 9.71 h |
| **Ledoit-Wolf Mahalanobis ZCA (JSON)** *(Winner)* | **2.62 KB** | **0.65 ms** | **46.17 h (+43.67 h)** | **0** | **0.000 / 90.78** | **70.98%** *(Top-3 all B1)* | 0.8167 | **26.33 h** | 154.23 h |
| **Causal 1D-CNN Autoencoder (ONNX)** *(Runner-Up)* | 10.17 KB | 16.82 ms | 46.00 h (+43.50 h) | **0** | **0.000 / 95.82** | 61.05% *(Top-3 all B1)* | **0.8962** | 26.17 h | **155.90 h** |
| **PCA Reconstruction (JSON)** | 3.68 KB | 0.78 ms | 46.00 h (+43.50 h) | 0 | 0.000 / 87.58 | 54.65% *(B3 in Top-3)* | 0.7975 | 26.33 h | 153.90 h |
| **MLP Autoencoder (ONNX)** *(Disqualified)* | 8.71 KB | 0.78 ms | *Disqualified* *(Day-0 FA)* | **21** *(6 eps)* | 0.000 / 87.53 | 2.09% *(misfired on B3)* | 0.8055 | 26.50 h | 119.26 h |

### Comparative Engineering Analysis
1. **Why Ledoit-Wolf Mahalanobis ZCA Wins Production:** Symmetric ZCA-whitened squared residuals preserve direct feature alignment while accounting for cross-feature correlation (`RMS`, `kurtosis`, `crest`, `FFT`, `BPFO`). At Episode #1 onset (`2004-02-17 07:52:39`), **70.98%** of total anomaly energy isolates faulty **Bearing 1** (`b1_rms` 29.86%, `b1_kurtosis` 28.39%, `b1_crest` 9.48%) versus 61.05% for 1D-CNN and 54.65% for PCA. Across the UI sensitivity slider (`alert_threshold = 50.0` to `70.0`), Mahalanobis holds a rock-solid 20-point plateau (`45.83-46.17 h` lead, 0 early alerts, `0.000 FA/wk`), whereas 1D-CNN breaks at `70.0` (`8` early alerts).
2. **Real Bearing Physics Captured (2 Episodes):** Episode #1 (`2004-02-17 07:52` -> `17:42`) captures initial outer-race spall initiation; vibration briefly eases overnight as sharp spall edges roll smooth ('self-healing' phase well-documented in IMS literature); Episode #2 (`2004-02-18 05:22` -> `2004-02-19 06:02`) locks continuously through catastrophic failure.
3. **Why the Nonlinear MLP Autoencoder Failed on Unseen Set 2:** Despite passing the 10-day healthy control from `set3` (`0.0 FA/wk`), `MLP-AE` overfit the training manifold and tripped 50 minutes into `set2` (`21` early-48h alert steps), blaming healthy Bearing 3 (`b3_bpfi_env`: 38.4%, B1 share: 2.09%). This underscores why locked cross-run testing is non-negotiable in industrial PdM.

![4-Model Health Index Comparison](reports/figures/eval_01_set2_health_comparison.png)
![10-Day Healthy Control Zero False Alarms](reports/figures/eval_02_healthy_control_10d.png)
![Root-Cause Attribution Comparison](reports/figures/eval_03_attribution_comparison.png)
![Threshold Sensitivity Sweep](reports/figures/eval_05_threshold_sensitivity.png)
![Multi-Run Generalization](reports/figures/eval_06_multi_run_generalization.png)

---

## 5. Production Handoff Bundle (`handoff/pump_1b/`)

All 7 production deliverables are frozen, verified via isolated pure-NumPy execution, and documented in [`handoff/pump_1b/HANDOFF_PARITY.md`](handoff/pump_1b/HANDOFF_PARITY.md):

```text
handoff/pump_1b/
|-- model.json                       # 2.89 KB Ledoit-Wolf Mahalanobis ZCA weights (pure JSON/NumPy)
|-- preprocessing.json               # Ordered 44 features, imputation, log + robust scaler, split guarantee
|-- calibrator.json                  # Exact demo_engine p50/scale/z_alert/k/EMA/persistence + static 3x RMS
|-- feature_metadata.json            # Exact physical units & bearing subsystem labels for all 44 columns
|-- reference_inference.py           # Standalone pure-NumPy scoring & attribution reference
|-- parity_sheet.json                # Machine-readable Docker assertion parity contract
|-- HANDOFF_PARITY.md                # Human-readable parity table & manifest scenario recommendations
`-- unseen_test_samples/
    |-- unseen_set2_full.csv         # 982 rows (453.7 KB) - Default locked unseen 6.8-day failure
    |-- unseen_set2_onset_zoom.csv   # 433 rows (200.4 KB) - Focused 72h replay (exact Ep#1 parity)
    |-- unseen_healthy_control_10d.csv # 1,440 rows (667.8 KB) - Locked 10-day healthy control (0 FA/wk)
    `-- val_set3_failure_window.csv  # 642 rows (297.0 KB) - Secondary Set 3 Bearing 3 failure
```

---

## 6. Reproducibility & Verification

```bash
# 1. Verify zero-PyTorch / pure-NumPy parity immediately (no raw 6 GB download needed)
python handoff/pump_1b/reference_inference.py

# 2. Full end-to-end reproduction (after unpacking NASA IMS.zip in data/raw/ims_unpacked/IMS/)
python scripts/01_extract_and_eda.py
python scripts/02_split_and_physics_audit.py
python scripts/03_train_and_benchmark.py
python scripts/04_evaluate_and_plot.py
python scripts/05_package_handoff.py
python scripts/06_generate_readme.py
```
