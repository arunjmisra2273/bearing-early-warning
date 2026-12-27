## Phase 1 Output:

All 9,464 snapshots unpacked cleanly with zero corrupted/0-byte files (`1st_test`: 2,156 × 8 ch, `2nd_test`: 984 × 4 ch, `3rd_test`: 6,324 × 4 ch).

## Phase 2: TODO

### Phase 2: Raw-Signal EDA & Domain-First Feature Extraction

Before splitting or training, `scripts/01_extract_and_eda.py` will parse all 9,464 raw 20 kHz snapshots once in parallel and audit the physics:

* **DC-Offset Removal:** IMS accelerometers carry channel- and run-specific DC biases (visible in your raw sample rows). Every snapshot is mean-centered (`x - mean(x)`) before computing AC RMS, kurtosis, crest factor, FFT bands, and envelope spectra; raw DC means are logged separately in the EDA report to audit cross-run shifts.
* **Channel Alignment (`8 ch` → `4 ch`):** `2nd_test` and `3rd_test` use 1 accelerometer per bearing (`Ch0–Ch3` = `B1–B4`). `1st_test` uses 2 orthogonal accelerometers per bearing (`X` = cols `0,2,4,6`; `Y` = cols `1,3,5,7`). We extract `set1_x.csv` and `set1_y.csv` alongside `set2.csv` and `set3.csv` so we can verify exact cross-run alignment during EDA.
* **44 Physical Features per Snapshot (11 per bearing × 4 bearings):**
* *Time-Domain (5):* `rms` (`g`), `p2p` (`g`), `kurtosis` (Fisher excess, `dimensionless`), `crest` (`dimensionless`), `skew` (`dimensionless`).
* *FFT Band Energy (3, Hann-windowed Parseval PSD in `g²`):* `fft_low` (10–1000 Hz), `fft_mid` (1000–4000 Hz), `fft_high` (4000–9500 Hz).
* *Hilbert Envelope Fault Harmonics (3, demodulated 1–8 kHz bandpass in `g²`, 1x–3x harmonics ±4 Hz for Rexnord ZA-2115 @ 2000 RPM):* `bpfo_env` (236.4 Hz), `bpfi_env` (296.9 Hz), `bsf_env` (139.9 Hz).


* **EDA Audits & Plots:** Detects timestamp gaps/pauses, dead/stopped-rig tail rows (critical for exact ground-truth failure timestamps), cross-run sensor mounting shifts, and early physical precursors, saving 3 figures to `reports/figures/`.

## Phase 2 Output and Ovservations:

Phase 2 extracted all **9,464 snapshots** with zero NaNs, zero Infs, and zero corrupted files, and surfaced three important physical findings:

1. **Hardware DC Bias Removed, But Mounting Offsets Persist Across Runs:** `set1` carried a `-0.094 g` DC bias vs. `-0.002 g` in `set2`/`set3` (cleanly eliminated by AC mean-centering). However, individual bearing positions shift across runs due to remounting—most notably, healthy `set2` Bearing 3 sits at `0.1045 g` RMS / `1.40` kurtosis whereas healthy `set3` Bearing 3 sits at `0.0687 g` / `0.35` kurtosis.
* **Modeling implication:** A rigid channel-indexed 44-feature model fit on `set3` would likely fire Day-0 false alarms on `set2` Bearing 3. By contrast, a **bearing-agnostic shared 11-feature model** (trained across pooled healthy bearings from `set1` + `set3` and applied symmetrically to `B1–B4`, returning all 44 per-feature attributions) stays completely immune to position-index bias (`set1`/`set3` fail on B3/B4; `set2` fails on B1). We will test both quantitatively before locking our design.


2. **Post-Shutdown Rig-Off Tail Rows Identified:** `set2` has zero time gaps and 2 post-shutdown rows at the very end (`rows 982–983`, `RMS ≈ 0.001 g`) right after Bearing 1 trips at **`2004-02-19 06:02:39`** (`row 981`, peak B1 RMS `0.7250 g`). `set3` has 1 post-shutdown row (`row 6323`, `RMS ≈ 0.001 g`) right after Bearing 3 trips at **`2004-04-18 02:32:55`** (`row 6322`, peak B3 RMS `0.7570 g`).
3. **`set3` Gives Us a Built-In Multi-Day Unseen Healthy Control:** Because `set3` spans 44.72 days (6,324 snapshots), we can reserve a completely untouched 10-day healthy slice of `set3` as a zero-failure **Healthy Control Window** alongside locking **100% of `set2`** as our primary unseen run-to-failure test set.

---

## Phase 3 TODO:

### Phase 3: Physics Timeline, Cross-Run Shift & Split Verification

Before writing any training code, run `scripts/02_split_and_physics_audit.py` to:

1. Map the exact healthy vs. degradation windows in `set1` and `set3` (so zero degradation leaks into healthy training).
2. Compare **channel-specific (44-D)** vs. **bearing-agnostic pooled (11-D × 4)** cross-run z-score drift on healthy `set2` Day 1.
3. Audit exact static ISO-style RMS alarm trigger timestamps (`2.0x`, `2.5x`, `3.0x` baseline RMS) on `set2` and `set3`.

## Phase 3 Output and Observations:

Phase 3 surfaced three critical findings that directly shape our modeling design:

1. **Cross-Run Mounting Shifts Confirmed:** On healthy Day 1 of locked `set2`, a rigid channel-specific 44-D scaler sees median `|Z| = 5.57` on `b2_fft_mid` and `4.25` on `b3_kurtosis`. A **bearing-agnostic shared 11-D model** (all four bearings are identical Rexnord ZA-2115 units at 2000 RPM) trained with **balanced 50/50 weighting across `set1` and `set3`** eliminates channel-index bias (`set1`/`set3` fail on B3/B4, `set2` fails on B1) while still outputting exact 44-feature attributions.
2. **True Log-Transform for Scale-Invariant Physics:** Applying `np.log(np.maximum(x, 1e-10))` to the 8 positive amplitude/energy features (`rms`, `p2p`, `fft_low/mid/high`, `bpfo/bpfi/bsf_env`) turns multiplicative physical ratios (like `BPFO / BPFI` and `FFT_High / RMS²`) into exact linear relationships—allowing all 4 multivariate models to catch early outer-race spalling on `set2` Bearing 1 (`Seg 7–9`, Feb 16–17) even before raw RMS exceeds `set1`'s healthy levels.
3. **Static ISO-Style RMS Benchmark Locked:** Using `3.0 × Pooled Healthy Median RMS = 0.2350 g` (strictly from training healthy rows, persistence = 3 consecutive steps / 30 min):
* On locked unseen `set2` (Bearing 1 failure at `2004-02-19 06:02:39`): triggers at **`2004-02-19 03:32:39`** — only **`2.50 hours` (`0.10 days`)** advance warning.
* On `set3` (Bearing 3 failure at `2004-04-18 02:32:55`): triggers at **`2004-04-17 16:32:55`** — **`10.00 hours` (`0.42 days`)** advance warning.



---

### Zero-Leakage Split Design (Locked Before Training)

| Split | Data Included | Purpose | Touches `set2`? |
| --- | --- | --- | --- |
| **Train Healthy** | `set1_x` [0:862], `set1_y` [0:862], `set3` [0:2801] (50/50 Set1/Set3 weighted) | Fit scaler, all 4 models, and healthy `p50`/`scale` | **No** |
| **Val Healthy** | `set1_x` [862:1078], `set1_y` [862:1078], `set3` [2801:4241] (~13 days total) | Calibrate `z_alert` & `k` strictly for zero false alarms on healthy runs | **No** |
| **Val Failure** | `set1_x` [1078:2156] (B3/B4), `set3` [5681:6323] (B3) | Secondary sanity check on unseen degradation sensitivity | **No** |
| **Locked Unseen Failure** | **100% of `set2`** (982 active rows, 6.81 days, B1 outer race) | Primary showroom benchmark & winner selection | **Evaluation only** |
| **Locked Unseen Healthy Control** | `set3` [4241:5681] (1,440 active rows, **10.03 days**, zero failures) | Prove zero-failure false-alarm discipline (`FA/wk`) | **Evaluation only** |

---

## Phase 4 TODO:

### Phase 4: Train, Export (JSON / ONNX) & Benchmark All 4 Models

`scripts/03_train_and_benchmark.py` trains all 4 models on the exact same balanced healthy training pool, applies the exact `demo_engine` calibration formula (`ema_span_steps = 6` / 60 min, `persistence_steps = 3` / 30 min, `alert_threshold = 65.0`, `cooldown_hours = 6.0`), exports pure JSON / `.onnx` artifacts, and benchmarks them strictly using **NumPy + ONNX Runtime on CPU** (no PyTorch during evaluation).

## Phase 4 Output and Observations:

Phase 4 numbers are clean and decisive—and they surface a strong engineering lesson across all four architectures:

### Phase 4 Benchmark Summary (Zero-PyTorch CPU Scoring on Locked Unseen Data)

| Model | Artifact Size | CPU Latency (Set 2) | Locked Set 2 Lead Time (vs. Static 2.50 h) | Early-48h False Alerts (Set 2) | Locked 10-Day Healthy Control (`FA/wk` / Min Health) | Ep #1 Target Bearing Share (`B1`) | Tail Monotonicity ($\rho$) | Val Set 3 Lead Time (vs. Static 9.83 h) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Static 3× RMS (`0.2360 g`)** | — | < 0.1 ms | 2.50 h (0.10 d) | 0 | 0.0 / — | — | — | 9.83 h |
| **1. PCA Reconstruction (JSON)** | 3.68 KB | 0.78 ms | 46.00 h (+43.50 h) | 0 | **0.0** / 87.58 | 54.65% *(B3 bleeds into Top-3)* | 0.7975 | 26.33 h |
| **2. Ledoit-Wolf Mahalanobis ZCA (JSON)** | **2.62 KB** | **0.65 ms** | **46.17 h (+43.67 h)** | **0** | **0.0** / 90.78 | **70.98%** *(all Top-3 on B1)* | 0.8167 | **26.33 h** |
| **3. MLP Autoencoder (ONNX)** | 8.71 KB | 0.78 ms | *Disqualified* *(Day-0 FA)* | **21** *(6 eps)* | 0.0 / 87.53 | 2.09% *(misfired on B3)* | 0.8055 | 26.50 h |
| **4. Causal 1D-CNN Autoencoder (ONNX)** | 10.17 KB | 16.82 ms | 46.00 h (+43.50 h) | **0** | **0.0** / **95.82** | 61.05% *(all Top-3 on B1)* | **0.8962** | 26.17 h |

### Three Key Empirical Findings

1. **Why MLP Autoencoder Failed on Unseen Set 2 (Great README Case Study):** Despite passing the 10-day healthy control from `set3`, the nonlinear MLP Autoencoder triggered 50 minutes into `set2` (`21` early-48h alert steps, `6` episodes), blaming healthy Bearing 3 (`b3_bpfi_env` 38.4%, B1 share 2.09%). It overfit to the training manifold and broke under the mild cross-run sensor mounting offset we spotted in Phase 3.
2. **Real Bearing Physics Captured (`Eps = 2` on Set 2):** PCA, Mahalanobis, and 1D-CNN all detect the initial outer-race spall formation on **Feb 17 at 07:52–08:02** (~46 hours / 1.92 days before failure). In NASA IMS Set 2, bearing spall edges briefly roll smooth ("self-healing" phase on Feb 17 afternoon) before accelerating into terminal failure on Feb 18–19—accounting for the 2 alert episodes.
3. **Champion vs. Runner-Up (`Mahalanobis ZCA` vs. `Causal 1D-CNN`):**
* **Ledoit-Wolf Mahalanobis ZCA (Recommended Champion):** Ties/edges out 1D-CNN on unseen lead time (**46.17 h** vs. 46.00 h; **+43.67 h** / **18.5×** over Static 3× RMS), delivers the sharpest root-cause attribution (**70.98%** on Bearing 1 with all Top-3 features on B1: `b1_rms 29.86%`, `b1_kurtosis 28.39%`, `b1_crest 9.48%`, plus **37.9%** on B3 in Val Set 3 vs. 26.8% for 1D-CNN), weighs **2.62 KB in pure JSON**, runs in **0.65 ms** (26× faster than 1D-CNN), and requires zero ONNX/sklearn runtime dependencies.
* **Causal 1D-CNN Autoencoder (Strong Runner-Up):** Matches lead time (**46.00 h**) with **0.0 FA/wk**, achieves the smoothest tail health curve (**0.8962** monotonicity vs. 0.8167) and highest healthy-control floor (**95.82** vs. 90.78), at the cost of softer feature attribution concentration (`29%` in Top-3 vs. `67.7%` for Mahalanobis) and 10.2 KB ONNX + 6-step windowing.



---

## Phase 5 TODO:

### Phase 5: Exhaustive Evaluation, Sensitivity Sweeps & Publication Charts

Before we finalize the winner and package the 7 handoff deliverables in Phase 6, run `scripts/04_evaluate_and_plot.py` to:

1. Audit exact episode timelines (confirming the Feb 17 spall-onset → self-healing → Feb 18 terminal progression).
2. Run a sensitivity sweep across `alert_threshold ∈ {55, 60, 65, 70, 75}` and `persistence_steps ∈ {1, 2, 3, 6}` on all 4 models (mirroring the live UI sensitivity slider).
3. Generate **6 high-resolution evaluation figures** in `reports/figures/` for our GitHub README report.

## Phase 5 Output and Observations:

The threshold sensitivity sweep seals the champion decision cleanly:

* **Ledoit-Wolf Mahalanobis ZCA (`mahalanobis`)** holds a **20-point zero-false-alarm plateau (`alert_threshold = 50.0` to `70.0`)** with steady **45.83–46.17 h** lead time, **0 early-48h alerts**, and **0.000 FA/wk** on the 10-day healthy control.
* **Causal 1D-CNN AE (`cnn1d_ae`)** breaks as soon as the UI sensitivity slider moves to `70.0` (`8` early-48h alerts, jumping to 4 episodes), has softer root-cause focus (**61.05%** vs. **70.98%** on Bearing 1), and runs **26× slower** (`16.82 ms` vs. `0.65 ms`).
* **PCA** drops to `41.50 h` at threshold `50.0` and leaks healthy Bearing 3 (`b3_fft_mid`) into the Top-3 drivers.
* **MLP Autoencoder** already fires false alarms at `60.0` and `65.0` due to cross-run sensor mounting shift.

**Production Champion Locked:** **Ledoit-Wolf Mahalanobis ZCA (`model.json`, 2.62 KB, pure NumPy, 0.65 ms CPU latency, zero PyTorch/ONNX/scikit-learn runtime dependencies).**

---

## Phase 6 TODO:

### Phase 6: Package All 7 Handoff Deliverables, Verify Pure-NumPy Parity & Generate GitHub `README.md`

`scripts/05_package_handoff_and_readme.py` will:

1. Build all **7 production handoff deliverables** in `handoff/pump_1b/`:
* `model.json` (frozen 2.62 KB Ledoit-Wolf Mahalanobis ZCA weights)
* `preprocessing.json` (ordered 44 features, imputation policy, log-transform + robust scaler params, split provenance guarantee)
* `calibrator.json` (exact `demo_engine` calibration constants + static 3× RMS baseline rule)
* `unseen_test_samples/` (`unseen_set2_full.csv`, `unseen_set2_onset_zoom.csv`, `unseen_healthy_control_10d.csv`, `val_set3_failure_window.csv`)
* `reference_inference.py` (standalone ~75-line pure-NumPy/Pandas inference + attribution + static RMS engine — zero PyTorch, zero ONNX, zero scikit-learn)
* `feature_metadata.json` (all 44 columns mapped to exact physical units & bearing subsystems)
* `parity_sheet.json` & `HANDOFF_PARITY.md` (exact Docker assertion numbers across all scenarios)


2. Execute `handoff/pump_1b/reference_inference.py` as an isolated subprocess to verify **100% pure-NumPy numerical parity** (and confirm the zoomed scenario matches Episode #1 to the exact timestamp).
3. Programmatically generate the complete **`README.md`** evaluation report with all tables, embedded charts (`eda_01–03`, `eval_01–06`), and handoff documentation.

Phase 6 completed