# Sub-Pack 1B (`pump_1b`) Production Handoff & Parity Sheet

**Winner:** Ledoit-Wolf Regularized Mahalanobis Distance (ZCA Whitening)
**Artifact:** `handoff/pump_1b/model.json` (`2.89 KB`, pure JSON/NumPy - zero PyTorch, zero ONNX, zero scikit-learn)
**Input/Output:** `(batch, 44)` `float32` -> `raw_score (batch,)` + `feature_attribution (batch, 44)`
**End-to-End CPU Latency (Full 982-Row CSV):** `15.84 ms` (model core: `0.65 ms`)

## Zero-Leakage Split Guarantee
> All scalers, Ledoit-Wolf covariance parameters, health calibration constants (p50, scale, z_alert, k), and static 3x RMS thresholds were fitted strictly on early healthy baselines from NASA IMS Test Sets 1 and 3; 100% of Test Set 2 (Bearing 1 outer-race run-to-failure, 982 active snapshots) and a 10-day Test Set 3 healthy control window (1,440 snapshots) were locked out prior to preprocessing, training, and calibration.

## Exact Docker Parity Assertions (`unseen_set2_full.csv` at Default Settings)
*(Default: `alert_threshold=65.0`, `ema_span_steps=6` / 60 min, `persistence_steps=3` / 30 min, `cooldown_hours=6.0`)*

| Assertion Field | Exact Expected Value |
| :--- | :--- |
| `rows_processed` | `982` |
| `time_span_start` | `2004-02-12 10:32:39` |
| `time_span_end` | `2004-02-19 06:02:39` |
| `min_health_score` | `0.05` |
| `median_health_score` | `83.29` |
| `alert_episodes_count` | `2` |
| `total_alert_steps` / `total_alert_minutes` | `209` steps / `2090` min |
| `false_alarms_per_week_estimate` (10-Day Control) | `0.0` (`0` steps, min health `90.78`) |
| `failure_timestamp` | `2004-02-19 06:02:39` |
| `ai_alert_timestamp` | `2004-02-17 07:52:39` |
| `ai_lead_time_hours` (`ai_lead_time_days`) | `46.17 h` (`1.92 days`) |
| `static_alarm_timestamp` | `2004-02-19 03:32:39` |
| `static_lead_time_hours` | `2.5 h` (`+43.67 h` / `18.5x` AI advantage) |
| Top-3 Driving Features at Episode #1 Onset | `b1_rms` (29.86%), `b1_kurtosis` (28.39%), `b1_crest` (9.48%) |

## Recommended `manifest.json` Scenarios
| Scenario ID | CSV File | Size | Rows | AI Lead Time | Alert Episodes |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `full_unseen_set2` *(default)* | `unseen_set2_full.csv` | 453.7 KB | 982 | 46.17 h | 2 |
| `set2_onset_zoom` | `unseen_set2_onset_zoom.csv` | 200.4 KB | 433 | 46.17 h | 2 |
| `healthy_control_10d` | `unseen_healthy_control_10d.csv` | 667.8 KB | 1440 | 0 FA/wk | 0 |
| `val_set3_failure` | `val_set3_failure_window.csv` | 297.0 KB | 642 | 26.33 h | 1 |
