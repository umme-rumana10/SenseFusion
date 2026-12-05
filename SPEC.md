# SenseFusion Technical Specification (SPEC.md)

## 1. Modalities & Channels (PAMAP2 @ 50 Hz)
After dropping invalid orientation (4 cols/IMU), temperature (1 col/IMU), and saturating ±6g acc (3 cols/IMU):
- **HAND** (`9` channels): `acc16g_x, acc16g_y, acc16g_z, gyro_x, gyro_y, gyro_z, mag_x, mag_y, mag_z`
- **CHEST** (`9` channels): same 9 channels
- **ANKLE** (`9` channels): same 9 channels
- **HR** (`2` channels):
  - `hr_bpm_norm`: causally forward-filled heart rate, z-scored with TRAIN statistics only
  - `hr_age_sec`: continuous time in seconds since last real HR measurement (`0.0` at update, ticking up by `dt` between updates, capped at `30.0 s`). HR is classified as `"stale"` when `hr_age_sec > HR_STALE_THRESHOLD_S` (calibrated against verified ~9 Hz cadence, default `0.5 s`).

## 2. Continuous Filtering, Discontinuities & Window Labeling
- **Filter Continuity:** Causal 4th-order Butterworth low-pass (`sosfilt`, `fc = 20 Hz`) + 2x decimation (`100 Hz -> 50 Hz`) is applied across continuous recording segments. Filter state is reset **only at real data discontinuities** (`dt < 0`, `dt > 0.05 s`, or IMU NaN gap `> 0.2 s` / 20 samples), **not** at `activityID` changes.
- **Short IMU Gaps:** Causal forward-fill for IMU NaN gaps `<= 0.2 s` (`<= 20` samples at 100 Hz); larger gaps break the continuous segment.
- **Window Size & Labels:** `2.0 s` (`100` samples @ 50 Hz).
  - Windows containing any `activityID == 0` (transient) sample are **dropped**.
  - Windows spanning an activity transition are **dropped** unless a single protocol activity accounts for **`>= 90%`** of samples (`>= 90/100`), in which case that majority activity is the window label.
- **Strides:**
  - Training / Validation / Offline Evaluation: `stride = 50` (`50%` overlap, `1.0 s`).
  - Dashboard Live Replay only: configurable `stride` in `[25, 50]` (default `25` = `0.5 s` step).

## 3. Subject-Wise Split
- **Train:** `101, 103, 104, 107, 109`
- **Validation:** `102, 105` (model selection, temperature scaling, split-conformal calibration, abstention threshold)
- **Test:** `106, 108` (held-out; reported per subject and averaged)

## 4. Failure Injection & Zero-Oracle Inference Boundary
- **Injection Point (`src/failures.py`):** Runs **after train-only normalization on continuous 50 Hz streams and before windowing** — identical in training, offline evaluation, and dashboard live replay.
  - *Rationale:* Normalizing first puts `acc`, `gyro`, `mag`, and `hr_bpm` on comparable unit-variance scales so SNR, drift bias rates, and zero-dropout flatlines behave consistently across all 28 signal channels.
- **Outputs:** Corrupted continuous stream + per-sample `fault_type` and `severity` arrays + `FailureEvent(modality, failure_type, onset, duration, severity, params)` records.
- **HR Quality Features:** Because HR updates at ~9 Hz (naturally repeating values between samples), HR uses dedicated quality features (`hr_age_mean`, `hr_age_max`, `hr_stale_frac`, update cadence, physiological range check, drift z-score, NaN ratio, cross-modal residual) rather than IMU flatline/repeated-value logic.
- **Zero-Oracle Inference Rule:** Ground-truth failure labels and `FailureEvent` metadata are used **only** for training the reliability scorer and computing offline evaluation metrics (detection F1, detection delay, recovery error). At inference, evaluation, and dashboard runtime (`src/inference.py`, `src/state_machine.py`), modality masks, reliability weights, and FSM states are derived **solely** from the two-pass reliability scorer and causal state machine.

## 5. Breaking the Reliability–Reconstruction Circularity (Two-Pass Architecture)
Because the Pass-2 reliability scorer uses cross-modal reconstruction residuals while cross-modal reconstruction depends on reliability-weighted fusion, we break the circular dependency in two explicit passes:
1. **Pass 1 (Signal-Intrinsic Reliability):** A dedicated `SignalOnlyScorer` inspects strictly **non-residual** features (9 IMU features / 10 HR features: variance, flatline/age, HF spectral noise, spikes, causal drift z-score, NaN ratio, etc.) to emit initial reliabilities $r^{(1)} \in [0, 1]^4$ and initial fusion weights $w^{(1)}$. This blocks dead or severely noisy modalities *before* any cross-modal reconstruction runs.
2. **Cross-Modal Reconstruction:** `SenseFusionNet` uses $w^{(1)}$ to compute leave-one-out reconstructions $\hat{\mu}_{\setminus m}, \hat{\sigma}_{\setminus m}$ for each modality $m$ from $M \setminus \{m\}$.
3. **Pass 2 (Residual-Aware Reliability & Final Fusion):** Cross-modal residuals $(x_m - \hat{\mu}_{\setminus m})$ and normalized residuals $|x_m - \hat{\mu}_{\setminus m}| / \hat{\sigma}_{\setminus m}$ are appended to form the full 11-feature vector fed to `ReliabilityScorer`, yielding refined reliabilities $r^{(2)}$, 6-class failure predictions, and final fusion weights $w^{(2)}$ for classification.

## 6. Model & Loss Weights (M2 Target)
- Latent size `d = 64` per modality + learned modality embeddings.
- Loss: `L = L_ce + 0.5 * L_nll + 0.1 * L_cons`.

## 7. State Machine, Provenance & Detection Metrics (`src/state_machine.py`, `src/inference.py`)
- Per-modality FSM states: `OBSERVED -> DEGRADED -> INFERRED -> RECALIBRATING -> OBSERVED` with $N$-window hysteresis (`N_degrade = 2`, `N_fail = 2`, `N_recover = 3`) to prevent flapping.
- Every emitted modality stream/window carries explicit provenance: `observed`, `degraded`, or `inferred`. Reconstructed values are never tagged or stored as `observed`.
- **Detection Metrics:** Report per-fault precision/recall/F1 and **detection delay** (windows / seconds from true failure `onset` to first non-`OBSERVED` state or non-`HEALTHY` prediction).

## 8. Dataset Loader Isolation (PAMAP2 / MHEALTH Fallback)
All dataset-specific file paths, subject IDs, activity mappings, and raw channel indices are isolated inside `src/data.py` (`load_raw_subject`, `PROTOCOL_ACTIVITY_MAP`, `HAND_COLS`/`CHEST_COLS`/`ANKLE_COLS`, `extract_subject_continuous_segments`). Switching to MHEALTH requires changing only the raw parser and channel map in `src/data.py`.
