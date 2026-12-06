# SenseFusion Technical Specification (SPEC.md)

## 1. Dataset & Exact Channel-to-Modality Mapping (UCI MHEALTH @ 50 Hz)
SenseFusion uses the **UCI MHEALTH (Mobile HEALTH)** dataset: `10` subjects (`1–10`), native **`50 Hz`** sampling across all sensors, `12` physical activities (`1–12`; null/transient `activityID == 0` excluded), `24` raw columns per `.log` file (`23` sensor channels + `1` label):

| SenseFusion Modality | MHEALTH Source Location | Raw Columns (1-based) | Channels (`C`) | Channel Details |
| :--- | :--- | :---: | :---: | :--- |
| **`HAND`** | Right wrist IMU | `15–23` | `9` | `acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z, mag_x, mag_y, mag_z` |
| **`CHEST`** | Chest accelerometer | `1–3` | `3` | `acc_x, acc_y, acc_z` |
| **`ANKLE`** | Left ankle IMU | `6–14` | `9` | `acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z, mag_x, mag_y, mag_z` |
| **`HR`** *(Physiological / ECG)* | Chest 2-lead ECG (Lead 1) + causal age | `4` *(+ synthetic age)* | `2` | `ecg_lead1_norm` (z-scored with TRAIN stats), `hr_age_sec` (seconds since last valid sample; `0.0` at native 50 Hz, advances causally during `DROPOUT`/`STUCK`/`DELAY`; stale threshold `> 0.50 s`) |

*(Raw column `5`, ECG Lead 2, is unused so cross-modal physiological reconstruction targets `1` channel: `ecg_lead1_norm`.)*

## 2. Continuous Filtering, Discontinuities & Window Labeling
- **Filter Continuity:** Causal 4th-order Butterworth low-pass (`sosfilt`, `fc = 20 Hz`) is applied across continuous `50 Hz` recording segments. Filter state resets **only at real data discontinuities** (`dt < 0`, `dt > 0.05 s`, or IMU NaN gap `> 0.2 s` / `10` samples), **not** at `activityID` changes.
- **Short IMU Gaps:** Causal forward-fill for IMU NaN gaps `<= 0.2 s` (`<= 10` samples at `50 Hz`); larger gaps break the continuous segment.
- **Window Size & Labels:** `2.0 s` (`100` samples @ `50 Hz`).
  - Windows containing any `activityID == 0` (null/transient) sample are **dropped**.
  - Windows spanning an activity transition are **dropped** unless a single valid activity accounts for **`>= 90%`** of samples (`>= 90/100`), in which case that majority activity is the window label.
- **Strides:**
  - Training / Validation / Offline Evaluation: `stride = 50` (**50% overlap**, `1.0 s`).
  - Dashboard Live Replay only: configurable `stride` in `[25, 50]` (default `25` = `0.5 s` step).

## 3. Subject-Wise Split
- **Train (`6` subjects):** `1, 2, 3, 4, 5, 6` (`4,013` windows, `12/12` activities)
- **Validation (`2` subjects):** `7, 8` (`1,296` windows, `12/12` activities — model selection, temperature scaling, split-conformal calibration, abstention threshold)
- **Test (`2` subjects):** `9, 10` (`1,315` windows, `12/12` activities — held-out evaluation reported per subject and averaged)

## 4. Failure Injection & Zero-Oracle Inference Boundary
- **Injection Point (`src/failures.py`):** Runs **after train-only normalization on continuous 50 Hz streams and before windowing** — identical in training, offline evaluation, and dashboard live replay.
  - *Rationale:* Normalizing first puts `acc`, `gyro`, `mag`, and `ECG lead 1` on comparable unit-variance scales so SNR, drift bias rates, and zero-dropout flatlines behave consistently across all `22` signal channels.
- **Outputs:** Corrupted continuous stream + per-sample `fault_type` and `severity` arrays + `FailureEvent(modality, failure_type, onset, duration, severity, params)` records.
- **Physiological (`HR`/`ECG`) Quality Features:** `HR` uses dedicated quality features (`age_mean`, `age_max`, `stale_frac`, `age_slope`, signal variance, slow `> 3 Hz` noise ratio, out-of-range fraction, causal drift z-score, cross-modal residual) rather than IMU flatline/repeated-value logic.
- **Zero-Oracle Inference Rule:** Ground-truth failure labels and `FailureEvent` metadata are used **only** for training the reliability scorer and computing offline evaluation metrics (detection F1, detection delay, recovery error). At inference, evaluation, and dashboard runtime (`src/inference.py`, `src/state_machine.py`), modality masks, reliability weights, and FSM states are derived **solely** from the two-pass reliability scorer and causal state machine.

## 5. Breaking the Reliability–Reconstruction Circularity (Two-Pass Architecture)
1. **Pass 1 (Signal-Intrinsic Reliability):** `SignalOnlyScorer` inspects strictly **non-residual** features (`9` IMU features / `9` HR features) to emit initial reliabilities $r^{(1)} \in [0, 1]^4$ and initial fusion weights $w^{(1)}$. Dead or severely noisy modalities are down-weighted/excluded *before* any cross-modal reconstruction runs.
2. **Cross-Modal Reconstruction:** `SenseFusionNet` uses $w^{(1)}$ to compute leave-one-out reconstructions $\hat{\mu}_{\setminus m}, \hat{\sigma}_{\setminus m}$ for each modality $m$ from $M \setminus \{m\}$.
3. **Pass 2 (Residual-Aware Reliability & Final Fusion):** Cross-modal RMS and z-normalized residuals are appended (`11` features total) and passed to `ReliabilityScorer`, yielding refined reliabilities $r^{(2)}$, 6-class fault predictions, and final fusion weights $w^{(2)}$.

## 6. Model & Loss Weights
- Latent size `d = 64` per modality + learned modality embeddings (`GroupNorm` encoders/decoders for deterministic `B=1` streaming).
- Loss: `L = L_ce + 0.5 * L_nll + 0.1 * L_cons`.

## 7. State Machine, Provenance & Detection Metrics (`src/state_machine.py`, `src/inference.py`)
- Per-modality FSM states: `OBSERVED -> DEGRADED -> INFERRED -> RECALIBRATING -> OBSERVED` with $N$-window hysteresis (`N_degrade = 2`, `N_fail = 2`, `N_recover = 3`) to prevent flapping.
- Every emitted modality stream/window carries explicit provenance: `observed`, `degraded`, or `inferred`. Reconstructed values are never tagged or stored as `observed`.
- **Detection Metrics:** Report per-fault precision/recall/F1 and **detection delay** (windows / seconds from true failure `onset` to first non-`HEALTHY` prediction).

## 8. Dataset Loader Isolation
All dataset-specific file paths, subject IDs, activity mappings, and raw channel indices are isolated inside `src/data.py` (`load_raw_subject`, `PROTOCOL_ACTIVITY_MAP`, `HAND_COLS`/`CHEST_COLS`/`ANKLE_COLS`/`COL_HR`, `extract_subject_continuous_segments`).
