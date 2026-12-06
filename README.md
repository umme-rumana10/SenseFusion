# SenseFusion — Missing-Sensor Intelligence & Uncertainty-Aware Multimodal Fusion

SenseFusion is a multimodal sensor-intelligence prototype that detects failing or degraded sensors without oracle labels, estimates per-modality reliability, reconstructs missing modalities cross-modally with calibrated uncertainty intervals, abstains when predictive entropy is too high, and recalibrates returning sensors without ever presenting AI-inferred signals as real observations.

> **Demo Video:** `[Add Demo Video Link Here]`

---

## 1. Problem Statement
Real-world wearable and cyber-physical AI systems rarely enjoy uninterrupted sensor streams. Naively zero-filling or holding stale readings causes silent failures and overconfident misclassifications. SenseFusion explicitly separates **observed**, **degraded**, and **inferred** information, propagates uncertainty across a 3-member deep ensemble, and refuses to guess (`ABSTAIN: "cannot reliably infer"`) when remaining evidence is insufficient.

---

## 2. System Architecture

```mermaid
flowchart LR
    S["4 Continuous 50 Hz Streams<br/>(HAND 9ch, CHEST 3ch, ANKLE 9ch, HR/ECG 2ch)"] --> P1["Pass 1: SignalOnlyScorer<br/>(9 non-residual features -> w^(1))"]
    P1 --> LOO["3-Member SenseFusionNet<br/>Leave-One-Out Cross-Modal Decoders<br/>(mu_hat, logvar_hat from M \ {m})"]
    LOO --> P2["Pass 2: ResidualReliabilityScorer<br/>(+2 cross-modal residual features -> r^(2), fault_cls)"]
    P2 --> FSM["Per-Modality State Machine<br/>OBSERVED -> DEGRADED -> INFERRED -> RECALIBRATING"]
    FSM -->|"Provenance tag: observed / degraded / inferred"| ENS["Weighted Ensemble + Temp Scaling (T=1.577)<br/>+ Split-Conformal 90% Bands"]
    ENS -->|"H[p] > 1.616"| ABS["ABSTAIN ('cannot reliably infer')"]
    ENS -->|"H[p] <= 1.616"| ACT["Activity Prediction + Discounted Confidence"]
```

---

## 3. Capability Checklist (Mapped to Code & Live Demo)

| Required Capability | Implementation | Live Dashboard Demo Step |
| :--- | :--- | :--- |
| **1. Detect missing / degraded modalities** | Two-pass [`TwoPassReliabilityEstimator`](file:///C:/dev/SenseFusion/src/reliability.py) (`SignalOnly` Pass 1 → LOO residual → `Residual` Pass 2) with separate IMU and HR/ECG quality extractors | Click `Kill`, `Add Noise`, `Freeze`, or `Drift` on any modality; watch reliability $r_m$ drop and fault label update |
| **2. Estimate reliability of remaining modalities** | Separate IMU/HR MLP scorers predicting $r_m \in [0, 1]$ and 6 fault classes; reliability-weighted fusion in [`SenseFusionNet`](file:///C:/dev/SenseFusion/src/models.py) | Observe healthy sensors retaining high $r_m$ while corrupted ones are down-weighted/excluded |
| **3. Reconstruct temporary missing representation** | Leave-one-modality-out 1D decoders in [`src/models.py`](file:///C:/dev/SenseFusion/src/models.py) predicting trajectory mean $\hat{\mu}_m$ and log-variance $\log \hat{\sigma}_m^2$ strictly from $M \setminus \{m\}$ | Killed modality plot switches to **dashed red line** (AI-inferred) |
| **4. Quantify uncertainty** | 3-member deep ensemble + Validation temperature scaling + split-conformal 90% intervals in [`src/uncertainty.py`](file:///C:/dev/SenseFusion/src/uncertainty.py) | Dashed inferred line displays **shaded 90% conformal uncertainty band**; effective confidence drops visibly |
| **5. Operate without faking observation / Abstain** | Strict `observed` / `degraded` / `inferred` provenance tags in [`src/state_machine.py`](file:///C:/dev/SenseFusion/src/state_machine.py); zero-oracle `SenseFusionInferencer` + `ABSTAIN` in [`src/inference.py`](file:///C:/dev/SenseFusion/src/inference.py) | Click **Run Scripted Scenario**: kills `HAND`, degrades `CHEST`, triggers **ABSTAIN (`"cannot reliably infer"`)** under multi-sensor loss |
| **6. Recalibrate when sensor returns** | `INFERRED -> RECALIBRATING -> OBSERVED` requiring $N=3$ healthy consistent windows; drift/inconsistency flags returning sensors | Scripted scenario restores sensors → logs `RECALIBRATING` with recovery RMSE → returns to `OBSERVED` |

---

## 4. Dataset, Channel-to-Modality Mapping & Training Summary (UCI MHEALTH)

SenseFusion uses the **UCI MHEALTH (Mobile HEALTH)** dataset (`10` subjects, `12` physical activities, native **`50.0 Hz`** sampling across all sensors; null/transient class `activityID == 0` excluded):

| SenseFusion Modality | MHEALTH Location | Raw Log Columns (1-based) | Channels (`C`) | Signals |
| :--- | :--- | :---: | :---: | :--- |
| **`HAND`** | Right wrist IMU | `15–23` | `9` | `acc (x,y,z)`, `gyro (x,y,z)`, `mag (x,y,z)` |
| **`CHEST`** | Chest accelerometer | `1–3` | `3` | `acc (x,y,z)` |
| **`ANKLE`** | Left ankle IMU | `6–14` | `9` | `acc (x,y,z)`, `gyro (x,y,z)`, `mag (x,y,z)` |
| **`HR`** *(ECG / Physio)* | Chest ECG Lead 1 + causal age | `4` *(+ causal age)* | `2` | `ecg_lead1_norm` (train-only z-scored), `hr_age_sec` (seconds since last valid update; stale if `> 0.50 s`) |

*(Raw column `5`, ECG Lead 2, is unused so cross-modal physiological reconstruction predicts `1` channel: `ecg_lead1_norm`.)*

- **Subject-Wise Split & Windowing:** `2.0 s` (`100` samples @ `50 Hz`), **50% overlap** (`stride = 50`) for Train/Val/Test evaluation (`stride = 25–50` for live dashboard replay); null/transient class `0` excluded (`10,955` train / `3,370` val / `3,352` test transient windows dropped):
- **Train (`[1, 2, 3, 4, 5, 6]`):** `4,013` windows (`12/12` activities)
- **Validation (`[7, 8]`):** `1,296` windows (`12/12` activities) — used exclusively for early stopping, temperature scaling, split-conformal quantiles, and abstention threshold
- **Test (`[9, 10]`):** `1,315` windows (`666` Subject 9 + `649` Subject 10; `12/12` activities; `2,626` replay windows at `stride=25`)
- **Trained Bundle (`checkpoints/sensefusion_bundle.pt`):** `4.14 MB`, 3 ensemble members (early stopping at epoch `9`, best Val macro-F1: `0.7545`, `0.7485`, `0.7232`, total wall time `5083.44 s` on CPU).

---

## 5. Evaluation Results (from `results/*.json`, Held-Out Test Subjects 9 & 10)

All test inference runs **zero-oracle** (masks and states come strictly from `TwoPassReliabilityEstimator` and `MultimodalStateManager`), and fault scenarios use **unseen evaluation severities** (`UNSEEN_EVAL_SEVERITIES`) not used during training (`DELAY` omitted per scope cut).

### 5.1 Scenario Accuracy, Per-Subject Breakdown, Calibration & Baselines

| Scenario | SenseFusion Acc (Macro-F1) | Selective Acc (Abstain %) | Subj 9 Acc | Subj 10 Acc | Test ECE | `zero_fill` Acc | `last_hold` Acc | `linear_interp` Acc | Mean Imp. RMSE (SF vs Best Base) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `healthy` | 0.7939 (0.7533) | 0.8747 (12.0%) | 0.7688 | 0.8197 | 0.1171 | — | — | — | — |
| `dropout_HAND` | 0.8015 (0.7842) | 0.8401 (12.5%) | 0.7538 | 0.8505 | 0.1138 | 0.8076 | 0.8312 | **0.8373** | **0.8210** vs 0.8975 |
| `dropout_CHEST` | **0.8046** (0.7692) | 0.8603 (16.2%) | 0.7778 | 0.8320 | 0.1159 | 0.7620 | 0.7871 | 0.7924 | **0.9239** vs 1.0706 |
| `dropout_ANKLE` | 0.7833 (0.7679) | 0.8924 (19.5%) | 0.8453 | 0.7196 | 0.1624 | **0.9346** | 0.9171 | 0.9103 | **0.8952** vs 0.9823 |
| `dropout_HR` | 0.7871 (0.7479) | 0.8080 (3.0%) | 0.7658 | 0.8089 | 0.1038 | 0.9049 | **0.9103** | 0.9095 | 0.6329 vs **0.6312** |
| `pair_HAND_HR` | 0.7848 (0.7705) | 0.7901 (3.3%) | 0.7252 | 0.8459 | 0.0945 | 0.7802 | 0.7977 | **0.8099** | **0.7262** vs 0.7790 |
| `pair_CHEST_ANKLE` | **0.7696** (0.7546) | **0.9329** (27.5%) | 0.8423 | 0.6949 | 0.1765 | 0.5833 | 0.6289 | 0.6373 | **0.9443** vs 1.0312 |
| `pair_HAND_ANKLE` | **0.7544** (0.7622) | **0.8137** (21.2%) | 0.8288 | 0.6780 | 0.1408 | 0.5749 | 0.6342 | 0.6578 | **0.8639** vs 0.9446 |
| `noise_HAND_unseen` | 0.7954 (0.7768) | 0.8368 (12.4%) | 0.7523 | 0.8398 | 0.1073 | 0.8076 | 0.8373 | **0.8395** | **0.8209** vs 0.9268 |
| `noise_CHEST_subtle` | 0.7932 (0.7524) | 0.8694 (13.2%) | 0.7688 | 0.8182 | 0.1106 | 0.7620 | 0.8395 | **0.8464** | **0.9239** vs 1.0479 |
| `noise_HR_unseen` | 0.7878 (0.7492) | 0.8274 (5.2%) | 0.7673 | 0.8089 | 0.1120 | 0.8707 | 0.9004 | **0.9103** | 0.6329 vs **0.6312** |
| `stuck_ANKLE_unseen` | 0.7833 (0.7679) | 0.8924 (19.5%) | 0.8453 | 0.7196 | 0.1624 | **0.9346** | 0.8738 | 0.8760 | **0.8952** vs 0.9823 |
| `drift_HAND_unseen` | 0.7977 (0.7791) | 0.8399 (12.6%) | 0.7538 | 0.8428 | 0.1058 | 0.8076 | **0.8662** | 0.8646 | **0.8209** vs 0.9268 |
| `drift_HR_unseen` | 0.7878 (0.7511) | 0.8274 (5.3%) | 0.7688 | 0.8074 | 0.1147 | 0.8707 | 0.9027 | **0.9049** | 0.6329 vs **0.6312** |
| `mixed_HAND_drop_CHEST_noise` | **0.7399** (0.7260) | **0.7895** (17.3%) | 0.6892 | 0.7920 | 0.1006 | 0.6821 | 0.6449 | 0.6555 | **0.8803** vs 1.0162 |

### 5.2 Calibration, Risk-Coverage, Fault Detection & Recovery (`results/*.json`)
- **Temperature Scaling (`T = 1.5765`):** Reduced Validation ECE from `0.1308` to `0.1055`. On healthy Test (`9, 10`), uncalibrated ECE was `0.0775` and post-scaling ECE was `0.1171` (cross-subject shift: Test predictions were already slightly underconfident relative to Validation).
- **Split-Conformal 90% Interval Coverage (`alpha = 0.10`, multipliers `HAND=2.0155, CHEST=2.1490, ANKLE=1.6406, HR=1.8203`):**
  - Across most scenarios and modalities, empirical Test coverage meets or exceeds `90%` (`0.9006`–`0.9666`), but `CHEST` undercovers slightly below nominal `0.90` on `dropout_ANKLE` (`0.8852`), `stuck_ANKLE_unseen` (`0.8852`), `pair_CHEST_ANKLE` (`0.8851`), and `pair_HAND_HR` (`0.8961`):

| Scenario | `HAND` Cov | `CHEST` Cov | `ANKLE` Cov | `HR` Cov | Mean Cov |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `healthy` | 0.9363 | 0.9164 | 0.9295 | 0.9600 | 0.9356 |
| `dropout_HAND` | 0.9361 | 0.9141 | 0.9271 | 0.9606 | 0.9345 |
| `dropout_CHEST` | 0.9280 | 0.9164 | 0.9194 | 0.9560 | 0.9300 |
| `dropout_ANKLE` | 0.9437 | **0.8852** | 0.9295 | 0.9617 | 0.9300 |
| `dropout_HR` | 0.9334 | 0.9077 | 0.9260 | 0.9600 | 0.9318 |
| `pair_HAND_HR` | 0.9334 | **0.8961** | 0.9206 | 0.9605 | 0.9277 |
| `pair_CHEST_ANKLE` | 0.9365 | **0.8851** | 0.9195 | 0.9592 | 0.9251 |
| `pair_HAND_ANKLE` | 0.9433 | 0.9098 | 0.9265 | 0.9666 | 0.9366 |
| `noise_HAND_unseen` | 0.9361 | 0.9140 | 0.9275 | 0.9607 | 0.9346 |
| `noise_CHEST_subtle` | 0.9339 | 0.9164 | 0.9303 | 0.9595 | 0.9350 |
| `noise_HR_unseen` | 0.9370 | 0.9205 | 0.9340 | 0.9601 | 0.9379 |
| `stuck_ANKLE_unseen` | 0.9437 | **0.8852** | 0.9295 | 0.9617 | 0.9300 |
| `drift_HAND_unseen` | 0.9361 | 0.9153 | 0.9279 | 0.9609 | 0.9351 |
| `drift_HR_unseen` | 0.9347 | 0.9132 | 0.9306 | 0.9600 | 0.9346 |
| `mixed_HAND_drop_CHEST_noise` | 0.9283 | 0.9141 | 0.9006 | 0.9546 | 0.9244 |
- **Risk-Coverage (`results/risk_coverage.json`):** Selective accuracy rises monotonically as high-entropy samples abstain: `78.43%` (100% coverage) → `85.94%` (84.1% coverage) → `95.11%` (52.4% coverage) → `99.29%` (10.0% coverage).
- **Unseen-Severity Fault Detection (`results/detection.json`):** Binary Fault F1 = **`0.8925`**, Macro-F1 = **`0.7161`**, Mean Detection Delay = **`0.1297` windows / `0.130 s`** (`748` detected events). Per-class F1: `healthy=0.9602`, `dropout=0.9999`, `stuck=0.9991`, `noise=0.8937`, `drift=0.4440` (`P=0.3142, R=0.7561`).
- **Recovery (`results/recovery.json`):** `HAND` outage (`steps 4–10`) transitions `OBSERVED -> INFERRED -> RECALIBRATING (steps 11–12) -> OBSERVED (step 13+)`, with `mean_post_restore_rmse = 0.0708`.

### 5.3 Figures (`results/figures/`)
| Baseline Comparison Heatmap | Reliability Diagram & Conformal Coverage |
| :---: | :---: |
| ![Baseline Heatmap](results/figures/baseline_heatmap.png) | ![Reliability and Coverage](results/figures/reliability_and_coverage.png) |
| **Risk-Coverage Curve** | **Confusion Matrix (Healthy Test)** |
| ![Risk Coverage](results/figures/risk_coverage_curve.png) | ![Confusion Matrix](results/figures/confusion_matrix.png) |
| **Recovery Trajectory** | **Fault Detection F1 (Unseen Severities)** |
| ![Recovery Error](results/figures/recovery_error.png) | ![Detection F1](results/figures/detection_f1.png) |

---

## 6. How to Run

```powershell
# 1. Setup virtual environment
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Verify dataset download, splits, and subject x activity matrix
.\.venv\Scripts\python.exe scripts/data_summary.py

# 3. Run full unit & guardrail test suite (30 tests)
.\.venv\Scripts\python.exe -m pytest tests/ -v

# 4. (Optional) Re-train 3-member ensemble + 2-pass reliability + calibration
#    (A compact 4.14 MB trained bundle is already committed at checkpoints/sensefusion_bundle.pt)
.\.venv\Scripts\python.exe scripts/train.py --n-members 3 --max-epochs 10 --threads-per-worker 2

# 5. Run full zero-oracle evaluation & regenerate results/*.json + results/figures/*.png
.\.venv\Scripts\python.exe scripts/evaluate.py --split test --n-workers 4

# 6. Launch interactive Streamlit + Plotly replay dashboard
.\.venv\Scripts\streamlit.exe run app/dashboard.py
```

---

## 7. Honest Limitations & Where Baselines Win
1. **Small Val/Test Subject Counts:** Validation (`[7, 8]`) and Test (`[9, 10]`) contain **only 2 subjects each**, limiting statistical diversity for cross-subject calibration and interval generalization.
2. **Null Class Excluded & 50% Overlapping Windows:** The null/transient class (`activityID == 0`) was excluded (`10,955` train / `3,370` val / `3,352` test windows dropped), and training/validation/evaluation windows overlap by **50%** (`stride = 50` on `100`-sample `2.0 s` windows), meaning consecutive evaluation windows share 1 second of context.
3. **Simulated Failures Only:** All sensor faults (`DROPOUT`, `NOISE`, `STUCK`, `DRIFT`) are synthetically injected onto public MHEALTH streams rather than captured from real hardware sensor failures.
4. **Cross-Subject False `DRIFT` Alarms (Why Single-Fault Baselines Beat SenseFusion on 9 Scenarios):** On clean Test data, the 3-member ensemble with uniform weights `[1,1,1,1]` achieves **`92.93%`** accuracy. However, Subject `9`/`10` chest/ankle sensor placement offsets produce nonzero cross-modal residuals and causal drift scores that trigger false `DRIFT` classifications (`drift` precision `0.3142`), causing the state machine to needlessly infer healthy `CHEST`/`HAND` windows and reducing `healthy` accuracy to `79.39%`. Consequently, uniform-weight naive baselines (`zero_fill`/`last_hold`/`linear_interp`) outperform SenseFusion on single-modality faults (`dropout_ANKLE`, `dropout_HR`, `noise_HR_unseen`, `drift_HR_unseen`, `stuck_ANKLE_unseen`, `dropout_HAND`, `noise_HAND_unseen`, `drift_HAND_unseen`, and `pair_HAND_HR`), whereas SenseFusion clearly wins on multi-sensor outages (`pair_CHEST_ANKLE`, `pair_HAND_ANKLE`, `mixed_HAND_drop_CHEST_noise`) and `dropout_CHEST`.
5. **HR/ECG Reconstruction Limits:** Predicting instantaneous 50 Hz ECG waveform phase from IMU motion is physically underdetermined; LOO reconstruction RMSE (`0.6329`) matches `zero_fill` (`0.6312`, z-score mean), reflected honestly by wide uncertainty bands (`coverage = 0.9600`).
6. **Scope Cuts:** `DELAY` faults, exhaustive pairwise combinations, 5-member ensemble scaling, int8 quantization, and retrained available-modality-only classifiers were cut to meet the Dec 6 hackathon deadline.
