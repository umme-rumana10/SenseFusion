# SenseFusion — Missing-Sensor Intelligence & Uncertainty-Aware Multimodal Fusion

SenseFusion is a multimodal sensor-intelligence prototype that detects failing or degraded sensors without oracle labels, estimates per-modality reliability, reconstructs missing modalities cross-modally with calibrated uncertainty intervals, abstains when predictive entropy is too high, and recalibrates returning sensors without ever presenting AI-inferred signals as real observations.

> **Demo Video:** `[Add Demo Video Link Here]`

---

## 1. Problem Statement
Real-world wearable and cyber-physical AI systems rarely enjoy uninterrupted sensor streams. Naively zero-filling or holding stale readings causes silent failures and overconfident misclassifications. SenseFusion explicitly separates **observed**, **degraded**, and **inferred** information, propagates uncertainty across a 3-member deep ensemble, and refuses to guess (`ABSTAIN: "cannot reliably infer"`) when remaining evidence is insufficient.

---

## Results at a Glance (Held-Out Test Subjects 9 & 10, `results/*.json`)

| Metric / Aspect | Outcome | Notes |
| :--- | :--- | :--- |
| **Healthy Test Accuracy** | **`0.8700`** (Macro-F1 **`0.8431`**) | Selective accuracy **`0.9307`** (`10.0%` abstention); Subject 9: `0.8514`, Subject 10: `0.8891` |
| **vs. Oracle Baselines** | **Wins `6 / 14`** fault scenarios; **Loses `8 / 14`** | Strongest on multi-sensor/chest outages (`pair_CHEST_ANKLE` `0.7894` vs `0.6388`, `pair_HAND_ANKLE` `0.7901` vs `0.6586`); **baselines receive oracle failure identity** (`faulted_mods`) and `linear_interp` is non-causal |
| **Event-Level Fault Detection** | **`2,423 / 2,806`** overlapping events detected (`383` unflagged) | Event recall: **`dropout` `100.0%`**, **`stuck` `100.0%`**, **`noise` `73.6%`**, **`drift` `49.4%`** (unseen severities; `6,005` raw events fell solely in dropped `activityID == 0` gaps) |
| **Risk-Coverage (Abstention)** | **`83.59%`** (`100%` cov) → **`99.65%`** (`10.0%` cov) | Monotonically improving accuracy as high-entropy windows abstain |
| **90% Conformal Coverage** | **`92.46%–93.66%`** scenario mean | Nominal or above on `HAND`/`ANKLE`/`HR`; `CHEST` slightly undercovers (`0.8853–0.8961`) in 4 scenarios |
| **Calibration (ECE)** | Val `0.0734 → 0.0564`; **Test `0.0775 → 0.1267` (worsened)** | Temperature scaling (`T = 1.4749`) reduced Val ECE but made Test more underconfident |

---

## 2. System Architecture

```mermaid
flowchart LR
    S["4 Continuous 50 Hz Streams<br/>(HAND 9ch, CHEST 3ch, ANKLE 9ch, HR/ECG 2ch)"] --> P1["Pass 1: SignalOnlyScorer<br/>(9 non-residual features -> w^(1))"]
    P1 --> LOO["3-Member SenseFusionNet<br/>Leave-One-Out Cross-Modal Decoders<br/>(mu_hat, logvar_hat from M \ {m})"]
    LOO --> P2["Pass 2: ResidualReliabilityScorer<br/>(+2 cross-modal residual features -> r^(2), fault_cls)"]
    P2 --> FSM["Per-Modality State Machine<br/>OBSERVED -> DEGRADED -> INFERRED -> RECALIBRATING"]
    FSM -->|"Provenance tag: observed / degraded / inferred"| ENS["Weighted Ensemble + Temp Scaling (T=1.475)<br/>+ Split-Conformal 90% Bands"]
    ENS -->|"H[p] > 1.584"| ABS["ABSTAIN ('cannot reliably infer')"]
    ENS -->|"H[p] <= 1.584"| ACT["Activity Prediction + Discounted Confidence"]
```

---

## 3. Capability Checklist (Mapped to Features & Live Demo)

| Required Capability | Implementation Feature | Live Dashboard Demo Step |
| :--- | :--- | :--- |
| **1. Detect missing / degraded modalities** | Two-pass [`TwoPassReliabilityEstimator`](src/reliability.py) (`SignalOnly` Pass 1 → LOO residual → `Residual` Pass 2) with separate IMU and HR/ECG quality extractors | Click `Kill`, `Add Noise`, `Freeze`, or `Drift` on any modality; watch reliability $r_m$ drop and fault label update |
| **2. Estimate reliability of remaining modalities** | Separate IMU/HR MLP scorers predicting $r_m \in [0, 1]$ and 6 fault classes; reliability-weighted fusion in [`SenseFusionNet`](src/models.py) | Observe healthy sensors retaining high $r_m$ while corrupted ones are down-weighted (`DEGRADED`) or masked (`INFERRED`) |
| **3. Reconstruct temporary missing representation** | Leave-one-modality-out 1D decoders in [`src/models.py`](src/models.py) predicting trajectory mean $\hat{\mu}_m$ and log-variance $\log \hat{\sigma}_m^2$ strictly from $M \setminus \{m\}$ | Killed modality plot switches to **dashed red line** (AI-inferred trajectory) |
| **4. Quantify uncertainty** | 3-member deep ensemble + Validation temperature scaling + split-conformal 90% intervals in [`src/uncertainty.py`](src/uncertainty.py) | Dashed inferred line displays **shaded 90% conformal uncertainty band**; effective confidence drops visibly |
| **5. Operate without faking observation / Abstain** | Strict `observed` / `degraded` / `inferred` provenance tags in [`src/state_machine.py`](src/state_machine.py); zero-oracle `SenseFusionInferencer` + `ABSTAIN` in [`src/inference.py`](src/inference.py) | Click **Run Scripted Scenario**: kills `HAND`, degrades `CHEST`, kills `ANKLE`, triggers **ABSTAIN (`"cannot reliably infer"`)** under multi-sensor loss |
| **6. Recalibrate when sensor returns** | `INFERRED -> RECALIBRATING -> OBSERVED` requiring $N=3$ healthy consistent windows; drift/inconsistency flags returning sensors | Scripted scenario restores sensors → logs `RECALIBRATING` (still tagged `inferred`) with recovery RMSE → returns to `OBSERVED` |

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
- **Validation (`[7, 8]`):** `1,296` windows (`12/12` activities) — used exclusively for early stopping, `drift_prob_threshold` selection (`0.960`, Val healthy drift false-alarm rate `0.0166`), temperature scaling (`T = 1.4749`), split-conformal quantiles, and abstention threshold (`1.5837`)
- **Test (`[9, 10]`):** `1,315` windows (`666` Subject 9 + `649` Subject 10; `12/12` activities; `2,626` replay windows at `stride=25`)
- **Trained Bundle (`checkpoints/sensefusion_bundle.pt`):** `4.14 MB`, 3 ensemble members (early stopping at epoch `9`, best Val macro-F1: `0.7545`, `0.7485`, `0.7232`, total training + calibration wall time `4903.71 s` on CPU).

---

## 5. Evaluation Results (from `results/*.json`, Held-Out Test Subjects 9 & 10)

All test inference runs **zero-oracle** (masks and states come strictly from `TwoPassReliabilityEstimator` and `MultimodalStateManager`), and fault scenarios use **unseen evaluation severities** (`UNSEEN_EVAL_SEVERITIES`) not used during training (`DELAY` omitted per scope cut).

> **Important Comparison Caveat (Oracle Baselines):** In Section 5.1, the `zero_fill`, `last_hold`, and `linear_interp` baselines receive **oracle knowledge of which modality failed** (`faulted_mods` is passed directly to [`_naive_imputation_baselines`](scripts/evaluate.py#L186-L249) while remaining sensors keep weight `1.0`), and `linear_interp` is **non-causal** (reads sample `0` of the next window `i + 1`). SenseFusion receives zero ground-truth masks or fault labels.

### 5.1 Scenario Accuracy, Per-Subject Breakdown, Calibration & Baselines

Validation-only drift thresholding (`drift_prob_threshold = 0.960`) plus requiring residual agreement and persistence (`n_drift_infer = 5`, `drift_recon_z_thresh = 2.0`) before moving `DRIFT` from `DEGRADED` to `INFERRED` raised Healthy Test accuracy from `0.7939` to **`0.8700`** and `drift` detection precision from `0.3142` to **`0.4451`**, though oracle single-modality baselines still win where false residual/drift alarms still occur.

| Scenario | SenseFusion Acc (Macro-F1) | Selective Acc (Abstain %) | Subj 9 Acc | Subj 10 Acc | Test ECE | `zero_fill` Acc *(oracle)* | `last_hold` Acc *(oracle)* | `linear_interp` Acc *(oracle, non-causal)* | Mean Imp. RMSE (SF vs Best Base) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `healthy` | **0.8700** (0.8431) | 0.9307 (10.0%) | 0.8514 | 0.8891 | 0.1267 | — | — | — | — |
| `dropout_HAND` | 0.8304 (0.8140) | 0.8708 (9.4%) | 0.7628 | 0.8998 | 0.1143 | 0.8084 | 0.8319 | **0.8380** | **0.8209** vs 0.8975 |
| `dropout_CHEST` | **0.8129** (0.7799) | 0.8628 (12.4%) | 0.7883 | 0.8382 | 0.1011 | 0.7620 | 0.7871 | 0.7924 | **0.9239** vs 1.0706 |
| `dropout_ANKLE` | 0.8814 (0.8856) | 0.9382 (12.6%) | 0.9625 | 0.7982 | 0.1461 | **0.9338** | 0.9163 | 0.9095 | **0.8959** vs 0.9823 |
| `dropout_HR` | 0.8601 (0.8330) | 0.8886 (4.4%) | 0.8423 | 0.8783 | 0.0838 | 0.9049 | **0.9095** | **0.9095** | 0.6329 vs **0.6312** |
| `pair_HAND_HR` | **0.8205** (0.8066) | 0.8300 (2.1%) | 0.7523 | 0.8906 | 0.0800 | 0.7795 | 0.7977 | 0.8091 | **0.7259** vs 0.7790 |
| `pair_CHEST_ANKLE` | **0.7894** (0.7760) | 0.9303 (23.6%) | 0.8589 | 0.7180 | 0.1676 | 0.5856 | 0.6312 | 0.6388 | **0.9443** vs 1.0312 |
| `pair_HAND_ANKLE` | **0.7901** (0.7973) | 0.8261 (12.5%) | 0.8559 | 0.7227 | 0.1209 | 0.5757 | 0.6350 | 0.6586 | **0.8643** vs 0.9446 |
| `noise_HAND_unseen` | 0.8312 (0.8148) | 0.8739 (9.5%) | 0.7658 | 0.8983 | 0.1156 | 0.8084 | 0.8373 | **0.8403** | **0.8209** vs 0.9268 |
| `noise_CHEST_subtle` | **0.8692** (0.8424) | 0.9273 (10.0%) | 0.8468 | 0.8921 | 0.1287 | 0.7620 | 0.8395 | 0.8464 | **0.9239** vs 1.0479 |
| `noise_HR_unseen` | 0.8616 (0.8344) | 0.9067 (6.3%) | 0.8453 | 0.8783 | 0.1096 | 0.8715 | 0.9004 | **0.9103** | 0.6329 vs **0.6312** |
| `stuck_ANKLE_unseen` | 0.8814 (0.8856) | 0.9382 (12.6%) | 0.9625 | 0.7982 | 0.1461 | **0.9338** | 0.8738 | 0.8760 | **0.8959** vs 0.9823 |
| `drift_HAND_unseen` | 0.8388 (0.8212) | 0.8833 (11.4%) | 0.7763 | 0.9029 | 0.1215 | 0.8084 | **0.8662** | 0.8639 | **0.8209** vs 0.9268 |
| `drift_HR_unseen` | 0.8616 (0.8356) | 0.9241 (8.8%) | 0.8453 | 0.8783 | 0.1311 | 0.8715 | 0.9027 | **0.9049** | 0.6329 vs **0.6312** |
| `mixed_HAND_drop_CHEST_noise` | **0.7407** (0.7269) | 0.7887 (15.1%) | 0.6907 | 0.7920 | 0.0848 | 0.6821 | 0.6433 | 0.6570 | **0.8803** vs 1.0162 |

- **Where SenseFusion Wins (`6 / 14` fault scenarios):** Multi-sensor and chest-degradation scenarios (`pair_CHEST_ANKLE` `0.7894` vs `0.6388`, `pair_HAND_ANKLE` `0.7901` vs `0.6586`, `mixed_HAND_drop_CHEST_noise` `0.7407` vs `0.6821`, `dropout_CHEST` `0.8129` vs `0.7924`, `noise_CHEST_subtle` `0.8692` vs `0.8464`, `pair_HAND_HR` `0.8205` vs `0.8091`), plus lower IMU signal reconstruction RMSE on all `HAND`/`CHEST`/`ANKLE` scenarios.
- **Where Oracle Baselines Win (`8 / 14` fault scenarios):** `dropout_ANKLE` (`0.8814` vs `0.9338` `zero_fill`), `stuck_ANKLE_unseen` (`0.8814` vs `0.9338` `zero_fill`, though SenseFusion beats `last_hold=0.8738` and `linear_interp=0.8760`), `dropout_HR` (`0.8601` vs `0.9095`), `noise_HR_unseen` (`0.8616` vs `0.9103`), `drift_HR_unseen` (`0.8616` vs `0.9049`), `dropout_HAND` (`0.8304` vs `0.8380`), `noise_HAND_unseen` (`0.8312` vs `0.8403`), and `drift_HAND_unseen` (`0.8388` vs `0.8662`), as well as HR reconstruction RMSE (`0.6329` vs `0.6312`). **SenseFusion is NOT generally superior to oracle imputation baselines.**

### 5.2 Calibration, Risk-Coverage, Fault Detection & Recovery (`results/*.json`)
- **Temperature Scaling (`T = 1.4749`) — Calibration Worsened on Test:** Temperature scaling lowered Validation ECE (`0.0734 -> 0.0564`), **but worsened Healthy Test ECE from `0.0775` (before) to `0.1267` (after)** (`Subject 9: 0.1300`, `Subject 10: 0.1802`) because Test predictions were already slightly underconfident relative to Validation, so dividing logits by `T = 1.4749` increased underconfidence.
- **Split-Conformal 90% Interval Coverage (`alpha = 0.10`, multipliers `HAND=2.0155, CHEST=2.14897, ANKLE=1.6406, HR=1.8203`):**
  - Across most scenarios and modalities, empirical Test coverage meets or exceeds `90%` (`0.9009`–`0.9678`), but **`CHEST` undercovers below nominal `0.90`** on `dropout_ANKLE` (`0.8856`), `stuck_ANKLE_unseen` (`0.8856`), `pair_CHEST_ANKLE` (`0.8853`), and `pair_HAND_HR` (`0.8961`):

| Scenario | `HAND` Cov | `CHEST` Cov | `ANKLE` Cov | `HR` Cov | Mean Cov |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `healthy` | 0.9349 | 0.9168 | 0.9270 | 0.9607 | 0.9349 |
| `dropout_HAND` | 0.9349 | 0.9145 | 0.9228 | 0.9606 | 0.9332 |
| `dropout_CHEST` | 0.9280 | 0.9168 | 0.9197 | 0.9560 | 0.9301 |
| `dropout_ANKLE` | 0.9424 | **0.8856** | 0.9275 | 0.9632 | 0.9297 |
| `dropout_HR` | 0.9319 | 0.9077 | 0.9238 | 0.9607 | 0.9310 |
| `pair_HAND_HR` | 0.9322 | **0.8961** | 0.9193 | 0.9606 | 0.9270 |
| `pair_CHEST_ANKLE` | 0.9363 | **0.8853** | 0.9196 | 0.9592 | 0.9251 |
| `pair_HAND_ANKLE` | 0.9410 | 0.9110 | 0.9221 | 0.9678 | 0.9355 |
| `noise_HAND_unseen` | 0.9349 | 0.9143 | 0.9230 | 0.9608 | 0.9333 |
| `noise_CHEST_subtle` | 0.9322 | 0.9168 | 0.9277 | 0.9602 | 0.9342 |
| `noise_HR_unseen` | 0.9352 | 0.9205 | 0.9300 | 0.9607 | 0.9366 |
| `stuck_ANKLE_unseen` | 0.9424 | **0.8856** | 0.9275 | 0.9632 | 0.9297 |
| `drift_HAND_unseen` | 0.9349 | 0.9156 | 0.9235 | 0.9610 | 0.9337 |
| `drift_HR_unseen` | 0.9331 | 0.9154 | 0.9283 | 0.9607 | 0.9344 |
| `mixed_HAND_drop_CHEST_noise` | 0.9283 | 0.9145 | 0.9009 | 0.9546 | 0.9246 |
- **Risk-Coverage (`results/risk_coverage.json`):** Selective accuracy rises monotonically as high-entropy samples abstain: `83.59%` (`100%` coverage) → `90.72%` (`84.1%` coverage) → `96.13%` (`52.4%` coverage) → `99.65%` (`10.0%` coverage).
- **Unseen-Severity Fault Detection (`results/detection.json`):** Binary Fault F1 = **`0.9210`**, Macro-F1 = **`0.7209`**, Mean Window-Hop Delay = **`0.0516` windows / `0.0516 s`** (measured from the first `2.0 s` window overlapping `[onset, end)`), Mean Physical Onset-to-Emission Latency = **`1.5491 s`**:
  - **Window-Level F1 (`per_class`):** `healthy=0.9735` (`P=0.9683, R=0.9786`), `dropout=0.9999` (`P=1.0000, R=0.9998`), `stuck=0.9991` (`P=0.9981, R=1.0000`), `noise=0.8990` (`P=0.9922, R=0.8218`), `drift=0.4540` (**`P=0.4451, R=0.4632`** — weak; **do NOT rely on this model for drift detection**).
  - **Event-Level Recall (`per_class_events`):** Across the 14 faulted scenarios, `8,811` raw fault events were injected along continuous streams; `6,005` fell completely inside excluded `activityID == 0` transient/null gaps (`0` kept windows), leaving **`2,806` overlapping events**, of which **`2,423` (`86.35%`) were detected** and **`383` (`13.65%`) were unflagged** (`not` caught on any overlapping window). Per failure type:

| Failure Type | Raw Injected Events | Skipped in Transient Gaps (`act == 0`) | Overlapping Events | Detected Events | Unflagged Events | Event-Level Recall | Mean Hop Delay (`s`) | Mean Onset-to-Emission Latency (`s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dropout`** | `4,675` | `3,157` | `1,518` | **`1,518`** | `0` | **`100.0%`** | `0.000` | `1.5652` |
| **`stuck`** | `425` | `287` | `138` | **`138`** | `0` | **`100.0%`** | `0.000` | `1.5652` |
| **`noise`** | `2,671` | `1,849` | `822` | `605` | `217` *(mainly subtle 18 dB chest bursts)* | **`73.60%`** | `0.0926` | `1.4122` |
| **`drift`** | `1,040` | `712` | `328` | `162` | `166` | **`49.39%`** | `0.4259` | `1.8951` |
| **Total (All Faults)** | `8,811` | `6,005` | `2,806` | `2,423` | `383` | `86.35%` | `0.0516` | `1.5491` |

*(Note: A pre-fix evaluation run reported `645 detected / 2,161 unflagged` due to a scenario/modality index offset mismatch in `evaluate.py` where `all_fault_pred` was flattened across 4 modalities while `all_win_starts` was appended once per scenario; that alignment bug is fixed and verified by `test_detection_metrics_multi_modality_alignment`.)*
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

### Option A — Quick Clean-Clone Dashboard & Tests (No `data/raw` Required)
A compact **`2.40 MB`** continuous replay sample (`demo/subject9_replay.npz`, Subject 9, 6 contiguous Test activities) and the **`4.14 MB`** trained model bundle (`checkpoints/sensefusion_bundle.pt`) are committed directly in the repository so the test suite and interactive dashboard run immediately on a clean clone:

```powershell
git clone https://github.com/umme-rumana10/SenseFusion.git
cd SenseFusion
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Run test suite (test_cached_splits_have_no_subject_overlap skips cleanly if data/processed is absent)
.\.venv\Scripts\python.exe -m pytest tests/ -v

# Launch interactive Streamlit + Plotly replay dashboard using bundled Subject 9 cache
.\.venv\Scripts\streamlit.exe run app/dashboard.py
```

### Option B — Full UCI MHEALTH Download, Training & Evaluation
To reproduce dataset preprocessing, model training, calibration, and full Test-split evaluation from scratch:

```powershell
# 1. Download/verify full UCI MHEALTH dataset into data/raw/ (git-ignored)
#    (If network download from UCI fails, download MHEALTHDATASET.zip manually from
#     https://archive.ics.uci.edu/dataset/319/mhealth+dataset and extract to data/raw/)
.\.venv\Scripts\python.exe scripts/download_data.py

# 2. Build processed split caches (data/processed/) and print subject x activity matrix
.\.venv\Scripts\python.exe scripts/data_summary.py

# 3. Run full test suite (all 33 tests run with zero skips)
.\.venv\Scripts\python.exe -m pytest tests/ -v

# 4. (Optional) Re-train 3-member ensemble + 2-pass reliability + Validation calibration
.\.venv\Scripts\python.exe scripts/train.py --n-members 3 --max-epochs 10 --threads-per-worker 2

# 5. Run full zero-oracle evaluation & regenerate results/*.json + results/figures/*.png
.\.venv\Scripts\python.exe scripts/evaluate.py --split test --n-workers 4

# 6. Launch interactive dashboard (automatically uses full Test subjects 9 & 10 when present)
.\.venv\Scripts\streamlit.exe run app/dashboard.py
```

---

## 7. Honest Limitations & Where Baselines Win
1. **Small Val/Test Subject Counts:** Validation (`[7, 8]`) and Test (`[9, 10]`) contain **only 2 subjects each**, limiting statistical diversity for cross-subject calibration (`T` worsened Test ECE from `0.0775` to `0.1267`) and conformal interval generalization (`CHEST` undercovers down to `0.8853`).
2. **Null Class Excluded & 50% Overlapping Windows:** The null/transient class (`activityID == 0`) was excluded (`10,955` train / `3,370` val / `3,352` test transient windows dropped), and training/validation/evaluation windows overlap by **50%** (`stride = 50` on `100`-sample `2.0 s` windows), meaning consecutive evaluation windows share 1 second of context.
3. **Simulated Failures Only:** All sensor faults (`DROPOUT`, `NOISE`, `STUCK`, `DRIFT`) are synthetically injected onto public MHEALTH streams rather than captured from real hardware sensor failures.
4. **Unreliable `DRIFT` Handling & Remaining False Alarms vs. Oracle Baselines:** While Validation-tuned thresholding (`0.960`) plus residual-gated `DEGRADED -> INFERRED` transitions raised Healthy Test accuracy (`0.7939 -> 0.8700`) and `drift` precision (`0.3142 -> 0.4451`), `drift` F1 remains low (`0.4540`, recall `0.4632`) — **SenseFusion does not reliably handle sensor drift**, and remaining cross-subject false alarms on Test Subjects 9/10 still allow oracle uniform-weight baselines (`zero_fill`/`last_hold`/`linear_interp`, which know `faulted_mods`) to outperform SenseFusion on `8 / 14` single-modality fault scenarios (`dropout_HAND`, `dropout_ANKLE`, `dropout_HR`, `noise_HAND_unseen`, `noise_HR_unseen`, `stuck_ANKLE_unseen`, `drift_HAND_unseen`, `drift_HR_unseen`).
5. **HR/ECG Reconstruction Limits:** Predicting instantaneous 50 Hz ECG waveform phase from IMU motion is physically underdetermined; LOO reconstruction RMSE (`0.6329`) matches `zero_fill` (`0.6312`, z-score mean), reflected honestly by wide uncertainty bands (`coverage = 0.9607`).
6. **Scope Cuts:** `DELAY` faults, exhaustive pairwise combinations, 5-member ensemble scaling, int8 quantization, and retrained available-modality-only classifiers were cut to meet the Dec 6 hackathon deadline.
