# End-to-End IoT Room Occupancy Estimation System (INSE-6450)

An end-to-end machine learning systems engineering pipeline for non-intrusive room occupancy estimation (0–3 occupants) using the [UCI Room Occupancy Estimation](https://doi.org/10.24432/C5P605) dataset (10,129 rows × 19 columns, 30-second sampling intervals).

Beyond offline predictive accuracy, this repository implements the full production lifecycle: **exploratory data analysis**, **leakage-free contiguous block splitting**, **tail-weighted Poisson gradient boosting**, **edge telemetry drift & SLO monitoring**, **continual learning with experience replay**, and **human-in-the-loop (HITL) active learning**.

---

## Repository Structure

| File / Artifact | Milestone | Description |
|---|---|---|
| `Occupancy_Estimation.csv` | M1–M4 | Raw multi-sensor IoT dataset (Temperature, Light, Sound, $\text{CO}_2$, PIR) |
| `data_analysis.py` | M1 | Exploratory data analysis, outlier detection, and correlation profiling |
| `Monitoring.ipynb` | M3 | Edge streaming batch simulator, PSI drift detector, and 4-panel dashboard |
| `Milestone_4_CL_HITL.ipynb` | M4 | Seasonal covariate shift simulation, continual learning, and HITL active learning |
| `requirements.txt` | All | Python package dependencies |
| `dataset_monitoring_dashboard.png` | M3 | Operational monitoring dashboard (PSI trajectories, mean $\text{CO}_2$, p90 latency, clip flags) |
| `m4_continual_learning_results.png` | M4 | Static vs. Continual Learning MAE and $R^2$ trajectories across `T1`–`T4` drift regimes |
| `m4_active_learning_cycles.png` | M4 | Annotation efficiency curves comparing AL + HITL Gate against random sampling baselines |

---

## System Architecture & Methodology

### 1. Exploratory Data Analysis (Milestone 1)
* **Severe Class Imbalance:** Empty-room observations (`Room_Occupancy_Count = 0`) account for ~81% of the dataset, requiring tail-sensitive training objectives and evaluation slices.
* **Spatial Multicollinearity:** Distributed temperature nodes (`S1_Temp`–`S4_Temp`, $r$ up to `0.949`) and light nodes (`S1_Light`–`S3_Light`, $r$ up to `0.842`) exhibit strong redundancy, motivating room-wide spatial aggregation.

### 2. Feature Engineering & Leakage-Free Splitting (Milestone 2)
* **Spatial Aggregation (7 Final Features):** Averages the 12 raw temperature, light, and sound channels into `T_mean`, `L_mean`, and `S_mean`, paired with `S5_CO2`, `S5_CO2_Slope`, `S6_PIR`, and `S7_PIR`.
* **120-Block Stratified Split (`60% Train / 10% Val / 30% Test`):** Partitions chronologically sorted telemetry into 120 contiguous time blocks (`pd.qcut`) stratified by peak block occupancy (`random_state=1`). This prevents temporal autocorrelation leakage across adjacent 30-second readings while preserving rare multi-person episodes ($y \in \{2, 3\}$) in every split.
* **Champion Model (`XGBRegressor`):**
  * Objective: `count:poisson` with predictions clipped to $[0, 3]$
  * Sample Weighting: `4.0×` weight on minority high-occupancy classes ($y \in \{2, 3\}$), `1.0×` otherwise
  * Hyperparameters: `n_estimators=500`, `learning_rate=0.05`, `max_depth=5`, `early_stopping_rounds=30`, `random_state=42`

### 3. Edge Operational Monitoring & Alerting (Milestone 3)
Simulates edge-gateway telemetry ingestion across held-out evaluation batches ($\mathbf{X}_{\text{test\_shared}}$) tracking both **Data Quality** and **Model Quality** without ground-truth labels:
* **Feature Drift Detection:** Computes Population Stability Index (PSI) with Laplace smoothing on `S5_CO2` and `T_mean` against clean training baselines (`Alert Trigger: PSI > 0.25`).
* **Online Proxy Metrics & SLOs:** Monitors boundary saturation flags ($\hat{y} \le 0.05$ or $\hat{y} \ge 2.95$) and edge inference `p90` latency (`5.08 ms`, well within the `10.0 ms` SLO ceiling).

### 4. Continual Learning & HITL Active Learning (Milestone 4)
* **Seasonal Covariate Shift & Continual Learning:** Evaluates model resilience across four sequential regimes (`T1: Normal Baseline`, `T2: Mild Spring Drift`, `T3: Summer OOD Shift`, `T4: Winter HVAC Shift`). When `PSI >= 0.25` or `MAE > 0.20`, the model retrains on incoming drifted blocks combined with a uniform experience replay buffer (`1,500` historical training + `300` validation samples) to prevent catastrophic forgetting.
* **Hybrid Active Learning + HITL Gating:**
  1. **HITL Sensor-Glitch Gate:** Rejects physically corrupted sensor blocks (`S5_CO2 > 2500 ppm` or `T_mean < 5.0 °C`) before annotation.
  2. **Uncertainty + Diversity Query:** Ranks valid blocks by half-integer decision-boundary proximity (`70%`) and $\text{CO}_2$/PIR modality conflict (`30%`), then selects diverse batch medoids via standardized $k$-Means clustering.
  3. **Minority-Slice Safety Audit:** Evaluates slice MAE and $\pm 0.5$ accuracy specifically on $y \in \{2, 3\}$ to verify high-occupancy sensitivity after adaptation.

---

## Installation & Usage

Requires **Python 3.9+**.

```bash
# 1. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run Milestone 1 Exploratory Data Analysis
python data_analysis.py
